"""Run popularity baselines -> reports/baselines_report.{json,md}.

1. Evaluate every grid point on the train folds; pick the best per family by mean MAP@12.
2. Report the picked configs (and the all-time-popularity reference) on the validation fold.
The test fold is not touched.
"""

from __future__ import annotations

import json
import statistics
import time

import yaml

from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.metrics import evaluate
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.retrieval.baselines import BaselineSpec, build_recs, expand_grid
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()


def with_cap(spec: BaselineSpec, cap: int) -> BaselineSpec:
    return BaselineSpec(spec.family, {**spec.params, "cap": cap}) if spec.family != "category" else spec


def main() -> None:
    s = get_settings()
    cfg = yaml.safe_load((CONFIG_DIR / "baselines.yaml").read_text())
    k, cap = cfg["k"], cfg["interaction_cap"]
    splits = s.paths.features_dir / "splits"
    folds = {p.name: load_fold(splits, p.name) for p in splits.iterdir() if p.is_dir()}
    pinned = cfg.get("select_folds")
    select = sorted(
        (f for f in folds.values() if (f.name in pinned if pinned else f.role == cfg["select_on_role"])),
        key=lambda f: f.cutoff,
    )
    assert all(f.role == cfg["select_on_role"] for f in select), "selection folds must have the configured role"
    report_folds = sorted((f for f in folds.values() if f.role == cfg["report_on_role"]), key=lambda f: f.cutoff)
    assert not any(f.role == "test" for f in select + report_folds), "test fold must not be used"

    con = connect()
    register_processed_views(con, s)

    def run(spec: BaselineSpec, fold) -> dict:
        register_fold_eval_views(con, splits, fold)
        build_recs(con, fold, with_cap(spec, cap), k)
        return evaluate(con, fold.cutoff.isoformat(), k=k)

    # ---- 1. selection on train folds
    t0 = time.time()
    results: dict[str, dict] = {}
    best: dict[str, tuple[BaselineSpec, float]] = {}
    for family, grid in cfg["grids"].items():
        for spec in expand_grid(family, grid or {}):
            per_fold = {f.name: run(spec, f) for f in select}
            mean_map = statistics.mean(r["map"] for r in per_fold.values())
            results[spec.name] = {
                "spec": {"family": spec.family, **spec.params},
                "train": per_fold,
                "mean_map": mean_map,
            }
            log.info("grid", spec=spec.name, mean_map=round(mean_map, 5))
            if family not in best or mean_map > best[family][1]:
                best[family] = (spec, mean_map)
    log.info("selection done", secs=round(time.time() - t0, 1))

    # ---- 2. validation report
    final = []
    for family, (spec, train_map) in best.items():
        val = {f.name: run(spec, f) for f in report_folds}
        final.append(
            {"family": family, "spec": spec.name, "params": spec.params, "train_mean_map": train_map, "validation": val}
        )
        v = next(iter(val.values()))
        log.info(
            "validation", spec=spec.name, map=round(v["map"], 5), recall=round(v["recall"], 5), ndcg=round(v["ndcg"], 5)
        )

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "k": k,
        "selection_folds": [f.name for f in select],
        "validation_folds": [f.name for f in report_folds],
        "grid_results": results,
        "final": final,
    }
    (s.paths.reports_dir / "baselines_report.json").write_text(json.dumps(round_floats(report), indent=2, default=str))
    (s.paths.reports_dir / "baselines_report.md").write_text(to_markdown(report))
    log.info("report written")


def to_markdown(r: dict) -> str:
    vname = r["validation_folds"][0]
    lines = [
        "# Popularity Baselines",
        "",
        f"Parameters chosen by mean MAP@{r['k']} on train folds `{', '.join(r['selection_folds'])}`; "
        f"results below are on the held-out validation fold `{vname}`. Test fold untouched.",
        "",
        f"| Baseline | Chosen config | MAP@{r['k']} | Recall@{r['k']} | Precision@{r['k']} | NDCG@{r['k']} | Active-catalog coverage | Stale slots | Train mean MAP |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for row in sorted(r["final"], key=lambda x: -x["validation"][vname]["map"]):
        v = row["validation"][vname]
        lines.append(
            f"| {row['family']} | `{row['spec']}` | {v['map']:.4f} | {v['recall']:.4f} | {v['precision']:.4f} "
            f"| {v['ndcg']:.4f} | {v['catalog_coverage']:.2%} | {v['stale_slot_share']:.1%} | {row['train_mean_map']:.4f} |"
        )
    segs = sorted({sg for row in r["final"] for sg in row["validation"][vname]["segments"]})
    lines += [
        "",
        f"## MAP@{r['k']} by customer history segment (validation)",
        "",
        "| Baseline | " + " | ".join(segs) + " |",
        "|---|" + "--:|" * len(segs),
    ]
    for row in sorted(r["final"], key=lambda x: -x["validation"][vname]["map"]):
        sg = row["validation"][vname]["segments"]
        lines.append(
            f"| {row['family']} | " + " | ".join(f"{sg[s]['map']:.4f}" if s in sg else "–" for s in segs) + " |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
