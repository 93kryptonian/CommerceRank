"""ALS tuning and report -> reports/als_report.{json,md} and configs/retrieval.yaml.

Stages (configs/als_tuning.yaml): A data representation, B capacity, C retrieval depth/filtering (all on the tuning
folds), then a final fit on the validation fold with a hybrid preview. Fits run in parallel worker processes because the
ARM64 `implicit` wheel is single-threaded. Results are cached in artifacts/als_cache/, so reruns resume.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import yaml

from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.retrieval.als import (
    ALSConfig,
    RecVariant,
    active_articles,
    build_liked,
    build_matrix,
    fit_als,
    metrics_at,
    recommend,
    recs_table,
    run_experiment,
    use_new_item_labels,
)
from commercerank.retrieval.baselines import BaselineSpec, build_recs, hybrid_with_extra
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()
PLAN = yaml.safe_load((CONFIG_DIR / "als_tuning.yaml").read_text())
S = get_settings()
CACHE = S.paths.artifacts_dir / "als_cache"


def _key(cfg: dict, fold: str, variants: list[dict]) -> str:
    raw = json.dumps([cfg, fold, variants], sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def run_many(jobs: list[tuple[dict, str, list[dict], tuple[int, ...]]]) -> list[dict]:
    """Run (cfg, fold, variants, ks) jobs in parallel with on-disk caching; returns results in job order."""
    CACHE.mkdir(parents=True, exist_ok=True)
    results: dict[int, dict] = {}
    todo = []
    for idx, (cfg, fold, variants, ks) in enumerate(jobs):
        path = CACHE / f"{_key(cfg, fold, variants)}_{ks}.json"
        if path.exists():
            results[idx] = json.loads(path.read_text())
        else:
            todo.append((idx, cfg, fold, variants, ks, path))
    if todo:
        log.info("running fits", n=len(todo), cached=len(jobs) - len(todo), workers=PLAN["workers"])
        with ProcessPoolExecutor(max_workers=PLAN["workers"], mp_context=mp.get_context("spawn")) as ex:
            futs = {
                ex.submit(run_experiment, cfg, fold, variants, ks): (idx, path)
                for idx, cfg, fold, variants, ks, path in todo
            }
            for fut in as_completed(futs):
                idx, path = futs[fut]
                res = fut.result()
                path.write_text(json.dumps(res))
                results[idx] = res
                log.info("done", cfg=res["name"], fold=res["fold"], fit_s=res["fit_s"])
    return [results[i] for i in range(len(jobs))]


def score(results_for_cfg: list[dict]) -> float:
    sv = RecVariant(**PLAN["select_variant"]).name
    k = str(PLAN["select_metric_k"])
    return statistics.mean(r["variants"][sv]["new"][k]["recall"] for r in results_for_cfg)


def stage(name: str, base: dict, deltas: list[dict], rows: list[dict]) -> tuple[dict, float]:
    variants = [PLAN["select_variant"]]
    cfgs = [base] + [{**base, **d} for d in deltas]
    jobs = [(c, f, variants, (12, 50, 100, 200)) for c in cfgs for f in PLAN["tuning_folds"]]
    res = run_many(jobs)
    per_cfg: dict[str, list[dict]] = {}
    for r in res:
        per_cfg.setdefault(r["name"], []).append(r)
    best_cfg, best = base, -1.0
    sv = RecVariant(**PLAN["select_variant"]).name
    for c in cfgs:
        rs = per_cfg[ALSConfig(**c).name]
        sc = score(rs)
        rows.append(
            {
                "stage": name,
                "config": ALSConfig(**c).name,
                "delta": {k: v for k, v in c.items() if base.get(k) != v} if c is not base else {},
                "new_recall_200": sc,
                "new_recall_100": statistics.mean(r["variants"][sv]["new"]["100"]["recall"] for r in rs),
                "std_recall_200": statistics.mean(r["variants"][sv]["std"]["200"]["recall"] for r in rs),
                "std_map_12": statistics.mean(r["variants"][sv]["std"]["12"]["map"] for r in rs),
                "fit_s": statistics.mean(r["fit_s"] for r in rs),
            }
        )
        log.info("score", stage=name, cfg=ALSConfig(**c).name, new_r200=round(sc, 4))
        if sc > best:
            best_cfg, best = c, sc
    return best_cfg, best


def final_report(best: dict, stage_c_rows: list[dict]) -> dict:
    """Fit the chosen config on the validation fold; baselines and a hybrid preview on the same labels."""
    cfg = ALSConfig(**best)
    splits = S.paths.features_dir / "splits"
    fold = load_fold(splits, PLAN["report_fold"])
    assert fold.role == "validation"
    con = connect()
    register_processed_views(con, S)
    register_fold_eval_views(con, splits, fold)
    shape = (
        con.execute("SELECT count(*) FROM customers").fetchall()[0][0],
        con.execute("SELECT count(*) FROM articles").fetchall()[0][0],
    )
    matrix, liked = build_matrix(con, fold.cutoff, cfg, shape), build_liked(con, shape)
    t0 = time.time()
    model = fit_als(matrix, cfg)
    fit_s = time.time() - t0
    import numpy as np

    targets = np.array(
        [r[0] for r in con.execute("SELECT customer_idx FROM fold_targets ORDER BY 1").fetchall()], dtype=np.int32
    )
    sel = RecVariant(**PLAN["select_variant"])
    users, ids, scores = recommend(
        model, liked, targets, sel.n, items=active_articles(con, fold.cutoff, sel.active_days), filter_liked=True
    )
    recs_table(con, "als_recs", users, ids, scores)

    ks = (12, 100, 200)

    def both(table: str) -> dict:
        register_fold_eval_views(con, splits, fold)
        std = metrics_at(con, table, ks)
        use_new_item_labels(con, splits, fold)
        new = metrics_at(con, table, ks)
        register_fold_eval_views(con, splits, fold)
        return {"std": {str(k): v for k, v in std.items()}, "new": {str(k): v for k, v in new.items()}}

    out: dict = {
        "fold": fold.name,
        "config": cfg.to_dict(),
        "fit_s": round(fit_s, 1),
        "als_alone": both("als_recs"),
        "baselines": {},
        "hybrid": {},
    }
    for name, spec in {
        "decay_popularity": BaselineSpec("decay", {"half_life": 7}),
        "recent_popularity": BaselineSpec("recent", {"window_days": 7}),
        "repurchase": BaselineSpec("repurchase", {"half_life": 3}),
    }.items():
        build_recs(con, fold, spec, 200)
        out["baselines"][name] = both("recs")
    for x in PLAN["final"]["als_quotas"]:
        extra = None
        if x > 0:
            con.execute(f"CREATE OR REPLACE TEMP TABLE als_extra AS SELECT * FROM als_recs WHERE rank <= {int(x)}")
            extra = "als_extra"
        hybrid_with_extra(con, fold, PLAN["final"]["list_length"], extra)
        res = both("recs")
        register_fold_eval_views(con, splits, fold)
        out["hybrid"][str(x)] = res
        log.info(
            "hybrid",
            als_quota=x,
            std_r200=round(res["std"]["200"]["recall"], 4),
            new_r200=round(res["new"]["200"]["recall"], 4),
        )
    return out


def main() -> None:
    t0 = time.time()
    rows: list[dict] = []
    best_a, _ = stage("A", PLAN["base"], PLAN["stage_a"], rows)
    log.info("stage A best", cfg=ALSConfig(**best_a).name)
    best_b, _ = stage("B", best_a, PLAN["stage_b"], rows)
    log.info("stage B best", cfg=ALSConfig(**best_b).name)

    # stage C: depth / filtering on the chosen model, tuning folds
    c = PLAN["stage_c"]
    ks = tuple(c["ks"])
    res_c = run_many([(best_b, f, c["variants"], ks) for f in PLAN["tuning_folds"]])
    stage_c_rows = []
    for vname in res_c[0]["variants"]:
        row = {"variant": vname, "users_with_recs": res_c[0]["variants"][vname]["users_with_recs"]}
        for k in ks:
            if str(k) in res_c[0]["variants"][vname]["new"]:
                row[f"new_recall_{k}"] = statistics.mean(r["variants"][vname]["new"][str(k)]["recall"] for r in res_c)
                row[f"std_recall_{k}"] = statistics.mean(r["variants"][vname]["std"][str(k)]["recall"] for r in res_c)
        stage_c_rows.append(row)
    final = final_report(best_b, stage_c_rows)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tuning_folds": PLAN["tuning_folds"],
        "best_config": best_b,
        "stage_rows": rows,
        "stage_c": stage_c_rows,
        "final": final,
        "elapsed_minutes": round((time.time() - t0) / 60, 1),
    }
    (S.paths.reports_dir / "als_report.json").write_text(json.dumps(round_floats(report), indent=2, default=str))
    (S.paths.reports_dir / "als_report.md").write_text(to_markdown(report))
    path = CONFIG_DIR / "retrieval.yaml"
    cur = yaml.safe_load(path.read_text()) if path.exists() else {}
    cur["als"] = {**best_b, "quantity_cap": 10, "seed": 0}
    path.write_text(
        "# Retrieval settings (ALS written by scripts/run_als.py, content by scripts/run_content.py).\n"
        + yaml.safe_dump(cur, sort_keys=False)
    )
    log.info("report written", minutes=report["elapsed_minutes"])


def to_markdown(r: dict) -> str:
    f = r["final"]
    L = [
        "# ALS Collaborative Filtering Report",
        "",
        f"Tuned on folds `{', '.join(r['tuning_folds'])}` (selection metric: Recall@200 on *new-to-customer* label pairs, "
        f"candidates = articles sold in the last 28 days). Final numbers on the held-out validation fold `{f['fold']}`. "
        "Test fold untouched.",
        "",
        f"Best config: `{ALSConfig(**r['best_config']).name}` · fit time on the full matrix: {f['fit_s']} s (single thread).",
        "",
        "## Tuning stages (mean over tuning folds)",
        "",
        "| Stage | Config | New R@100 | **New R@200** | Std R@200 | Fit (s) |",
        "|---|---|--:|--:|--:|--:|",
    ]
    for x in r["stage_rows"]:
        L.append(
            f"| {x['stage']} | `{x['config']}` | {x['new_recall_100']:.4f} | **{x['new_recall_200']:.4f}** | {x['std_recall_200']:.4f} | {x['fit_s']:.0f} |"
        )
    ks = [k for k in (12, 50, 100, 200, 400) if f"new_recall_{k}" in r["stage_c"][0]]
    L += [
        "",
        "## Retrieval depth and filtering (best config, tuning folds, new-pair recall)",
        "",
        "| Variant | Users with recs | " + " | ".join(f"R@{k}" for k in ks) + " |",
        "|---|--:|" + "--:|" * len(ks),
    ]
    for x in r["stage_c"]:
        L.append(
            f"| `{x['variant']}` | {x['users_with_recs']:,} | "
            + " | ".join(f"{x.get(f'new_recall_{k}', float('nan')):.4f}" for k in ks)
            + " |"
        )
    n = f["als_alone"]["new"]["200"]["n_customers"]
    L += [
        "",
        f"## Validation fold: ALS next to the baselines (new-pair labels, {n:,} customers)",
        "",
        "| Source (list of 200) | New R@12 | New R@100 | New R@200 |",
        "|---|--:|--:|--:|",
    ]
    rows = [("ALS alone (new items only, active catalogue)", f["als_alone"])] + [
        (k, v) for k, v in f["baselines"].items()
    ]
    for name, v in rows:
        L.append(
            f"| {name} | {v['new']['12']['recall']:.4f} | {v['new']['100']['recall']:.4f} | {v['new']['200']['recall']:.4f} |"
        )
    L += [
        "",
        "## Hybrid preview (validation): own articles → X ALS articles → decayed popularity, list of 200",
        "",
        "| ALS quota X | Std R@12 | Std R@100 | **Std R@200** | New R@200 | MAP@12 |",
        "|--:|--:|--:|--:|--:|--:|",
    ]
    for x, v in f["hybrid"].items():
        L.append(
            f"| {x} | {v['std']['12']['recall']:.4f} | {v['std']['100']['recall']:.4f} | **{v['std']['200']['recall']:.4f}** | {v['new']['200']['recall']:.4f} | {v['std']['12']['map']:.4f} |"
        )
    L += ["", "X = 0 is the Sprint 1 `repurchase` baseline (bar to beat: Recall@200 0.1836, MAP@12 0.0244).", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
