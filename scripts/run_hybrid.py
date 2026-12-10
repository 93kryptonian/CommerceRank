"""Hybrid candidate generation: tune the fusion, build candidates for every non-test fold, report.

    reports/hybrid_report.{json,md}   data/features/candidates/<fold>/candidates.parquet   configs/retrieval.yaml (hybrid:)
Stage 1 evaluates fusion configs on the tuning folds; stage 2 builds candidates for all non-test folds with the best one.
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
from commercerank.evaluation.split import load_fold
from commercerank.retrieval.hybrid import SOURCES, FusionConfig, fold_job
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()
PLAN = yaml.safe_load((CONFIG_DIR / "hybrid_tuning.yaml").read_text())
RCFG = yaml.safe_load((CONFIG_DIR / "retrieval.yaml").read_text())
S = get_settings()
CACHE = S.paths.artifacts_dir / "hybrid_cache"
N = PLAN["list_length"]


def fusion_grid() -> list[dict]:
    out = []
    for q in PLAN["grid"]["quota"]:
        out.append(
            FusionConfig(
                method="quota", list_length=N, rrf_k=PLAN["rrf_k"], quotas=dict(zip(SOURCES, q, strict=True))
            ).to_dict()
        )
    for w in PLAN["grid"]["rrf"]:
        out.append(
            FusionConfig(
                method="rrf", list_length=N, rrf_k=PLAN["rrf_k"], weights=dict(zip(SOURCES, w, strict=True))
            ).to_dict()
        )
    return out


def run_jobs(jobs: list[dict], workers: int, cache: bool) -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    results: dict[int, dict] = {}
    todo = []
    for i, j in enumerate(jobs):
        path = CACHE / (
            hashlib.sha1(json.dumps([j, RCFG], sort_keys=True, default=str).encode()).hexdigest()[:16] + ".json"
        )
        if cache and path.exists():
            results[i] = json.loads(path.read_text())
        else:
            todo.append((i, j, path))
    if todo:
        log.info("running fold jobs", n=len(todo), workers=workers)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            futs = {
                ex.submit(
                    fold_job,
                    j["fold"],
                    RCFG["als"],
                    RCFG["content"],
                    j["fusions"],
                    j.get("out_path"),
                    j.get("analyze", False),
                ): (i, path)
                for i, j, path in todo
            }
            for fut in as_completed(futs):
                i, path = futs[fut]
                res = fut.result()
                path.write_text(json.dumps(res))
                results[i] = res
                log.info("fold done", fold=res["fold"], secs=res["sources_s"])
    return [results[i] for i in range(len(jobs))]


def main() -> None:
    t0 = time.time()
    grid = fusion_grid()
    ceiling = FusionConfig(
        method="rrf", list_length=4 * N, rrf_k=PLAN["rrf_k"]
    ).to_dict()  # union of all sources, no budget

    # ---- stage 1: fusion on the tuning folds
    res1 = run_jobs(
        [{"fold": f, "fusions": [*grid, ceiling]} for f in PLAN["tuning_folds"]], PLAN["workers_tuning"], cache=True
    )
    rows = []
    for fd in grid:
        name = FusionConfig(**fd).name
        rs = [r["fusions"][name] for r in res1]
        rows.append(
            {
                "name": name,
                "config": fd,
                "std_recall_200": statistics.mean(r["std"]["200"]["recall"] for r in rs),
                "std_recall_100": statistics.mean(r["std"]["100"]["recall"] for r in rs),
                "new_recall_200": statistics.mean(r["new"]["200"]["recall"] for r in rs),
                "map_12": statistics.mean(r["std"]["12"]["map"] for r in rs),
                "recall_12": statistics.mean(r["std"]["12"]["recall"] for r in rs),
                "candidates_per_customer": statistics.mean(r["candidates_per_customer"] for r in rs),
            }
        )
        log.info(
            "fusion",
            cfg=name,
            std_r200=round(rows[-1]["std_recall_200"], 4),
            new_r200=round(rows[-1]["new_recall_200"], 4),
        )
    best_row = max(rows, key=lambda r: (round(r["std_recall_200"], 6), r["new_recall_200"]))
    best = best_row["config"]
    log.info("best fusion", cfg=best_row["name"])
    sources1 = {
        s: {
            "std_12": statistics.mean(r["sources"][s]["std"]["12"]["recall"] for r in res1),
            "std_100": statistics.mean(r["sources"][s]["std"]["100"]["recall"] for r in res1),
            "std_200": statistics.mean(r["sources"][s]["std"]["200"]["recall"] for r in res1),
            "new_200": statistics.mean(r["sources"][s]["new"]["200"]["recall"] for r in res1),
        }
        for s in SOURCES
    }
    ceiling_name = FusionConfig(**ceiling).name
    ceiling_recall = statistics.mean(r["fusions"][ceiling_name]["provenance"]["recall_pairs"] for r in res1)

    # ---- stage 2: candidates for every non-test fold with the best fusion
    splits = S.paths.features_dir / "splits"
    names = sorted(p.name for p in splits.iterdir() if p.is_dir() and load_fold(splits, p.name).role != "test")
    jobs = [
        {
            "fold": f,
            "fusions": [best],
            "out_path": str(S.paths.features_dir / "candidates" / f / "candidates.parquet"),
            "analyze": load_fold(splits, f).role == "validation",
        }
        for f in names
    ]
    res2 = run_jobs(jobs, PLAN["workers_build"], cache=False)
    best_name = best_row["name"]

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tuning_folds": PLAN["tuning_folds"],
        "best_fusion": best,
        "best_name": best_name,
        "grid": rows,
        "sources_tuning_mean": sources1,
        "union_ceiling_pair_recall_tuning": ceiling_recall,
        "folds": {
            r["fold"]: {
                "role": r["role"],
                "written": r.get("written"),
                "sources": r["sources"],
                "best": r["fusions"][best_name],
            }
            for r in res2
        },
        "elapsed_minutes": round((time.time() - t0) / 60, 1),
    }
    (S.paths.reports_dir / "hybrid_report.json").write_text(json.dumps(round_floats(report), indent=2, default=str))
    (S.paths.reports_dir / "hybrid_report.md").write_text(to_markdown(report))
    path = CONFIG_DIR / "retrieval.yaml"
    cur = yaml.safe_load(path.read_text())
    cur["hybrid"] = best
    path.write_text(
        "# Retrieval settings (ALS: run_als.py, content: run_content.py, hybrid: run_hybrid.py).\n"
        + yaml.safe_dump(cur, sort_keys=False)
    )
    log.info("report written", minutes=report["elapsed_minutes"])


def to_markdown(r: dict) -> str:
    val = next(k for k, v in r["folds"].items() if v["role"] == "validation")
    v = r["folds"][val]
    b = v["best"]
    L = [
        "# Hybrid Candidate Generation Report",
        "",
        f"Fusion chosen on `{', '.join(r['tuning_folds'])}` (mean standard Recall@200); numbers for `{val}` are held out. Test fold not built.",
        "",
        f"Best fusion: `{r['best_name']}`",
        "",
        "## Fusion grid (mean over tuning folds, list of 200)",
        "",
        "| Fusion | R@12 | R@100 | **R@200** | New R@200 | MAP@12 | Cands/customer |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    for x in sorted(r["grid"], key=lambda x: -x["std_recall_200"]):
        L.append(
            f"| `{x['name']}` | {x['recall_12']:.4f} | {x['std_recall_100']:.4f} | **{x['std_recall_200']:.4f}** | {x['new_recall_200']:.4f} | {x['map_12']:.4f} | {x['candidates_per_customer']:.0f} |"
        )
    L += [
        "",
        f"Union of all four sources with no budget (800 slots): pair recall **{r['union_ceiling_pair_recall_tuning']:.4f}** (upper bound for any fusion).",
        "",
        "## Each source alone (list of 200, mean over tuning folds)",
        "",
        "| Source | Std R@12 | Std R@100 | Std R@200 | New R@200 |",
        "|---|--:|--:|--:|--:|",
    ]
    for s, m in r["sources_tuning_mean"].items():
        L.append(f"| {s} | {m['std_12']:.4f} | {m['std_100']:.4f} | {m['std_200']:.4f} | {m['new_200']:.4f} |")
    n = b["std"]["200"]["n_customers"]
    p = b["provenance"]
    L += [
        "",
        f"## Validation fold `{val}` ({n:,} customers)",
        "",
        "| Metric | Value | Bar (Sprint 1 repurchase + popularity) |",
        "|---|--:|--:|",
        f"| Recall@200 | **{b['std']['200']['recall']:.4f}** | 0.1836 |",
        f"| Recall@100 | {b['std']['100']['recall']:.4f} | 0.1231 |",
        f"| Recall@12 | {b['std']['12']['recall']:.4f} | 0.0462 |",
        f"| MAP@12 (fusion order) | {b['std']['12']['map']:.4f} | 0.0244 |",
        f"| New-pair Recall@200 | {b['new']['200']['recall']:.4f} | – |",
        f"| Label pairs not reachable by any candidate | {p['unreached']:.1%} | – |",
        "",
        "### Which sources find the label pairs (share of all label pairs)",
        "",
        "| Source | Finds | Finds only this source |",
        "|---|--:|--:|",
    ]
    for s in SOURCES:
        L.append(f"| {s} | {p['hit_by_source'][s]:.1%} | {p['hit_only_by_source'][s]:.1%} |")
    L.append(f"| found by more than one source | {p['hit_by_multiple']:.1%} | |")
    seg = b.get("segments", {})
    if seg:
        L += [
            "",
            "### By customer history segment (Recall@200)",
            "",
            "| Segment | Customers | Recall@200 |",
            "|---|--:|--:|",
        ]
        for g, m in seg["by_history_segment"].items():
            L.append(f"| {g} | {m['customers']:,} | {m['recall_200']:.4f} |")
        L += [
            "",
            "### By article age at the cutoff (label-pair recall@200)",
            "",
            "| Article age | Label pairs | Recall@200 |",
            "|---|--:|--:|",
        ]
        for g, m in seg["by_article_age"].items():
            L.append(f"| {g[2:]} | {m['label_pairs']:,} | {m['recall_200']:.3f} |")
    L += [
        "",
        "## Candidate files and per-fold recall",
        "",
        "| Fold | Role | Rows | MB | Recall@200 | New R@200 | Cands/customer |",
        "|---|---|--:|--:|--:|--:|--:|",
    ]
    for f, x in sorted(r["folds"].items()):
        w = x["written"] or {}
        L.append(
            f"| `{f}` | {x['role']} | {w.get('rows', 0):,} | {w.get('mb', 0)} | {x['best']['std']['200']['recall']:.4f} | {x['best']['new']['200']['recall']:.4f} | {x['best']['candidates_per_customer']:.0f} |"
        )
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
