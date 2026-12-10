"""Final evaluation on a deterministic SAMPLE of the untouched test week (w00) -> reports/test_week_evaluation.{json,md}.

This is the one and only look at the test fold. Safeguards:
  * requires --confirm-final-evaluation, and refuses to run if reports/test_week_evaluation.json already exists;
  * the models (v1 and v2) and every setting are fixed before this runs; nothing is tuned, selected or retrained from the result;
  * the sample is a hash of the customer index with a fixed seed (not chosen by looking at outcomes).
Light compute: candidates, features and scores are built only for the sampled customers; the ALS fit is the one full-size step.
Usage: uv run python scripts/score_test_week.py --confirm-final-evaluation [--pct 25]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import polars as pl
import yaml

from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.compare import (
    KS,
    exposure,
    paired,
    per_customer,
    ranks_from_scores,
    register_ranked,
    summarize,
)
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.ranking.dataset import AssembleConfig, assemble_fold
from commercerank.ranking.train import load_model, predict_parquet
from commercerank.retrieval.als import ALSConfig
from commercerank.retrieval.baselines import BaselineSpec, build_recs
from commercerank.retrieval.content import ContentConfig, load_item_features
from commercerank.retrieval.hybrid import FusionConfig, add_als_affinity, build_sources, fuse
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()
N = 200
SEED = 2026
ORDER = ["popularity", "repurchase", "ALS", "hybrid", "LambdaMART v1", "LambdaMART v2"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-final-evaluation", action="store_true")
    ap.add_argument("--pct", type=int, default=25, help="percent of test-week customers (hash sample)")
    ap.add_argument(
        "--rehearsal-dir",
        type=Path,
        default=None,
        help="dry run of the same code on the VALIDATION fold, writing only here",
    )
    a = ap.parse_args()
    s = get_settings()
    rehearsal = a.rehearsal_dir is not None
    out_dir = a.rehearsal_dir if rehearsal else s.paths.reports_dir
    out_json = out_dir / "test_week_evaluation.json"
    feats = s.paths.features_dir
    if (
        rehearsal
    ):  # same code on w01_validation; candidates and ranking files go to a scratch copy, never over the real ones
        out_dir.mkdir(parents=True, exist_ok=True)
        feats = out_dir / "features"
        feats.mkdir(exist_ok=True)
        for d in ("customer_features", "product_features"):
            if not (feats / d).exists():
                os.symlink(s.paths.features_dir / d, feats / d)
    if not rehearsal and not a.confirm_final_evaluation:
        sys.exit("refusing: this reads the test fold. Re-run with --confirm-final-evaluation (one time only).")
    if out_json.exists():
        sys.exit(
            f"refusing: {out_json.name} exists. The test week is evaluated once; nothing may be re-run after seeing it."
        )

    t0 = time.time()
    rcfg = yaml.safe_load((CONFIG_DIR / "retrieval.yaml").read_text())
    splits = s.paths.features_dir / "splits"
    fold = load_fold(splits, "w01_validation" if rehearsal else "w00_test")
    assert fold.role == ("validation" if rehearsal else "test")
    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, splits, fold)
    con.execute(
        f"CREATE OR REPLACE VIEW fold_targets AS SELECT * FROM read_parquet('{splits / fold.name / 'target_customers.parquet'}') WHERE hash(customer_idx, {SEED}) % 100 < {int(a.pct)}"
    )
    n_cust = con.execute("SELECT count(*) FROM fold_targets").fetchall()[0][0]
    log.info("test sample", customers=n_cust, pct=a.pct, seed=SEED)

    feat = load_item_features(con, with_text=True, text_dim=64, cache_dir=s.paths.artifacts_dir / "content")
    als_cfg = ALSConfig(**{k: v for k, v in rcfg["als"].items() if k in ALSConfig.__dataclass_fields__})
    built = build_sources(con, fold, als_cfg, ContentConfig(**rcfg["content"]), feat, n=N)
    log.info("sources built", **built["timings"])

    lists: dict[str, pl.DataFrame] = {}
    lists["popularity"] = con.sql("SELECT customer_idx, article_idx, rank FROM src_popularity").pl()
    build_recs(con, fold, BaselineSpec("repurchase", {"half_life": 3}), N)
    lists["repurchase"] = con.sql("SELECT customer_idx, article_idx, rank FROM recs").pl()
    lists["ALS"] = con.sql(
        f"""WITH u AS (SELECT customer_idx, article_idx, 0 AS prio, rank AS r FROM src_als
                       UNION ALL SELECT customer_idx, article_idx, 1, rank FROM src_popularity),
                 d AS (SELECT * FROM u QUALIFY row_number() OVER (PARTITION BY customer_idx, article_idx ORDER BY prio, r) = 1)
            SELECT customer_idx, article_idx, row_number() OVER (PARTITION BY customer_idx ORDER BY prio, r, article_idx)::INTEGER AS rank
            FROM d QUALIFY rank <= {N}"""
    ).pl()

    fuse(con, FusionConfig(**rcfg["hybrid"]))  # the fusion chosen on training folds, unchanged
    add_als_affinity(con, built["model"].user_factors, built["model"].item_factors)
    cand_dir = feats / "candidates" / fold.name
    cand_dir.mkdir(parents=True, exist_ok=True)
    cand_path = cand_dir / "candidates.parquet"
    con.execute(
        f"COPY (SELECT * FROM candidates_aff ORDER BY customer_idx, final_rank) TO '{cand_path}' (FORMAT parquet, COMPRESSION zstd)"
    )
    (cand_dir / "meta.json").write_text(
        json.dumps(
            {"fold": fold.name, "sample_pct": a.pct, "seed": SEED, "customers": n_cust, "fusion": rcfg["hybrid"]},
            indent=2,
        )
    )
    full = feats / "ranking" / fold.name / "eval_full.parquet"
    full.parent.mkdir(parents=True, exist_ok=True)
    stats = assemble_fold(con, fold, feats, full, AssembleConfig(customer_pct=100, negative_pct=100))
    log.info("assembled", rows=stats["rows"], customers=stats["customers"])
    lists["hybrid"] = pl.read_parquet(full, columns=["customer_idx", "article_idx", "final_rank"]).rename(
        {"final_rank": "rank"}
    )

    for name, tag in (("LambdaMART v1", "lgbm_v1"), ("LambdaMART v2", "lgbm_v2")):
        model, meta = load_model(s.paths.artifacts_dir / "ranker" / tag)
        lists[name] = ranks_from_scores(predict_parquet(model, full, meta["features"]), N)

    frames, summary, expo = {}, {}, {}
    for name in ORDER:
        register_ranked(con, f"r_{name.replace(' ', '_')}", lists[name])
        frames[name] = {k: per_customer(con, f"r_{name.replace(' ', '_')}", k) for k in KS}
        summary[name] = summarize(frames[name])
        expo[name] = exposure(con, f"r_{name.replace(' ', '_')}", fold.cutoff, 12)
        log.info("evaluated", model=name, map12=round(summary[name]["map_12"], 5))

    comps = [
        ("LambdaMART v1", "repurchase"),
        ("LambdaMART v1", "popularity"),
        ("LambdaMART v1", "hybrid"),
        ("LambdaMART v2", "LambdaMART v1"),
    ]
    paired_res = {f"{x}_vs_{y}": {m: paired(frames[x][12], frames[y][12], m) for m in ("ap", "ndcg")} for x, y in comps}
    segs = {}
    for name in ORDER:
        g = (
            frames[name][12]
            .group_by("history_segment")
            .agg(pl.len().alias("n"), pl.col("ap").mean().alias("map"))
            .sort("history_segment")
        )
        segs[name] = {r["history_segment"]: {"n": r["n"], "map_12": r["map"]} for r in g.to_dicts()}

    val = json.loads((s.paths.reports_dir / "ranking_evaluation.json").read_text())
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fold": fold.name,
        "sample": {
            "pct": a.pct,
            "seed": SEED,
            "customers": n_cust,
            "selection": "hash(customer_idx, seed) % 100 < pct",
        },
        "summary": summary,
        "exposure": expo,
        "paired": paired_res,
        "segments": segs,
        "validation_reference": {
            "fold": val["fold"],
            "n_customers": val["n_customers"],
            "summary": {
                k: {
                    "map_12": v["map_12"],
                    "map_12_ci": v["map_12_ci"],
                    "ndcg_12": v["ndcg_12"],
                    "recall_12": v["recall_12"],
                    "precision_12": v["precision_12"],
                    "recall_200": v["recall_200"],
                }
                for k, v in val["summary"].items()
            },
        },  # fmt: skip
        "elapsed_minutes": round((time.time() - t0) / 60, 1),
    }
    out_json.write_text(json.dumps(round_floats(report), indent=2, default=str))
    (out_dir / "test_week_evaluation.md").write_text(to_markdown(report))
    log.info("done", minutes=report["elapsed_minutes"])


def to_markdown(r: dict) -> str:
    v = r["validation_reference"]["summary"]
    ref = {"LambdaMART v1": "LambdaMART", "LambdaMART v2": "LambdaMART"}
    L = ["# Test-Week Evaluation (final, sample)", "",
         f"Fold `{r['fold']}` (2020-09-16 to 09-22), the untouched test week, evaluated once. **Sample: {r['sample']['customers']:,} customers** "
         f"({r['sample']['pct']}% of those who bought, `{r['sample']['selection']}`, seed {r['sample']['seed']}). Models and settings were fixed before this run; nothing was tuned or selected from it. "
         "Validation columns are the full 72,019-customer validation week for reference.", "",
         "| Method | Test MAP@12 (95% CI) | Test NDCG@12 | Test Recall@12 | Test Recall@200 | Validation MAP@12 |", "|---|--:|--:|--:|--:|--:|"]  # fmt: skip
    for k, m in r["summary"].items():
        vm = v.get(ref.get(k, k), {}).get("map_12")
        ci = m["map_12_ci"]
        L.append(f"| {k} | {m['map_12']:.4f} ({ci[0]:.4f}-{ci[1]:.4f}) | {m['ndcg_12']:.4f} | {m['recall_12']:.4f} | {m['recall_200']:.4f} | {vm:.4f} |" if vm else
                 f"| {k} | {m['map_12']:.4f} ({ci[0]:.4f}-{ci[1]:.4f}) | {m['ndcg_12']:.4f} | {m['recall_12']:.4f} | {m['recall_200']:.4f} | n/a |")  # fmt: skip
    L += [
        "",
        "## Paired differences (MAP@12, same customers, 95% CI)",
        "",
        "| Comparison | Δ MAP@12 | Δ NDCG@12 |",
        "|---|--:|--:|",
    ]
    for k, d in r["paired"].items():
        a, n = d["ap"], d["ndcg"]
        L.append(
            f"| {k.replace('_vs_', ' − ')} | {a['mean_diff']:+.4f} [{a['ci_low']:+.4f}, {a['ci_high']:+.4f}]{'' if a['significant'] else ' n.s.'} | {n['mean_diff']:+.4f} [{n['ci_low']:+.4f}, {n['ci_high']:+.4f}] |"
        )
    L += [
        "",
        "## MAP@12 by history segment",
        "",
        "| Segment | " + " | ".join(r["segments"]) + " |",
        "|---|" + "--:|" * len(r["segments"]),
    ]
    segnames = sorted({s for d in r["segments"].values() for s in d})
    for sg in segnames:
        L.append(
            f"| {sg} (n={r['segments']['hybrid'].get(sg, {}).get('n', 0):,}) | "
            + " | ".join(f"{d[sg]['map_12']:.4f}" if sg in d else "-" for d in r["segments"].values())
            + " |"
        )
    L += ["", "## Exposure", "", "| Method | Coverage | Stale-slot share |", "|---|--:|--:|"]
    L += [f"| {k} | {e['catalog_coverage']:.1%} | {e['stale_slot_share']:.5f} |" for k, e in r["exposure"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
