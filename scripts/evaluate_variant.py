"""Evaluate a model variant (v2: no age/club snapshot columns) against v1 on the validation fold. Light compute.

Uses the saved score files of both variants (no ALS rebuild, no model scoring). Baseline rows (popularity, repurchase, ALS,
hybrid) are identical for every variant, so they are copied from the v1 evaluation; only the LambdaMART rows are recomputed.
Writes reports/<variant>/ranking_evaluation.json (same schema as v1, so the evaluation gate can read it) and
reports/<variant>/variant_comparison.md. The test fold is never touched.
"""

from __future__ import annotations

import json
import time

import polars as pl

from commercerank.config import get_settings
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
from commercerank.ranking.variant import SCORES_FILE, VARIANT, reports_dir
from commercerank.utils.serialize import round_floats

N = 200


def frames_from_scores(con, path, name: str) -> dict[int, pl.DataFrame]:
    df = pl.read_parquet(path, columns=["customer_idx", "article_idx", "relevance_score"]).rename(
        {"relevance_score": "score"}
    )
    register_ranked(con, f"r_{name}", ranks_from_scores(df, N))
    return {k: per_customer(con, f"r_{name}", k) for k in KS}


def main() -> None:
    assert VARIANT != "v1", "run with COMMERCERANK_VARIANT=v2"
    t0 = time.time()
    s = get_settings()
    base = json.loads((s.paths.reports_dir / "ranking_evaluation.json").read_text())
    fold = load_fold(s.paths.features_dir / "splits", base["fold"])
    assert fold.role == "validation"
    root = s.paths.features_dir / "ranking" / fold.name
    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, s.paths.features_dir / "splits", fold)

    f1 = frames_from_scores(con, root / "scores_propensity_v1.parquet", "v1")
    f2 = frames_from_scores(con, root / SCORES_FILE, "v2")
    assert f1[12].height == f2[12].height == base["n_customers"]
    summ = summarize(f2)
    summ["lists_complete"] = 1.0
    expo = exposure(con, "r_v2", fold.cutoff, 12)
    segs = {
        r["history_segment"]: {"n": r["n"], "map_12": r["map"], "ndcg_12": r["ndcg"], "recall_12": r["recall"]}
        for r in f2[12]
        .group_by("history_segment")
        .agg(
            pl.len().alias("n"),
            pl.col("ap").mean().alias("map"),
            pl.col("ndcg").mean().alias("ndcg"),
            pl.col("recall").mean().alias("recall"),
        )
        .sort("history_segment")
        .to_dicts()
    }
    pair = {m: paired(f2[12], f1[12], m) for m in ("ap", "ndcg")}

    report = json.loads(json.dumps(base))
    report["summary"]["LambdaMART"] = summ
    report["exposure"]["LambdaMART"] = expo
    report["segments"]["LambdaMART"] = segs
    report["paired_map_ndcg_12"] = {"LambdaMART_v2_vs_v1": pair}  # comparisons involving v1 numbers no longer apply
    report["sample_top12"] = []
    report["model"] = {"variant": VARIANT, "features": 122, "note": "no age/club snapshot columns (s_*)"}
    report["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out = reports_dir(s.paths.reports_dir)
    (out / "ranking_evaluation.json").write_text(json.dumps(round_floats(report), indent=2, default=str))

    v1 = base["summary"]["LambdaMART"]
    rows = [
        ("MAP@12", "map_12"),
        ("NDCG@12", "ndcg_12"),
        ("Recall@12", "recall_12"),
        ("Precision@12", "precision_12"),
        ("Recall@100", "recall_100"),
        ("Recall@200", "recall_200"),
    ]
    md = ["# Variant comparison: v1 (128 features) vs v2 (122 features, no age/club snapshot)", "",
          f"{base['n_customers']:,} validation customers, same candidates, same metrics. Paired bootstrap over customers, 95% CI.", "",
          "| Metric | v1 | v2 | Δ |", "|---|--:|--:|--:|"]  # fmt: skip
    md += [f"| {label} | {v1[k]:.4f} | {summ[k]:.4f} | {summ[k] / v1[k] - 1:+.1%} |" for label, k in rows]
    a = pair["ap"]
    n_ = pair["ndcg"]
    md += ["", f"Paired ΔMAP@12 (v2 − v1): {a['mean_diff']:+.5f} [{a['ci_low']:+.5f}, {a['ci_high']:+.5f}] ({'significant' if a['significant'] else 'not significant'}).",
           f"Paired ΔNDCG@12: {n_['mean_diff']:+.5f} [{n_['ci_low']:+.5f}, {n_['ci_high']:+.5f}].", "",
           "| Segment | v1 MAP@12 | v2 MAP@12 |", "|---|--:|--:|"]  # fmt: skip
    md += [f"| {sg} | {base['segments']['LambdaMART'][sg]['map_12']:.4f} | {segs[sg]['map_12']:.4f} |" for sg in segs]
    md += [
        "",
        f"Catalogue coverage v1 {base['exposure']['LambdaMART']['catalog_coverage']:.1%} → v2 {expo['catalog_coverage']:.1%}; stale-slot share {expo['stale_slot_share']:.5f}.",
        "",
    ]
    (out / "variant_comparison.md").write_text("\n".join(md))
    print(f"done in {time.time() - t0:.0f}s: MAP@12 v1 {v1['map_12']:.5f} v2 {summ['map_12']:.5f}")


if __name__ == "__main__":
    main()
