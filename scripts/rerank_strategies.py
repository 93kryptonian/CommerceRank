"""Day 17: business-aware re-ranking on the held-out validation customers -> reports/reranking_report.{json,md}.

Compares relevance, propensity, value, constrained_relevance and balanced (margin weight + constraints) on the base business
scenario. Light compute: stored scores and business tables only (no model scoring).

Outcome measures (all use the synthetic unit margin; labels are real purchases in the target week):
    realized     hits / margin of the 12 shown articles
    realizable   the same, discarding purchases of articles the simulation marks out of stock (such a purchase could not have
                 happened, and the simulated stock is independent of what customers really bought)
"""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl
import yaml

from commercerank.business.scoring import list_stats, overlap
from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.compare import exposure, per_customer, register_ranked
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.evaluation.stats import paired_bootstrap
from commercerank.ranking.variant import SCORES_FILE, reports_dir
from commercerank.reranking.strategies import STRATEGIES, RerankConfig, rerank, violations
from commercerank.utils.serialize import round_floats

LABEL = {
    "relevance": "relevance only",
    "propensity": "propensity",
    "value": "commercial value",
    "constrained_relevance": "relevance + constraints",
    "balanced": "balanced (margin weight + constraints)",
}
PAIRED_METRICS = ("ap", "hits_av", "margin_av")


def load_frame(scenario: str = "base"):
    """Candidates of the held-out validation customers with scores, labels, business fields and article attributes."""
    s = get_settings()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    fold = load_fold(s.paths.features_dir / "splits", plan["validation_fold"])
    scores = (
        pl.scan_parquet(s.paths.features_dir / "ranking" / fold.name / SCORES_FILE)
        .filter(pl.col("calib_split") == "eval")
        .select("customer_idx", "article_idx", "relevance_score", "propensity", "label")
        .collect()
    )
    business = pl.read_parquet(s.paths.features_dir / "business" / fold.name / f"{scenario}.parquet").select(
        "article_idx",
        "unit_margin",
        "estimated_margin_rate",
        "selling_price",
        "promotion_flag",
        "inventory_status",
        "business_priority",
    )
    arts = pl.read_parquet(s.processed_articles, columns=["article_idx", "product_code", "product_type_no"])
    df = scores.join(business, on="article_idx", how="left").join(arts, on="article_idx", how="left")
    assert df["unit_margin"].null_count() == 0 and df["product_code"].null_count() == 0
    return df, fold


def per_customer_outcomes(top: pl.DataFrame) -> pl.DataFrame:
    """Realized and realizable hits / margin per customer for the shown articles."""
    available = (pl.col("inventory_status") != "out_of_stock").cast(pl.Int64)
    return (
        top.group_by("customer_idx")
        .agg(
            pl.col("label").sum().alias("hits"),
            (pl.col("label") * pl.col("unit_margin")).sum().alias("margin"),
            (pl.col("label") * available).sum().alias("hits_av"),
            (pl.col("label") * available * pl.col("unit_margin")).sum().alias("margin_av"),
        )
        .sort("customer_idx")
    )


def evaluate(con, fold, top: pl.DataFrame, rel_top: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    register_ranked(con, "r_tmp", top.select("customer_idx", "article_idx", "rank"))
    f = per_customer(con, "r_tmp", 12).filter(pl.col("customer_idx").is_in(top["customer_idx"].unique()))
    stats = list_stats(top.with_columns((pl.col("propensity") * pl.col("unit_margin")).alias("commercial_value")))
    diversity = top.group_by("customer_idx").agg(
        pl.col("product_type_no").n_unique().alias("types"), pl.col("product_code").n_unique().alias("codes")
    )
    top_type = (
        top.group_by("customer_idx", "product_type_no")
        .len()
        .group_by("customer_idx")
        .agg(pl.col("len").max().alias("m"))
    )
    expo = exposure(con, "r_tmp", fold.cutoff, 12)
    per = per_customer_outcomes(top)
    out = {
        **stats,
        "map_12": float(f["ap"].mean()),
        "ndcg_12": float(f["ndcg"].mean()),
        "realizable_hits_per_list": float(per["hits_av"].mean()),
        "realizable_margin_per_list": float(per["margin_av"].mean()),
        "overlap_with_relevance": overlap(top, rel_top),
        "mean_distinct_product_types": float(diversity["types"].mean()),
        "mean_distinct_products": float(diversity["codes"].mean()),
        "mean_max_type_share": float(top_type["m"].mean() / 12),
        "catalog_coverage": expo["catalog_coverage"],
        "distinct_articles": expo["distinct_recommended"],
    }
    return out, f.join(per, on="customer_idx").sort("customer_idx")


def main() -> None:
    t0 = time.time()
    s = get_settings()
    df, fold = load_frame("base")
    pool_margin = float(
        df.sort(["customer_idx", "relevance_score"], descending=[False, True])
        .group_by("customer_idx", maintain_order=True)
        .head(60)["unit_margin"]
        .mean()
    )
    cfg = RerankConfig(reference_margin=round(pool_margin, 5))
    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, s.paths.features_dir / "splits", fold)

    tops, diag, results, frames = {}, {}, {}, {}
    for strategy in STRATEGIES:
        tops[strategy], diag[strategy] = rerank(df, strategy, cfg)
    for strategy in STRATEGIES:
        results[strategy], frames[strategy] = evaluate(con, fold, tops[strategy], tops["relevance"])
        viol = violations(tops[strategy], cfg)
        results[strategy]["violations"] = viol
        results[strategy]["relaxed_customers"] = diag[strategy]["relaxed_customers"]
        results[strategy]["relaxed_share"] = diag[strategy]["relaxed_customers"] / diag[strategy]["customers"]
        if strategy in ("constrained_relevance", "balanced"):
            # a list may only break a rule if its customer needed the relaxation; out-of-stock articles never appear
            assert viol["out_of_stock"] == 0
            assert all(v <= diag[strategy]["relaxed_customers"] for k, v in viol.items() if k != "short_lists")

    paired = {}
    for strategy in ("propensity", "value", "constrained_relevance", "balanced"):
        a, b = frames[strategy], frames["relevance"]
        assert np.array_equal(a["customer_idx"].to_numpy(), b["customer_idx"].to_numpy())
        paired[strategy] = {
            m: paired_bootstrap(a[m].to_numpy().astype(float), b[m].to_numpy().astype(float)) for m in PAIRED_METRICS
        }
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fold": fold.name,
        "customers": int(df["customer_idx"].n_unique()),
        "scenario": "base",
        "config": cfg.to_dict(),
        "results": results,
        "paired_vs_relevance": paired,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (reports_dir(s.paths.reports_dir) / "reranking_report.json").write_text(
        json.dumps(round_floats(report), indent=2, default=str)
    )
    (reports_dir(s.paths.reports_dir) / "reranking_report.md").write_text(to_markdown(report))


def _delta(x: dict, rel: dict, key: str, is_reference: bool) -> str:
    return "" if is_reference else f" ({x[key] / rel[key] - 1:+.1%})"


def _ci(d: dict, metric: str, digits: int) -> str:
    q = d[metric]
    flag = "" if q["significant"] else " n.s."
    return f"{q['mean_diff']:+.{digits}f} [{q['ci_low']:+.{digits}f}, {q['ci_high']:+.{digits}f}] ({q['relative_lift']:+.1%}){flag}"


def to_markdown(r: dict) -> str:
    c, res = r["config"], r["results"]
    rel = res["relevance"]
    lines = [
        "# Business-Aware Re-ranking (Sprint 3 · Day 17)",
        "",
        f"{r['customers']:,} held-out validation customers, base business scenario (**synthetic margins and inventory**, [assumptions](../docs/technical-overview.md#5-business-aware-re-ranking)). "
        "Each customer's 200 candidates are re-ranked. **Realized** = what customers actually bought next week, valued with the synthetic unit margin. "
        "**Realizable** additionally discards purchases of articles the simulation marks out of stock: such a purchase could not have happened, and the simulated stock "
        "is independent of what customers really bought, so the raw numbers would unfairly reward recommending out-of-stock articles. Light compute: stored scores only.",
        "",
        f"Balanced strategy: margin weight {c['margin_weight']}, relevance threshold = top {c['pool']} candidates, out-of-stock excluded, ≤ {c['max_low_stock']} low-stock, "
        f"≤ {c['max_per_product_code']} colours per product, ≤ {c['max_per_product_type']} per product type, ≤ {c['max_promoted']} promoted articles.",
        "",
        "| Strategy | MAP@12 | Realized hits | **Realizable hits** | **Realizable margin** | Promoted | Out of stock | Distinct types | Max type share | Coverage |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for key, x in res.items():
        ref = key == "relevance"
        lines.append(
            f"| **{LABEL[key]}** | {x['map_12']:.4f}{_delta(x, rel, 'map_12', ref)} | {x['realized_hits_per_list']:.4f}{_delta(x, rel, 'realized_hits_per_list', ref)} "
            f"| **{x['realizable_hits_per_list']:.4f}**{_delta(x, rel, 'realizable_hits_per_list', ref)} "
            f"| **{x['realizable_margin_per_list']:.5f}**{_delta(x, rel, 'realizable_margin_per_list', ref)} "
            f"| {x['promotion_share']:.1%} | {x['out_of_stock_share']:.1%} | {x['mean_distinct_product_types']:.1f} | {x['mean_max_type_share']:.0%} | {x['catalog_coverage']:.1%} |"
        )
    lines += [
        "",
        "## Paired comparison with relevance-only (same customers, 95% CI)",
        "",
        "| Strategy | Δ MAP@12 | Δ realizable hits / list | Δ realizable margin / list |",
        "|---|--:|--:|--:|",
    ]
    for key, d in r["paired_vs_relevance"].items():
        lines.append(f"| {LABEL[key]} | {_ci(d, 'ap', 4)} | {_ci(d, 'hits_av', 4)} | {_ci(d, 'margin_av', 5)} |")
    lines += [
        "",
        "## Constraint check (lists breaking a rule; only customers whose constraints had to be relaxed may break one)",
        "",
        "| Strategy | Out of stock | Low stock | Promoted | Product code | Product type | Customers needing relaxation |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    for key, x in res.items():
        v = x["violations"]
        lines.append(
            f"| {LABEL[key]} | {v['out_of_stock']:,} | {v['low_stock']:,} | {v['promoted']:,} | {v['product_code']:,} | {v['product_type']:,} "
            f"| {x['relaxed_customers']:,} ({x['relaxed_share']:.1%}) |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
