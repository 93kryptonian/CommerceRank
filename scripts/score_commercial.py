"""Day 16: commercial value on the held-out validation customers -> reports/commercial_scoring_report.{json,md}.

EV = calibrated propensity x unit margin (synthetic business tables). Compares three orderings of each customer's 200
candidates: relevance (LambdaMART), propensity, and expected commercial value, across the margin scenarios.
Needs scripts/train_propensity.py and scripts/simulate_business.py.
"""

from __future__ import annotations

import json

import polars as pl
import yaml

from commercerank.business.scoring import list_stats, overlap, scoring_frame, top_k
from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.compare import per_customer, register_ranked
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.ranking.variant import SCORES_FILE, reports_dir
from commercerank.utils.serialize import round_floats

ORDERINGS = {
    "relevance (LambdaMART)": "relevance_score",
    "propensity (calibrated)": "propensity",
    "commercial value (EV)": "commercial_value",
}


def main() -> None:
    s = get_settings()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    splits = s.paths.features_dir / "splits"
    fold = load_fold(splits, plan["validation_fold"])
    assert fold.role == "validation"
    scores = (
        pl.read_parquet(s.paths.features_dir / "ranking" / fold.name / SCORES_FILE)
        .filter(pl.col("calib_split") == "eval")
        .select("customer_idx", "article_idx", "relevance_score", "propensity", "label")
    )
    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, splits, fold)
    report: dict = {"fold": fold.name, "customers": scores["customer_idx"].n_unique(), "scenarios": {}}
    for scenario in ("base", "low_margin", "high_margin"):
        business = pl.read_parquet(s.paths.features_dir / "business" / fold.name / f"{scenario}.parquet")
        df = scoring_frame(scores, business)
        tops = {name: top_k(df, col, 12) for name, col in ORDERINGS.items()}
        rel = tops["relevance (LambdaMART)"]
        rows = {}
        for name, t in tops.items():
            register_ranked(con, "r_tmp", t.select("customer_idx", "article_idx", "rank"))
            f = per_customer(con, "r_tmp", 12).filter(pl.col("customer_idx").is_in(scores["customer_idx"].unique()))
            rows[name] = {
                **list_stats(t),
                "map_12": float(f["ap"].mean()),
                "ndcg_12": float(f["ndcg"].mean()),
                "overlap_with_relevance": overlap(t, rel),
            }
        report["scenarios"][scenario] = rows
    (reports_dir(s.paths.reports_dir) / "commercial_scoring_report.json").write_text(
        json.dumps(round_floats(report), indent=2)
    )
    (reports_dir(s.paths.reports_dir) / "commercial_scoring_report.md").write_text(to_markdown(report))


def to_markdown(r: dict) -> str:
    L = [
        "# Commercial Scoring (Sprint 3 · Day 16)",
        "",
        f"Held-out validation customers ({r['customers']:,}) of fold `{r['fold']}`; top-12 lists from each customer's 200 candidates. **Margins are synthetic** "
        "([assumptions](../docs/technical-overview.md#5-business-aware-re-ranking)): the utility columns describe the method under stated assumptions, not real economics. "
        "**Realized** columns use what customers actually bought next week, valued with the synthetic unit margin (sum of bought x margin over the 12 articles): the honest outcome measure. "
        "`Expected margin (model)` = sum of propensity x unit margin and is partly circular, since ordering by it maximises it by construction. All values are scaled units, conditional on the customer buying that week.",
        "",
    ]
    for scenario, rows in r["scenarios"].items():
        L += [
            f"## Scenario `{scenario}`",
            "",
            "| Ordering | MAP@12 | NDCG@12 | **Realized hits / list** | **Realized margin / list** | Expected margin / list (model) | Mean unit margin | Promoted | Out of stock | Overlap with relevance |",
            "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
        ]
        for name, x in rows.items():
            L.append(
                f"| {name} | {x['map_12']:.4f} | {x['ndcg_12']:.4f} | {x['realized_hits_per_list']:.4f} | {x['realized_margin_per_list']:.5f} | {x['expected_margin_per_list']:.5f} | {x['mean_unit_margin']:.5f} | {x['promotion_share']:.1%} | {x['out_of_stock_share']:.1%} | {x['overlap_with_relevance']:.1%} |"
            )
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
