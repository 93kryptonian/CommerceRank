"""Commercial scoring: relevance, purchase propensity and expected commercial value are three different quantities.

    relevance_score   LambdaMART output: orders a customer's candidates, has no probability meaning
    propensity        calibrated P(bought | candidate, customer buys something that week) from the propensity model
    commercial_value  propensity * unit_margin  (expected margin of showing the article, in scaled synthetic units)

``unit_margin`` comes from the synthetic business tables (configs/business.yaml) and is NEVER an input of the relevance
or propensity models. Utility numbers are therefore statements about the method under stated assumptions.
"""

from __future__ import annotations

from typing import Any

import polars as pl

BUSINESS_COLS = [
    "article_idx",
    "unit_margin",
    "estimated_margin_rate",
    "selling_price",
    "promotion_flag",
    "inventory_status",
    "business_priority",
]


def expected_value(propensity: pl.Expr | float, unit_margin: pl.Expr | float) -> pl.Expr | float:
    """Expected margin of one impression: P(purchase) x margin of one sale."""
    return propensity * unit_margin


def scoring_frame(scores: pl.DataFrame, business: pl.DataFrame) -> pl.DataFrame:
    """Join per-candidate scores ``(customer_idx, article_idx, relevance_score, propensity)`` with business fields and add EV."""
    missing = {"customer_idx", "article_idx", "relevance_score", "propensity"} - set(scores.columns)
    if missing:
        raise ValueError(f"missing columns: {missing}")
    out = scores.join(business.select(BUSINESS_COLS), on="article_idx", how="left")
    if out["unit_margin"].null_count():
        raise ValueError("some candidates have no business record (article not in the business table)")
    return out.with_columns(expected_value(pl.col("propensity"), pl.col("unit_margin")).alias("commercial_value"))


def top_k(df: pl.DataFrame, order_col: str, k: int = 12, tie_col: str = "relevance_score") -> pl.DataFrame:
    """Top-``k`` rows per customer ordered by ``order_col`` descending; ties by ``tie_col`` then article id."""
    return (
        df.sort(["customer_idx", order_col, tie_col, "article_idx"], descending=[False, True, True, False])
        .with_columns((pl.int_range(pl.len()).over("customer_idx") + 1).alias("rank"))
        .filter(pl.col("rank") <= k)
    )


def list_stats(top: pl.DataFrame) -> dict[str, Any]:
    """Commercial profile of recommendation lists (rows = top-k rows of many customers)."""
    n_lists = top["customer_idx"].n_unique()
    realized: dict[str, Any] = {}
    if "label" in top.columns:  # real purchases (target window) valued with the synthetic unit margin
        label = top["label"].cast(pl.Float64)
        realized = {
            "realized_hits_per_list": float(label.sum() / n_lists),
            "realized_margin_per_list": float((label * top["unit_margin"]).sum() / n_lists),
        }
    return {
        **realized,
        "customers": n_lists,
        "mean_unit_margin": float(top["unit_margin"].mean()),
        "expected_margin_per_list": float(top["commercial_value"].sum() / n_lists),
        "expected_purchases_per_list": float(top["propensity"].sum() / n_lists),
        "promotion_share": float(top["promotion_flag"].cast(pl.Float64).mean()),
        "out_of_stock_share": float((top["inventory_status"] == "out_of_stock").cast(pl.Float64).mean()),
        "low_stock_share": float((top["inventory_status"] == "low_stock").cast(pl.Float64).mean()),
        "mean_priority": float(top["business_priority"].mean()),
    }


def overlap(a: pl.DataFrame, b: pl.DataFrame) -> float:
    """Mean share of a customer's top-k articles that two orderings have in common."""
    j = a.select("customer_idx", "article_idx").join(
        b.select("customer_idx", "article_idx"), on=["customer_idx", "article_idx"], how="inner"
    )
    shared = j.group_by("customer_idx").len().rename({"len": "shared"})
    size = a.group_by("customer_idx").len().rename({"len": "size"})
    m = size.join(shared, on="customer_idx", how="left").with_columns(pl.col("shared").fill_null(0))
    return float((m["shared"] / m["size"]).mean())
