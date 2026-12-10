"""Synthetic business fields per article, as of a cutoff (Day 15).

All inputs are point-in-time: the fold's product-feature table (median price, recent price ratio, article age, recent
sales) plus static catalogue attributes. Nothing here reads labels or any data after the cutoff. Pseudo-randomness is a
hash of (article_idx, seed, salt), so results do not depend on row order and are identical across runs and machines.

Fields (see configs/business.yaml for every assumption; ALL VALUES ARE SYNTHETIC):

    list_price            the article's median price in history (scaled price, not a currency)
    base_margin_rate      group-based gross margin + scenario shift + per-article noise, clipped
    estimated_unit_cost   list_price * (1 - base_margin_rate)
    promotion_flag        observed discount >= threshold in the last 28 days, or drawn into a simulated campaign
    selling_price         list_price * (1 - promo_depth) when on promotion
    estimated_margin_rate (selling_price - unit_cost) / selling_price, floored
    unit_margin           selling_price - unit_cost: the expected margin of one sale, in scaled units
    inventory_status      in_stock / low_stock / out_of_stock, drawn with scenario rates modulated by recent sales velocity
    business_priority     merchandising priority 1..5
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import yaml

from commercerank.config import CONFIG_DIR

STATUSES = ("in_stock", "low_stock", "out_of_stock")
FIELDS = [
    "article_idx", "article_id", "scenario", "asof_date", "synthetic", "list_price", "base_margin_rate", "estimated_unit_cost",
    "promotion_flag", "promo_depth", "selling_price", "estimated_margin_rate", "unit_margin", "inventory_status", "business_priority",
]  # fmt: skip
BUSINESS_COLUMNS = set(FIELDS) - {"article_idx", "article_id"}  # must never appear among model features


def load_business_config(path: Path = CONFIG_DIR / "business.yaml") -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def _lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _case(column: str, mapping: dict[str, float], default: float) -> str:
    whens = " ".join(f"WHEN {_lit(k)} THEN {float(v)}" for k, v in mapping.items())
    return f"(CASE {column} {whens} ELSE {float(default)} END)"


def simulation_sql(product_features: Path, scenario: str, cfg: dict[str, Any]) -> str:
    sc = cfg["scenarios"][scenario]
    seed = int(cfg["seed"])
    mg, pr, inv, prio = cfg["margin"], cfg["promotion"], cfg["inventory"], cfg["priority"]

    def u(salt: int) -> str:  # uniform [0, 1) from a hash of (article, seed, salt)
        return f"((hash(article_idx, {seed}, {salt}) % 1000000) / 1000000.0)"

    group = _case("pg", mg["by_product_group"], mg["default"])
    index = _case("ig", mg["by_index_group_adjustment"], 0.0)
    return f"""
        WITH b AS (
            SELECT pf.article_idx, a.article_id, a.product_group_name AS pg, a.index_group_name AS ig, pf.asof_date,
                   pf.median_price::DOUBLE AS list_price, pf.price_ratio_28d_vs_median::DOUBLE AS ratio,
                   pf.days_since_first_sale AS age, pf.sales_28d,
                   percent_rank() OVER (ORDER BY pf.sales_28d) AS velocity
            FROM read_parquet({_lit(str(product_features))}) pf JOIN articles a USING (article_idx)),
        m AS (
            SELECT *, least({float(mg["max_rate"])}, greatest({float(mg["min_rate"])},
                       {group} + {index} + {float(sc["margin_shift"])} + ({u(1)} + {u(2)} - 1) * {float(mg["noise_halfwidth"])})) AS base_margin_rate
            FROM b),
        p AS (
            SELECT *, list_price * (1 - base_margin_rate) AS cost,
                   (ratio IS NOT NULL AND ratio <= 1 - {float(pr["observed_discount_threshold"])}) AS observed,
                   ({u(3)} < {float(sc["promotion_campaign_share"])} AND sales_28d > 0) AS campaign
            FROM m),
        q AS (
            SELECT *, (observed OR campaign) AS promotion_flag,
                   CASE WHEN observed THEN least({float(pr["observed_depth_max"])}, greatest({float(pr["observed_depth_min"])}, 1 - ratio))
                        ELSE {float(pr["campaign_depth_min"])} + ({float(pr["campaign_depth_max"])} - {float(pr["campaign_depth_min"])}) * {u(4)} END AS depth_raw
            FROM p),
        s AS (
            SELECT *, CASE WHEN promotion_flag THEN depth_raw ELSE 0.0 END AS promo_depth,
                   least({float(inv["max_probability"])}, {float(sc["out_of_stock_rate"])} * CASE WHEN sales_28d = 0 THEN {float(inv["slow_mover_oos_multiplier"])} ELSE 1.0 END) AS p_oos,
                   least({float(inv["max_probability"])}, {float(sc["low_stock_rate"])} * CASE WHEN velocity >= {float(inv["fast_mover_percentile"])} THEN {float(inv["fast_mover_low_multiplier"])} ELSE 1.0 END) AS p_low
            FROM q),
        t AS (
            SELECT *, list_price * (1 - promo_depth) AS selling_price FROM s)
        SELECT article_idx, article_id, {_lit(scenario)} AS scenario, asof_date, TRUE AS synthetic,
               list_price::FLOAT AS list_price, base_margin_rate::FLOAT AS base_margin_rate, cost::FLOAT AS estimated_unit_cost,
               promotion_flag, promo_depth::FLOAT AS promo_depth, selling_price::FLOAT AS selling_price,
               greatest({float(pr["min_margin_rate_after_discount"])}, 1 - cost / selling_price)::FLOAT AS estimated_margin_rate,
               (selling_price - cost)::FLOAT AS unit_margin,
               (CASE WHEN {u(5)} < p_oos THEN 'out_of_stock' WHEN {u(5)} < p_oos + p_low THEN 'low_stock' ELSE 'in_stock' END) AS inventory_status,
               least(5, greatest(1, round({float(prio["base"])}
                       + {float(prio["new_article_bonus"])} * (age < {int(prio["new_article_days"])})::INT
                       + {float(prio["high_margin_bonus"])} * (base_margin_rate >= {float(prio["high_margin_threshold"])})::INT
                       + {float(prio["promotion_bonus"])} * promotion_flag::INT
                       + ({u(6)} - 0.5) * {float(prio["noise"])})))::TINYINT AS business_priority
        FROM t ORDER BY article_idx
    """


def simulate(
    con: duckdb.DuckDBPyConnection,
    product_features: Path,
    scenario: str,
    cfg: dict[str, Any] | None = None,
    out: str = "business",
) -> None:
    """Create TEMP TABLE ``out`` for one scenario. Needs the processed ``articles`` view."""
    cfg = cfg or load_business_config()
    if scenario not in cfg["scenarios"]:
        raise KeyError(f"unknown scenario {scenario!r}; known: {list(cfg['scenarios'])}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE {out} AS {simulation_sql(product_features, scenario, cfg)}")


def contract_checks(cfg: dict[str, Any], table: str = "business") -> dict[str, str]:
    mg = cfg["margin"]
    return {
        "one_row_per_article": f"SELECT count(*) = count(DISTINCT article_idx) FROM {table}",
        "marked_synthetic": f"SELECT bool_and(synthetic) FROM {table}",
        "no_nulls": f"SELECT count(*) FILTER (WHERE list_price IS NULL OR estimated_unit_cost IS NULL OR estimated_margin_rate IS NULL OR inventory_status IS NULL OR business_priority IS NULL) = 0 FROM {table}",
        "base_margin_in_bounds": f"SELECT bool_and(base_margin_rate BETWEEN {mg['min_rate'] - 1e-6} AND {mg['max_rate'] + 1e-6}) FROM {table}",
        "cost_positive_and_below_price": f"SELECT bool_and(estimated_unit_cost > 0 AND estimated_unit_cost < list_price) FROM {table}",
        "selling_price_consistent_with_promotion": f"""SELECT bool_and(CASE WHEN promotion_flag THEN selling_price < list_price ELSE abs(selling_price - list_price) < 1e-9 END) FROM {table}""",
        "margin_rate_matches_prices": f"SELECT bool_and(estimated_margin_rate >= 0.05 - 1e-6 AND estimated_margin_rate < 1) FROM {table}",
        "inventory_domain": f"SELECT bool_and(inventory_status IN {STATUSES}) FROM {table}",
        "priority_domain": f"SELECT bool_and(business_priority BETWEEN 1 AND 5) FROM {table}",
    }


def validate(
    con: duckdb.DuckDBPyConnection, cfg: dict[str, Any] | None = None, table: str = "business"
) -> dict[str, bool]:
    cfg = cfg or load_business_config()
    return {k: bool(con.execute(sql).fetchall()[0][0]) for k, sql in contract_checks(cfg, table).items()}


def summarize(
    con: duckdb.DuckDBPyConnection, table: str = "business", product_features: Path | None = None
) -> dict[str, Any]:
    n, promo, margin, unit, prio = con.execute(
        f"SELECT count(*), avg(promotion_flag::INT), avg(estimated_margin_rate), avg(unit_margin), avg(business_priority) FROM {table}"
    ).fetchall()[0]
    status = dict(
        con.execute(f"SELECT inventory_status, count(*) / sum(count(*)) OVER () FROM {table} GROUP BY 1").fetchall()
    )
    by_group = con.execute(
        f"""SELECT a.product_group_name, count(*), avg(b.estimated_margin_rate), avg(b.promotion_flag::INT)
            FROM {table} b JOIN articles a USING (article_idx) GROUP BY 1 HAVING count(*) >= 500 ORDER BY 2 DESC"""
    ).fetchall()
    prio_dist = dict(
        con.execute(
            f"SELECT business_priority, count(*) / sum(count(*)) OVER () FROM {table} GROUP BY 1 ORDER BY 1"
        ).fetchall()
    )
    active: dict[str, Any] = {}
    if (
        product_features is not None
    ):  # the same shares among articles that sold in the last 28 days (the re-ranking universe)
        a_n, a_promo = con.execute(
            f"""SELECT count(*), avg(b.promotion_flag::INT) FROM {table} b
                JOIN read_parquet({_lit(str(product_features))}) p USING (article_idx) WHERE p.sales_28d > 0"""
        ).fetchall()[0]
        a_status = dict(
            con.execute(
                f"""SELECT b.inventory_status, count(*) / sum(count(*)) OVER () FROM {table} b
                    JOIN read_parquet({_lit(str(product_features))}) p USING (article_idx) WHERE p.sales_28d > 0 GROUP BY 1"""
            ).fetchall()
        )
        active = {
            "articles": int(a_n),
            "promotion_share": float(a_promo),
            "inventory": {k: float(a_status.get(k, 0.0)) for k in STATUSES},
        }
    return {
        "active": active,
        "articles": int(n), "promotion_share": float(promo), "mean_margin_rate": float(margin), "mean_unit_margin": float(unit), "mean_priority": float(prio),
        "inventory": {k: float(status.get(k, 0.0)) for k in STATUSES}, "priority_distribution": {int(k): float(v) for k, v in prio_dist.items()},
        "by_product_group": [{"group": g, "articles": int(c), "mean_margin_rate": float(m), "promotion_share": float(p)} for g, c, m, p in by_group],
    }  # fmt: skip
