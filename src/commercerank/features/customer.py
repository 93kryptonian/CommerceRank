"""Customer features, point-in-time.

``build_customer_features(con, cutoff, ...)`` reads **only** ``hist_interactions`` / ``hist_transactions``
(``t_dat <= cutoff``) and the static ``articles`` table, and writes one row per customer that has at least one
purchase before the cutoff. Customers without history (cold start) have no row; consumers left-join.

Definitions (history H = purchases with t_dat <= cutoff; basket = one customer's purchases on one day;
``age`` = cutoff - t_dat, so the cutoff day itself has age 0; ``q`` = min(quantity, cap)):

    n_items, n_baskets, n_articles   total items / distinct shopping days / distinct articles
    days_since_last                  recency: cutoff - last purchase day
    tenure_days                      cutoff - first purchase day
    baskets_per_30d                  frequency: n_baskets * 30 / max(tenure_days + 1, min_tenure_days)
    avg_gap_days                     (last - first) / (n_baskets - 1); null for one-basket customers
    items_Wd, baskets_Wd, spend_Wd   activity in the last W days (W from config)
    total_spend, avg_price           sum / mean (per item) of price paid (scaled price, not a currency)
    avg_basket_value, avg_basket_size
    price_rel_article                mean over items of (price paid / article's median price in H): below 1 means the
                                     customer tends to pay less than the typical price (discount sensitivity)
    share_channel2                   share of items bought through channel 2 (online, per the EDA)
    share_ig_*, share_pg_*           share of q by index group / product group (rows sum to 1)
    r{R}_share_ig_*, r{R}_share_pg_* same over the last R days; null when there was no purchase in the window
    n_product_types, top_product_type_no, top_product_type_share, pg_entropy   breadth / concentration of taste

Not used on purpose: ``is_price_outlier`` (its article median spans the full history, i.e. future prices).
Static customer attributes (age, club status, ...) are single end-of-data snapshots; they live in
``customers.parquet`` and are joined at assembly time, with that caveat documented in docs/technical-overview.md.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import yaml
from pydantic import BaseModel

from commercerank.config import CONFIG_DIR
from commercerank.evaluation.split import register_history_views


class CustomerFeatureConfig(BaseModel):
    quantity_cap: int = 10
    windows_days: list[int] = [7, 28, 84]
    recent_category_days: int = 84
    min_tenure_days: int = 28
    index_groups: dict[str, str]
    product_groups: dict[str, str]


class ProductFeatureConfig(BaseModel):
    quantity_cap: int = 10
    windows_days: list[int] = [7, 28, 84]
    decay_half_life_days: int = 7
    decay_window_days: int = 90
    censor_days: int = 14


class FeatureConfig(BaseModel):
    feature_version: str
    customer: CustomerFeatureConfig
    product_feature_version: str = "product_v1"
    product: ProductFeatureConfig = ProductFeatureConfig()


def load_feature_config(path: Path = CONFIG_DIR / "features.yaml") -> FeatureConfig:
    return FeatureConfig(**yaml.safe_load(path.read_text()))


def _lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


# --------------------------------------------------------------------------- column catalogue
def feature_columns(cfg: CustomerFeatureConfig) -> list[str]:
    """Ordered output columns (also the documentation of the feature set)."""
    r = cfg.recent_category_days
    cols = ["customer_idx", "asof_date"]
    cols += ["n_items", "n_items_capped", "n_baskets", "n_articles", "days_since_last", "tenure_days"]
    cols += ["baskets_per_30d", "avg_gap_days", "avg_basket_size", "avg_basket_value"]
    for d in cfg.windows_days:
        cols += [f"items_{d}d", f"baskets_{d}d", f"spend_{d}d"]
    cols += ["total_spend", "avg_price", "price_rel_article", "share_channel2"]
    cols += [f"share_ig_{k}" for k in cfg.index_groups]
    cols += [f"share_pg_{k}" for k in [*cfg.product_groups, "other"]]
    cols += [f"r{r}_share_ig_{k}" for k in cfg.index_groups]
    cols += [f"r{r}_share_pg_{k}" for k in [*cfg.product_groups, "other"]]
    cols += ["n_product_types", "top_product_type_no", "top_product_type_share", "pg_entropy"]
    return cols


# --------------------------------------------------------------------------- SQL
def customer_features_sql(cutoff: date, cfg: CustomerFeatureConfig) -> str:
    cap, r = cfg.quantity_cap, cfg.recent_category_days
    c = f"DATE '{cutoff.isoformat()}'"
    pg_names = ", ".join(_lit(n) for n in cfg.product_groups.values())

    def share(cond: str, window: str | None = None) -> str:
        """Share of capped items satisfying ``cond`` (optionally restricted to a recent window)."""
        if window is None:
            return f"(coalesce(sum(q) FILTER (WHERE {cond}), 0) / sum(q))::FLOAT"
        return (
            f"(coalesce(sum(q) FILTER (WHERE {window} AND {cond}), 0) "
            f"/ nullif(sum(q) FILTER (WHERE {window}), 0))::FLOAT"
        )

    groups: list[tuple[str, str]] = [(f"ig_{k}", f"ig = {_lit(v)}") for k, v in cfg.index_groups.items()]
    groups_pg: list[tuple[str, str]] = [(f"pg_{k}", f"pg = {_lit(v)}") for k, v in cfg.product_groups.items()]
    groups_pg.append(("pg_other", f"pg NOT IN ({pg_names})"))

    sel: list[str] = [
        "customer_idx",
        f"{c} AS asof_date",
        "sum(quantity)::INTEGER AS n_items",
        "sum(q)::INTEGER AS n_items_capped",
        "count(DISTINCT t_dat)::SMALLINT AS n_baskets",
        "count(DISTINCT article_idx)::INTEGER AS n_articles",
        "min(age)::SMALLINT AS days_since_last",
        "max(age)::SMALLINT AS tenure_days",
        f"(count(DISTINCT t_dat) * 30.0 / greatest(max(age) + 1, {int(cfg.min_tenure_days)}))::FLOAT AS baskets_per_30d",
        "((max(age) - min(age))::DOUBLE / nullif(count(DISTINCT t_dat) - 1, 0))::FLOAT AS avg_gap_days",
        "(sum(quantity)::DOUBLE / count(DISTINCT t_dat))::FLOAT AS avg_basket_size",
        "(sum(revenue) / count(DISTINCT t_dat))::FLOAT AS avg_basket_value",
    ]
    for d in cfg.windows_days:
        sel += [
            f"coalesce(sum(quantity) FILTER (WHERE age < {d}), 0)::INTEGER AS items_{d}d",
            f"coalesce(count(DISTINCT t_dat) FILTER (WHERE age < {d}), 0)::SMALLINT AS baskets_{d}d",
            f"coalesce(sum(revenue) FILTER (WHERE age < {d}), 0)::FLOAT AS spend_{d}d",
        ]
    sel += [
        "sum(revenue)::FLOAT AS total_spend",
        "(sum(revenue) / sum(quantity))::FLOAT AS avg_price",
        "(sum(revenue / med) / sum(quantity))::FLOAT AS price_rel_article",
        "(sum(qty_channel_2)::DOUBLE / sum(quantity))::FLOAT AS share_channel2",
    ]
    sel += [f"{share(cond)} AS share_{name}" for name, cond in groups]
    sel += [f"{share(cond)} AS share_{name}" for name, cond in groups_pg]
    win = f"age < {r}"
    sel += [f"{share(cond, win)} AS r{r}_share_{name}" for name, cond in groups]
    sel += [f"{share(cond, win)} AS r{r}_share_{name}" for name, cond in groups_pg]
    sel.append("count(DISTINCT ptype)::SMALLINT AS n_product_types")

    pg_cols = [f"share_{name}" for name, _ in groups_pg]
    entropy = " + ".join(f"CASE WHEN b.{x} > 0 THEN b.{x} * ln(b.{x}) ELSE 0 END" for x in pg_cols)
    out_cols = ", ".join(
        f"b.{col}"
        for col in feature_columns(cfg)
        if col not in {"top_product_type_no", "top_product_type_share", "pg_entropy"}
    )
    return f"""
        WITH art_med AS (
            SELECT article_idx, median(price) AS med FROM hist_transactions GROUP BY 1),
        h AS (
            SELECT i.customer_idx, i.t_dat, i.article_idx, i.quantity, i.revenue, i.qty_channel_2,
                   least(i.quantity, {int(cap)}) AS q,
                   ({c} - i.t_dat) AS age,
                   a.index_group_name AS ig, a.product_group_name AS pg, a.product_type_no AS ptype,
                   m.med
            FROM hist_interactions i
            JOIN articles a USING (article_idx)
            JOIN art_med m USING (article_idx)),
        base AS (
            SELECT {", ".join(sel)} FROM h GROUP BY customer_idx),
        pt AS (
            SELECT customer_idx, ptype, sum(q) AS s, sum(sum(q)) OVER (PARTITION BY customer_idx) AS total
            FROM h GROUP BY customer_idx, ptype),
        top AS (
            SELECT customer_idx, ptype AS top_product_type_no, (s::DOUBLE / total)::FLOAT AS top_product_type_share
            FROM pt QUALIFY row_number() OVER (PARTITION BY customer_idx ORDER BY s DESC, ptype) = 1)
        SELECT {out_cols},
               t.top_product_type_no::INTEGER AS top_product_type_no,
               t.top_product_type_share,
               (-({entropy}))::FLOAT AS pg_entropy
        FROM base b JOIN top t USING (customer_idx)
        ORDER BY b.customer_idx
    """


# --------------------------------------------------------------------------- build + contract
def _lit_path(p: Path) -> str:
    return _lit(str(p))


def build_customer_features(
    con: duckdb.DuckDBPyConnection,
    cutoff: date,
    cfg: CustomerFeatureConfig,
    out_path: Path,
    compression: str = "zstd",
) -> None:
    """Write the customer feature table for ``cutoff`` to ``out_path`` (Parquet)."""
    register_history_views(con, cutoff)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY ({customer_features_sql(cutoff, cfg)}) TO {_lit_path(out_path)} (FORMAT parquet, COMPRESSION {compression})"
    )


def contract_checks(cfg: CustomerFeatureConfig, path: Path, cutoff: date) -> dict[str, str]:
    """Name -> SQL returning one boolean (true = pass). Needs ``hist_interactions`` for ``cutoff`` registered."""
    f = f"read_parquet({_lit_path(path)})"
    r = cfg.recent_category_days
    ws = sorted(cfg.windows_days)
    ig = [f"share_ig_{k}" for k in cfg.index_groups]
    pg = [f"share_pg_{k}" for k in [*cfg.product_groups, "other"]]
    rig = [f"r{r}_share_ig_{k}" for k in cfg.index_groups]
    rpg = [f"r{r}_share_pg_{k}" for k in [*cfg.product_groups, "other"]]
    sums = lambda cols: " + ".join(cols)  # noqa: E731
    chain_items = " AND ".join(
        [f"items_{a}d <= items_{b}d" for a, b in zip(ws, ws[1:], strict=False)] + [f"items_{ws[-1]}d <= n_items"]
    )
    chain_baskets = " AND ".join(
        [f"baskets_{a}d <= baskets_{b}d" for a, b in zip(ws, ws[1:], strict=False)]
        + [f"baskets_{ws[-1]}d <= n_baskets"]
    )
    return {
        "one_row_per_customer": f"SELECT count(*) = count(DISTINCT customer_idx) FROM {f}",
        "covers_exactly_customers_with_history": f"""SELECT (SELECT count(*) FROM {f})
                = (SELECT count(DISTINCT customer_idx) FROM hist_interactions)""",
        "asof_date_is_cutoff": f"SELECT bool_and(asof_date = DATE '{cutoff.isoformat()}') FROM {f}",
        "item_conservation": f"""SELECT (SELECT sum(n_items) FROM {f}) = (SELECT sum(quantity) FROM hist_interactions)""",
        "spend_conservation": f"""SELECT abs((SELECT sum(total_spend::DOUBLE) FROM {f}) - (SELECT sum(revenue) FROM hist_interactions))
                < 1e-4 * (SELECT sum(revenue) FROM hist_interactions)""",
        "window_counts_monotone": f"SELECT bool_and({chain_items} AND {chain_baskets}) FROM {f}",
        "recency_within_tenure": f"SELECT bool_and(days_since_last >= 0 AND days_since_last <= tenure_days) FROM {f}",
        "basket_item_article_order": f"SELECT bool_and(n_baskets >= 1 AND n_items >= n_baskets AND n_articles <= n_items) FROM {f}",
        "positive_money_and_rates": f"SELECT bool_and(avg_price > 0 AND total_spend > 0 AND baskets_per_30d > 0 AND price_rel_article > 0) FROM {f}",
        "gap_null_iff_single_basket": f"SELECT bool_and((avg_gap_days IS NULL) = (n_baskets = 1)) FROM {f}",
        "channel_share_in_unit_interval": f"SELECT bool_and(share_channel2 BETWEEN 0 AND 1) FROM {f}",
        "index_group_shares_sum_to_one": f"SELECT bool_and(abs(({sums(ig)}) - 1) < 1e-4) FROM {f}",
        "product_group_shares_sum_to_one": f"SELECT bool_and(abs(({sums(pg)}) - 1) < 1e-4) FROM {f}",
        "recent_shares_sum_to_one_or_null": f"""SELECT bool_and(
                (items_{r}d = 0 AND {rig[0]} IS NULL AND {rpg[0]} IS NULL)
                OR (items_{r}d > 0 AND abs(({sums(rig)}) - 1) < 1e-4 AND abs(({sums(rpg)}) - 1) < 1e-4)) FROM {f}"""
        if r in ws
        else f"SELECT bool_and(abs(coalesce({sums(rig)}, 1) - 1) < 1e-4) FROM {f}",
        "top_type_share_in_range": f"SELECT bool_and(top_product_type_share > 0 AND top_product_type_share <= 1) FROM {f}",
        "entropy_non_negative": f"SELECT bool_and(pg_entropy >= -1e-6) FROM {f}",
        "no_future_history": "SELECT count(*) = 0 FROM hist_interactions WHERE t_dat > (SELECT max(asof_date) FROM "
        + f"{f})",
    }


def validate_customer_features(
    con: duckdb.DuckDBPyConnection, cfg: CustomerFeatureConfig, path: Path, cutoff: date
) -> dict[str, bool]:
    register_history_views(con, cutoff)
    return {name: bool(con.execute(sql).fetchall()[0][0]) for name, sql in contract_checks(cfg, path, cutoff).items()}


# --------------------------------------------------------------------------- reporting
SIGNAL_BUCKETS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "days_since_last": (
        "days_since_last",
        [
            ("0-6", "< 7"),
            ("7-27", "BETWEEN 7 AND 27"),
            ("28-83", "BETWEEN 28 AND 83"),
            ("84-363", "BETWEEN 84 AND 363"),
            ("364+", ">= 364"),
        ],
    ),
    "n_baskets": (
        "n_baskets",
        [("1", "= 1"), ("2", "= 2"), ("3-4", "BETWEEN 3 AND 4"), ("5-9", "BETWEEN 5 AND 9"), ("10+", ">= 10")],
    ),
}


def signal_table(con: duckdb.DuckDBPyConnection, path: Path, labels_path: Path) -> dict[str, Any]:
    """Univariate sanity check: next-week purchase rate by feature bucket (aggregates only).

    Population = every customer with history; positive = bought anything in the target window.
    A usable recency/frequency feature must show a clear, monotone relationship with this rate.
    """
    f, lab = f"read_parquet({_lit_path(path)})", f"read_parquet({_lit_path(labels_path)})"
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE sig AS
            SELECT f.*, (l.customer_idx IS NOT NULL) AS bought
            FROM {f} f LEFT JOIN (SELECT DISTINCT customer_idx FROM {lab}) l USING (customer_idx)"""
    )
    n, rate = con.execute("SELECT count(*), avg(bought::INT) FROM sig").fetchall()[0]
    out: dict[str, Any] = {"customers_with_history": n, "base_rate": float(rate), "buckets": {}}
    for name, (col, buckets) in SIGNAL_BUCKETS.items():
        rows = []
        for label, cond in buckets:
            cnt, br = con.execute(f"SELECT count(*), avg(bought::INT) FROM sig WHERE {col} {cond}").fetchall()[0]
            rows.append({"bucket": label, "customers": cnt, "buy_rate": float(br) if br is not None else None})
        out["buckets"][name] = rows
    return out


def feature_meta(cfg: FeatureConfig, cutoff: date, fold_name: str | None) -> dict[str, Any]:
    return {
        "feature_version": cfg.feature_version,
        "cutoff": cutoff.isoformat(),
        "fold": fold_name,
        "columns": feature_columns(cfg.customer),
        "config": cfg.customer.model_dump(),
    }


def write_meta(path: Path, meta: dict[str, Any]) -> None:
    path.write_text(json.dumps(meta, indent=2))
