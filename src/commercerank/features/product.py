"""Product (article) features, point-in-time.

One row per article with at least one sale on or before the cutoff. Articles launched later do not exist yet, so they
have no row (their existence would be future information, and no history-based source could recommend them).
Reads only ``hist_interactions`` / ``hist_transactions`` (``t_dat <= cutoff``) and the static ``articles`` table.

Definitions (``age`` = cutoff - t_dat, the cutoff day has age 0; ``q`` = min(quantity, cap)):

    Static attributes      product_type_no, department_no, index_group_no, section_no, garment_group_no,
                           colour_group_code, perceived_colour_master_id, graphical_appearance_no, is_unknown_category
    Popularity             n_sales_total, n_buyers_total, sales_Wd / buyers_Wd (W = 7, 28, 84), pop_decay_hl{H}
                           (sum of q * 2^(-age/H) over the last decay_window days), pop_rank_7d / _28d (rank() over all
                           articles, ties share a rank), pop_rank_in_type_28d, pop_share_7d / _28d (share of all sales),
                           momentum_7d_vs_28d ((sales_7d / 7) / (sales_28d / 28): above 1 = accelerating)
    Category popularity    type_share_28d, dept_share_28d (the article's product type / department share of all sales),
                           article_share_in_type_28d, product_sales_28d (all colour variants of the same product_code),
                           product_n_variants
    Price                  median_price, avg_price, avg_price_28d, price_ratio_28d_vs_median (below 1 = discounted
                           recently), price_pctile_in_type (percent rank of the median price within its product type)
    Freshness              days_since_first_sale, days_since_last_sale, first_sale_near_data_start (first sale within
                           censor_days of the first day of data, so the true launch date is unknown)
    Purchase frequency     n_sale_days, sales_per_sale_day, repeat_buyer_share (buyers with >= 2 shopping days on this
                           article), share_channel2

Not used: ``is_price_outlier`` (full-history median) and any customer snapshot attribute (age, club status).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import duckdb

from commercerank.evaluation.split import register_history_views
from commercerank.features.customer import ProductFeatureConfig

STATIC_COLS = [
    "product_type_no",
    "department_no",
    "index_group_no",
    "section_no",
    "garment_group_no",
    "colour_group_code",
    "perceived_colour_master_id",
    "graphical_appearance_no",
]


def _lit_path(p: Path) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def feature_columns(cfg: ProductFeatureConfig) -> list[str]:
    cols = ["article_idx", "asof_date", *STATIC_COLS, "is_unknown_category"]
    cols += ["n_sales_total", "n_buyers_total"]
    for d in cfg.windows_days:
        cols += [f"sales_{d}d", f"buyers_{d}d"]
    cols += [f"pop_decay_hl{cfg.decay_half_life_days}", "pop_rank_7d", "pop_rank_28d", "pop_rank_in_type_28d"]
    cols += ["pop_share_7d", "pop_share_28d", "momentum_7d_vs_28d"]
    cols += ["type_share_28d", "dept_share_28d", "article_share_in_type_28d", "product_sales_28d", "product_n_variants"]
    cols += ["median_price", "avg_price", "avg_price_28d", "price_ratio_28d_vs_median", "price_pctile_in_type"]
    cols += ["days_since_first_sale", "days_since_last_sale", "first_sale_near_data_start"]
    cols += ["n_sale_days", "sales_per_sale_day", "repeat_buyer_share", "share_channel2"]
    return cols


def product_features_sql(cutoff: date, cfg: ProductFeatureConfig) -> str:
    if not {7, 28} <= set(cfg.windows_days):
        raise ValueError("product features need windows 7 and 28")
    c = f"DATE '{cutoff.isoformat()}'"
    cap, hl, dw = cfg.quantity_cap, cfg.decay_half_life_days, cfg.decay_window_days
    win_aggs: list[str] = []
    for d in cfg.windows_days:
        win_aggs += [
            f"coalesce(sum(q) FILTER (WHERE age < {d}), 0)::INTEGER AS sales_{d}d",
            f"coalesce(count(DISTINCT customer_idx) FILTER (WHERE age < {d}), 0)::INTEGER AS buyers_{d}d",
        ]
    static = ", ".join(f"a.{col}" for col in STATIC_COLS)
    return f"""
        WITH h AS (
            SELECT article_idx, customer_idx, t_dat, quantity, qty_channel_2,
                   least(quantity, {int(cap)}) AS q, ({c} - t_dat) AS age
            FROM hist_interactions),
        price AS (
            SELECT article_idx, median(price) AS median_price, avg(price) AS avg_price,
                   avg(price) FILTER (WHERE ({c} - t_dat) < 28) AS avg_price_28d
            FROM hist_transactions GROUP BY 1),
        rep AS (  -- interactions are unique per (day, customer, article): rows per pair = shopping days on the article
            SELECT article_idx, (count(*) FILTER (WHERE days >= 2))::DOUBLE / count(*) AS repeat_buyer_share
            FROM (SELECT article_idx, customer_idx, count(*) AS days FROM h GROUP BY 1, 2) GROUP BY 1),
        agg AS (
            SELECT article_idx,
                   sum(q)::INTEGER AS n_sales_total,
                   count(DISTINCT customer_idx)::INTEGER AS n_buyers_total,
                   {", ".join(win_aggs)},
                   coalesce(sum(q * exp(-{0.6931471805599453} * age / {float(hl)})) FILTER (WHERE age < {int(dw)}), 0)::FLOAT
                       AS pop_decay_hl{int(hl)},
                   min(age)::SMALLINT AS days_since_last_sale,
                   max(age)::SMALLINT AS days_since_first_sale,
                   count(DISTINCT t_dat)::SMALLINT AS n_sale_days,
                   (sum(qty_channel_2)::DOUBLE / sum(quantity))::FLOAT AS share_channel2
            FROM h GROUP BY article_idx),
        j AS (
            SELECT g.*, {static}, a.product_code, a.is_unknown_category,
                   p.median_price, p.avg_price, p.avg_price_28d, r.repeat_buyer_share,
                   (SELECT min(t_dat) FROM hist_interactions) AS data_start
            FROM agg g
            JOIN articles a USING (article_idx)
            JOIN price p USING (article_idx)
            JOIN rep r USING (article_idx)),
        w AS (
            SELECT j.*,
                   rank() OVER (ORDER BY sales_7d DESC) AS pop_rank_7d,
                   rank() OVER (ORDER BY sales_28d DESC) AS pop_rank_28d,
                   rank() OVER (PARTITION BY product_type_no ORDER BY sales_28d DESC) AS pop_rank_in_type_28d,
                   sum(sales_7d) OVER () AS tot_7d,
                   sum(sales_28d) OVER () AS tot_28d,
                   sum(sales_28d) OVER (PARTITION BY product_type_no) AS type_28d,
                   sum(sales_28d) OVER (PARTITION BY department_no) AS dept_28d,
                   sum(sales_28d) OVER (PARTITION BY product_code) AS product_28d,
                   count(*) OVER (PARTITION BY product_code) AS product_n_variants,
                   percent_rank() OVER (PARTITION BY product_type_no ORDER BY median_price) AS price_pctile_in_type
            FROM j)
        SELECT article_idx,
               {c} AS asof_date,
               {", ".join(STATIC_COLS)},
               is_unknown_category,
               n_sales_total, n_buyers_total,
               {", ".join(f"sales_{d}d, buyers_{d}d" for d in cfg.windows_days)},
               pop_decay_hl{int(hl)},
               pop_rank_7d::INTEGER AS pop_rank_7d,
               pop_rank_28d::INTEGER AS pop_rank_28d,
               pop_rank_in_type_28d::INTEGER AS pop_rank_in_type_28d,
               (sales_7d::DOUBLE / nullif(tot_7d, 0))::FLOAT AS pop_share_7d,
               (sales_28d::DOUBLE / nullif(tot_28d, 0))::FLOAT AS pop_share_28d,
               ((sales_7d / 7.0) / nullif(sales_28d / 28.0, 0))::FLOAT AS momentum_7d_vs_28d,
               (type_28d::DOUBLE / nullif(tot_28d, 0))::FLOAT AS type_share_28d,
               (dept_28d::DOUBLE / nullif(tot_28d, 0))::FLOAT AS dept_share_28d,
               (sales_28d::DOUBLE / nullif(type_28d, 0))::FLOAT AS article_share_in_type_28d,
               product_28d::INTEGER AS product_sales_28d,
               product_n_variants::SMALLINT AS product_n_variants,
               median_price::FLOAT AS median_price,
               avg_price::FLOAT AS avg_price,
               avg_price_28d::FLOAT AS avg_price_28d,
               (avg_price_28d / median_price)::FLOAT AS price_ratio_28d_vs_median,
               price_pctile_in_type::FLOAT AS price_pctile_in_type,
               days_since_first_sale, days_since_last_sale,
               (({c} - data_start) - days_since_first_sale) <= {int(cfg.censor_days)} AS first_sale_near_data_start,
               n_sale_days,
               (n_sales_total::DOUBLE / n_sale_days)::FLOAT AS sales_per_sale_day,
               repeat_buyer_share::FLOAT AS repeat_buyer_share,
               share_channel2
        FROM w ORDER BY article_idx
    """


def build_product_features(
    con: duckdb.DuckDBPyConnection, cutoff: date, cfg: ProductFeatureConfig, out_path: Path, compression: str = "zstd"
) -> None:
    register_history_views(con, cutoff)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY ({product_features_sql(cutoff, cfg)}) TO {_lit_path(out_path)} (FORMAT parquet, COMPRESSION {compression})"
    )


def contract_checks(cfg: ProductFeatureConfig, path: Path, cutoff: date) -> dict[str, str]:
    """Name -> SQL returning one boolean (true = pass). Needs history views for ``cutoff`` registered."""
    f = f"read_parquet({_lit_path(path)})"
    ws = sorted(cfg.windows_days)
    chain_s = " AND ".join(
        [f"sales_{a}d <= sales_{b}d" for a, b in zip(ws, ws[1:], strict=False)] + [f"sales_{ws[-1]}d <= n_sales_total"]
    )
    chain_b = " AND ".join(
        [f"buyers_{a}d <= buyers_{b}d" for a, b in zip(ws, ws[1:], strict=False)]
        + [f"buyers_{ws[-1]}d <= n_buyers_total"]
    )

    def rank_ok(rank: str, sales: str, part: str = "") -> str:
        p = f"PARTITION BY {part} " if part else ""
        return f"""SELECT bool_and(CASE WHEN prev_s IS NULL THEN {rank} = 1
                                        WHEN {sales} = prev_s THEN {rank} = prev_r ELSE {rank} > prev_r END)
                   FROM (SELECT {rank}, {sales}, lag({sales}) OVER (w) AS prev_s, lag({rank}) OVER (w) AS prev_r
                         FROM {f} WINDOW w AS ({p}ORDER BY {sales} DESC, {rank}))"""

    return {
        "one_row_per_article": f"SELECT count(*) = count(DISTINCT article_idx) FROM {f}",
        "covers_exactly_articles_with_history": f"""SELECT (SELECT count(*) FROM {f})
                = (SELECT count(DISTINCT article_idx) FROM hist_interactions)""",
        "asof_date_is_cutoff": f"SELECT bool_and(asof_date = DATE '{cutoff.isoformat()}') FROM {f}",
        "sales_conservation": f"""SELECT (SELECT sum(n_sales_total) FROM {f})
                = (SELECT sum(least(quantity, {int(cfg.quantity_cap)})) FROM hist_interactions)""",
        "window_counts_monotone": f"SELECT bool_and({chain_s} AND {chain_b}) FROM {f}",
        "buyers_at_most_sales": f"SELECT bool_and(n_buyers_total <= n_sales_total AND n_buyers_total >= 1) FROM {f}",
        "recency_within_age": f"SELECT bool_and(days_since_last_sale >= 0 AND days_since_last_sale <= days_since_first_sale) FROM {f}",
        "sale_days_bounded": f"""SELECT bool_and(n_sale_days >= 1 AND n_sale_days <= days_since_first_sale - days_since_last_sale + 1
                AND sales_per_sale_day >= 1) FROM {f}""",
        "share_columns_in_unit_interval": f"""SELECT bool_and(coalesce(pop_share_7d, 0) BETWEEN 0 AND 1 AND coalesce(pop_share_28d, 0) BETWEEN 0 AND 1
                AND coalesce(type_share_28d, 0) BETWEEN 0 AND 1 AND coalesce(dept_share_28d, 0) BETWEEN 0 AND 1
                AND coalesce(article_share_in_type_28d, 0) BETWEEN 0 AND 1 AND repeat_buyer_share BETWEEN 0 AND 1
                AND share_channel2 BETWEEN 0 AND 1 AND price_pctile_in_type BETWEEN 0 AND 1) FROM {f}""",
        "popularity_shares_sum_to_one": f"""SELECT coalesce(abs(sum(pop_share_28d) - 1) < 1e-3, true)
                AND coalesce(abs(sum(pop_share_7d) - 1) < 1e-3, true) FROM {f}""",
        "rank_7d_consistent_with_sales": rank_ok("pop_rank_7d", "sales_7d"),
        "rank_28d_consistent_with_sales": rank_ok("pop_rank_28d", "sales_28d"),
        "rank_in_type_consistent_with_sales": rank_ok("pop_rank_in_type_28d", "sales_28d", "product_type_no"),
        "recent_price_null_iff_no_recent_sales": f"""SELECT bool_and((avg_price_28d IS NULL) = (sales_28d = 0)
                AND (price_ratio_28d_vs_median IS NULL) = (sales_28d = 0)) FROM {f}""",
        "momentum_null_iff_no_28d_sales": f"SELECT bool_and((momentum_7d_vs_28d IS NULL) = (sales_28d = 0)) FROM {f}",
        "positive_prices": f"SELECT bool_and(median_price > 0 AND avg_price > 0) FROM {f}",
        "product_sales_cover_article": f"SELECT bool_and(product_sales_28d >= sales_28d AND product_n_variants >= 1) FROM {f}",
        "static_attributes_complete": f"""SELECT bool_and({" AND ".join(f"{c} IS NOT NULL" for c in STATIC_COLS)}) FROM {f}""",
    }


def validate_product_features(
    con: duckdb.DuckDBPyConnection, cfg: ProductFeatureConfig, path: Path, cutoff: date
) -> dict[str, bool]:
    register_history_views(con, cutoff)
    return {name: bool(con.execute(sql).fetchall()[0][0]) for name, sql in contract_checks(cfg, path, cutoff).items()}


def signal_table(con: duckdb.DuckDBPyConnection, path: Path, labels_path: Path) -> dict[str, Any]:
    """Univariate sanity check against the target window (aggregates only).

    For each bucket of a feature: how many articles, the share that sell at all next week, and the mean number of
    distinct buyers per article. Also reports how many label pairs are on articles that have features (the rest are
    unseen articles, the recall ceiling of any history-based source).
    """
    f, lab = f"read_parquet({_lit_path(path)})", f"read_parquet({_lit_path(labels_path)})"
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE psig AS
            SELECT f.*, coalesce(t.buyers, 0) AS next_buyers
            FROM {f} f LEFT JOIN (SELECT article_idx, count(*) AS buyers FROM {lab} GROUP BY 1) t USING (article_idx)"""
    )
    n, sold, total_pairs = con.execute(
        f"""SELECT count(*), avg((next_buyers > 0)::INT), (SELECT count(*) FROM {lab}) FROM psig"""
    ).fetchall()[0]
    covered = con.execute("SELECT sum(next_buyers) FROM psig").fetchall()[0][0]
    out: dict[str, Any] = {
        "articles_with_history": n,
        "share_selling_next_week": float(sold),
        "label_pairs": total_pairs,
        "label_pairs_on_articles_with_features": covered / total_pairs,
        "buckets": {},
    }
    spec = {
        "sales_7d": [
            ("0", "= 0"),
            ("1-4", "BETWEEN 1 AND 4"),
            ("5-19", "BETWEEN 5 AND 19"),
            ("20-99", "BETWEEN 20 AND 99"),
            ("100+", ">= 100"),
        ],
        "days_since_first_sale": [
            ("0-27", "< 28"),
            ("28-83", "BETWEEN 28 AND 83"),
            ("84-363", "BETWEEN 84 AND 363"),
            ("364+", ">= 364"),
        ],
    }
    for col, buckets in spec.items():
        rows = []
        for label, cond in buckets:
            cnt, sell, mean_b = con.execute(
                f"SELECT count(*), avg((next_buyers > 0)::INT), avg(next_buyers) FROM psig WHERE {col} {cond}"
            ).fetchall()[0]
            rows.append(
                {"bucket": label, "articles": cnt, "share_selling": None if sell is None else float(sell),
                 "mean_next_buyers": None if mean_b is None else float(mean_b)}
            )  # fmt: skip
        out["buckets"][col] = rows
    return out
