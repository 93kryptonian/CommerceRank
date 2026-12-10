"""Ranking metrics in DuckDB SQL (binary relevance, per-customer, then averaged).

Inputs (views/tables on the connection):
    recs         (customer_idx, article_idx, rank)    rank = 1..k, unique per customer
    fold_labels  (customer_idx, article_idx, ...)     distinct relevant articles
    fold_targets (customer_idx, n_target_articles, history_segment, ...)  evaluation population

Definitions (m = number of relevant articles of a customer, k = list length):
    AP@k        = sum_{r<=k} P@r * rel_r / min(m, k)           (Kaggle H&M MAP@12 convention)
    Recall@k    = hits@k / m
    Precision@k = hits@k / k
    NDCG@k      = sum_r rel_r / log2(r+1)  /  sum_{r<=min(m,k)} 1 / log2(r+1)
Every metric is the mean over the *evaluation population*; customers without recommendations score 0.

Catalogue diagnostics (``catalog_days`` = 28): ``catalog_coverage`` = share of the *active* catalogue (articles sold in
the last 28 days before the cutoff) that is recommended to at least one customer; ``stale_slot_share`` = share of
recommendation slots filled with articles *outside* the active catalogue.
"""

from __future__ import annotations

from typing import Any

import duckdb

K = 12
METRICS = ("map", "recall", "precision", "ndcg")


def validate_recs(con: duckdb.DuckDBPyConnection, recs: str = "recs", k: int = K) -> None:
    bad_rank = con.execute(f"SELECT count(*) FROM {recs} WHERE rank < 1 OR rank > {k}").fetchall()[0][0]
    dup_rank = con.execute(
        f"SELECT count(*) FROM (SELECT 1 FROM {recs} GROUP BY customer_idx, rank HAVING count(*) > 1)"
    ).fetchall()[0][0]
    dup_item = con.execute(
        f"SELECT count(*) FROM (SELECT 1 FROM {recs} GROUP BY customer_idx, article_idx HAVING count(*) > 1)"
    ).fetchall()[0][0]
    outside = con.execute(f"SELECT count(*) FROM {recs} r ANTI JOIN fold_targets t USING (customer_idx)").fetchall()[0][
        0
    ]
    if bad_rank or dup_rank or dup_item:
        raise ValueError(
            f"Invalid recs: {bad_rank} ranks outside 1..{k}, {dup_rank} duplicate ranks, {dup_item} duplicate articles"
        )
    if outside:
        raise ValueError(f"Invalid recs: {outside} rows for customers outside the evaluation population")


def per_customer_metrics(con: duckdb.DuckDBPyConnection, recs: str = "recs", k: int = K) -> None:
    """Create TEMP TABLE ``cust_metrics`` with one row per evaluation customer."""
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE idcg AS
            SELECT i AS n, sum(1.0 / log2(i + 1)) OVER (ORDER BY i) AS idcg FROM range(1, {k} + 1) t(i)"""
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE cust_metrics AS
        WITH h AS (
            SELECT r.customer_idx, r.rank FROM {recs} r
            JOIN fold_labels l USING (customer_idx, article_idx) WHERE r.rank <= {k}),
        hc AS (SELECT customer_idx, rank, row_number() OVER (PARTITION BY customer_idx ORDER BY rank) AS cum FROM h),
        per AS (SELECT customer_idx, sum(cum::DOUBLE / rank) AS ap_num, count(*) AS hits,
                       sum(1.0 / log2(rank + 1)) AS dcg FROM hc GROUP BY 1)
        SELECT t.customer_idx, t.history_segment, t.n_target_articles AS m,
               coalesce(per.hits, 0) AS hits,
               coalesce(per.ap_num, 0) / least(t.n_target_articles, {k})   AS ap,
               coalesce(per.hits, 0)::DOUBLE / t.n_target_articles          AS recall,
               coalesce(per.hits, 0)::DOUBLE / {k}                          AS precision,
               coalesce(per.dcg, 0) / idcg.idcg                             AS ndcg
        FROM fold_targets t
        LEFT JOIN per USING (customer_idx)
        JOIN idcg ON idcg.n = least(t.n_target_articles, {k})
        """
    )


def evaluate(
    con: duckdb.DuckDBPyConnection, cutoff: str, recs: str = "recs", k: int = K, catalog_days: int = 28
) -> dict[str, Any]:
    """Score ``recs`` on the current fold. ``cutoff`` (ISO date) defines the active catalogue for coverage."""
    validate_recs(con, recs, k)
    per_customer_metrics(con, recs, k)
    agg = "count(*) AS n, avg(ap) AS map, avg(recall) AS recall, avg(precision) AS precision, avg(ndcg) AS ndcg"
    n, mp, rc, pr, nd = con.execute(f"SELECT {agg} FROM cust_metrics").fetchall()[0]
    segs = con.execute(f"SELECT history_segment, {agg} FROM cust_metrics GROUP BY 1 ORDER BY 1").fetchall()
    distinct_recs, catalog, covered_active, stale = con.execute(
        f"""
        WITH act AS (SELECT DISTINCT article_idx FROM hist_interactions
                     WHERE (DATE '{cutoff}' - t_dat) < {catalog_days}),
             r AS (SELECT DISTINCT article_idx FROM {recs})
        SELECT (SELECT count(*) FROM r),
               (SELECT count(*) FROM act),
               (SELECT count(*) FROM r SEMI JOIN act USING (article_idx)),
               (SELECT avg((act.article_idx IS NULL)::INT) FROM {recs} x LEFT JOIN act USING (article_idx))
        """
    ).fetchall()[0]
    covered = con.execute(f"SELECT count(DISTINCT customer_idx) FROM {recs}").fetchall()[0][0]
    return {
        "k": k,
        "n_customers": n,
        "map": mp,
        "recall": rc,
        "precision": pr,
        "ndcg": nd,
        "distinct_recommended": distinct_recs,
        "active_catalog": catalog,
        "catalog_coverage": covered_active / catalog if catalog else 0.0,  # share of active catalogue recommended
        "stale_slot_share": float(stale) if stale is not None else 0.0,  # rec slots on articles not sold recently
        "customers_with_recs": covered / n if n else 0.0,
        "segments": {
            s: {"n": sn, "map": smp, "recall": src, "precision": spr, "ndcg": snd} for s, sn, smp, src, spr, snd in segs
        },
    }
