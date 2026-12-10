"""Model comparison on a fold: per-customer metrics for ranked lists, exposure/coverage, paired CIs.

A *ranked list table* is ``(customer_idx, article_idx, rank)`` with rank 1 = best, at most one row per (customer, rank).
Every model (popularity, ALS, hybrid, re-ranked) is evaluated through the same tables and SQL so numbers are comparable.
Needs ``fold_labels`` / ``fold_targets`` (and ``hist_interactions`` for the active catalogue) registered.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import duckdb
import numpy as np
import polars as pl

from commercerank.evaluation.metrics import per_customer_metrics
from commercerank.evaluation.stats import bootstrap_mean_ci, paired_bootstrap

KS = (12, 100, 200)


def register_ranked(con: duckdb.DuckDBPyConnection, name: str, df: pl.DataFrame) -> None:
    """Register a ranked list ``(customer_idx, article_idx, rank)`` as TEMP TABLE ``name``."""
    con.register("_ranked_arrow", df.select("customer_idx", "article_idx", pl.col("rank").cast(pl.Int32)).to_arrow())
    con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT * FROM _ranked_arrow")
    con.unregister("_ranked_arrow")


def ranks_from_scores(scores: pl.DataFrame, k: int = 200) -> pl.DataFrame:
    """Per-customer ranks from scores (higher = better, ties by article id), keeping the top ``k``."""
    return (
        scores.sort(["customer_idx", "score", "article_idx"], descending=[False, True, False])
        .with_columns(
            (pl.int_range(pl.len()).over("customer_idx") + 1).alias("rank")
        )  # 1-based position within the customer
        .filter(pl.col("rank") <= k)
        .select("customer_idx", "article_idx", "rank")
    )


def per_customer(con: duckdb.DuckDBPyConnection, table: str, k: int) -> pl.DataFrame:
    """One row per evaluated customer (sorted by customer_idx): ap, recall, precision, ndcg at ``k``."""
    con.execute(f"CREATE OR REPLACE TEMP VIEW _ranked_k AS SELECT * FROM {table} WHERE rank <= {int(k)}")
    per_customer_metrics(con, "_ranked_k", k)
    return con.sql(
        "SELECT customer_idx, history_segment, ap, recall, precision, ndcg FROM cust_metrics ORDER BY customer_idx"
    ).pl()


def exposure(
    con: duckdb.DuckDBPyConnection, table: str, cutoff: date, k: int = 12, catalog_days: int = 28
) -> dict[str, Any]:
    """What the top-``k`` lists expose: distinct articles, active-catalogue coverage, stale share, concentration."""
    con.execute(f"CREATE OR REPLACE TEMP VIEW _exp AS SELECT * FROM {table} WHERE rank <= {int(k)}")
    c = f"DATE '{cutoff.isoformat()}'"
    row = con.execute(
        f"""WITH act AS (SELECT DISTINCT article_idx FROM hist_interactions WHERE t_dat <= {c} AND ({c} - t_dat) < {int(catalog_days)}),
                 r AS (SELECT DISTINCT article_idx FROM _exp),
                 cnt AS (SELECT article_idx, count(*) AS n FROM _exp GROUP BY 1),
                 top100 AS (SELECT sum(n) AS s FROM (SELECT n FROM cnt ORDER BY n DESC, article_idx LIMIT 100))
            SELECT (SELECT count(*) FROM r), (SELECT count(*) FROM act),
                   (SELECT count(*) FROM r SEMI JOIN act USING (article_idx)),
                   (SELECT avg((act.article_idx IS NULL)::INT) FROM _exp e LEFT JOIN act USING (article_idx)),
                   (SELECT s FROM top100) / (SELECT sum(n) FROM cnt),
                   (SELECT max(n) FROM cnt) / (SELECT sum(n) FROM cnt)"""
    ).fetchall()[0]
    distinct, active, covered, stale, top100, top1 = row
    return {
        "distinct_recommended": int(distinct), "active_catalog": int(active),
        "catalog_coverage": covered / active if active else 0.0,
        "stale_slot_share": float(stale or 0.0), "top100_slot_share": float(top100 or 0.0), "top1_slot_share": float(top1 or 0.0),
    }  # fmt: skip


def summarize(frames: dict[int, pl.DataFrame]) -> dict[str, Any]:
    """Mean metrics (with 95% CI for MAP / NDCG at 12) from per-customer frames keyed by K."""
    out: dict[str, Any] = {}
    for k, df in frames.items():
        out[f"recall_{k}"] = float(df["recall"].mean())
        if k == 12:
            out["precision_12"] = float(df["precision"].mean())
            for m in ("ap", "ndcg"):
                mean, lo, hi = bootstrap_mean_ci(df[m].to_numpy())
                out[f"{'map' if m == 'ap' else 'ndcg'}_12"] = mean
                out[f"{'map' if m == 'ap' else 'ndcg'}_12_ci"] = [lo, hi]
    out["n_customers"] = int(next(iter(frames.values())).height)
    return out


def paired(a: pl.DataFrame, b: pl.DataFrame, metric: str = "ap") -> dict[str, float]:
    """Paired bootstrap of ``a`` vs ``b`` (frames from ``per_customer`` for the same K, same customers)."""
    if not np.array_equal(a["customer_idx"].to_numpy(), b["customer_idx"].to_numpy()):
        raise ValueError("per-customer frames are not aligned")
    return paired_bootstrap(a[metric].to_numpy(), b[metric].to_numpy())
