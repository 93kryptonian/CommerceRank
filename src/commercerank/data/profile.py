"""Dataset profiling in DuckDB SQL. Returns JSON-serialisable aggregates only
(no row-level identifiers are ever emitted)."""

from __future__ import annotations

from typing import Any

import duckdb


def _one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, cur.fetchone(), strict=True))


def _rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def null_counts(con: duckdb.DuckDBPyConnection, view: str, columns: list[str]) -> dict[str, int]:
    exprs = ", ".join(f'count(*) - count("{c}") AS "{c}"' for c in columns)
    return _one(con, f"SELECT {exprs} FROM {view}")


def profile_transactions(con: duckdb.DuckDBPyConnection, view: str = "raw_transactions") -> dict[str, Any]:
    summary = _one(
        con,
        f"""
        SELECT
            count(*)                              AS row_count,
            count(DISTINCT customer_id)           AS n_customers,
            count(DISTINCT article_id)            AS n_articles,
            min(t_dat)::VARCHAR                   AS min_date,
            max(t_dat)::VARCHAR                   AS max_date,
            count(DISTINCT t_dat)                 AS n_days,
            min(price)                            AS price_min,
            max(price)                            AS price_max,
            avg(price)                            AS price_mean,
            median(price)                         AS price_median,
            count(*) FILTER (WHERE price <= 0)    AS price_non_positive
        FROM {view}
        """,
    )
    summary["exact_duplicate_rows"] = _one(
        con,
        f"""SELECT coalesce(sum(n - 1), 0) AS d FROM (
              SELECT count(*) AS n FROM {view}
              GROUP BY t_dat, customer_id, article_id, price, sales_channel_id HAVING n > 1)""",
    )["d"]
    summary["nulls"] = null_counts(con, view, ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"])
    summary["sales_channel_distribution"] = _rows(
        con, f"SELECT sales_channel_id, count(*) AS n FROM {view} GROUP BY 1 ORDER BY 1"
    )
    summary["monthly_volume"] = _rows(
        con,
        f"""SELECT strftime(date_trunc('month', t_dat), '%Y-%m') AS month, count(*) AS n
            FROM {view} GROUP BY 1 ORDER BY 1""",
    )
    return summary


def profile_customers(con: duckdb.DuckDBPyConnection, view: str = "raw_customers") -> dict[str, Any]:
    summary = _one(
        con,
        f"""
        SELECT count(*) AS row_count,
               count(DISTINCT customer_id) AS n_unique_ids,
               count(*) - count(DISTINCT customer_id) AS duplicate_ids,
               min(age) AS age_min, max(age) AS age_max,
               median(age) AS age_median
        FROM {view}
        """,
    )
    summary["nulls"] = null_counts(
        con, view, ["customer_id", "FN", "Active", "club_member_status", "fashion_news_frequency", "age", "postal_code"]
    )
    summary["club_member_status"] = _rows(
        con, f"SELECT club_member_status AS value, count(*) AS n FROM {view} GROUP BY 1 ORDER BY n DESC"
    )
    summary["fashion_news_frequency"] = _rows(
        con, f"SELECT fashion_news_frequency AS value, count(*) AS n FROM {view} GROUP BY 1 ORDER BY n DESC"
    )
    summary["age_buckets"] = _rows(
        con,
        f"""SELECT CASE WHEN age IS NULL THEN 'unknown'
                        ELSE lpad(((age // 10) * 10)::VARCHAR, 2, '0') || 's' END AS bucket,
                   count(*) AS n
            FROM {view} GROUP BY 1 ORDER BY 1""",
    )
    return summary


def profile_articles(con: duckdb.DuckDBPyConnection, view: str = "raw_articles") -> dict[str, Any]:
    summary = _one(
        con,
        f"""
        SELECT count(*) AS row_count,
               count(DISTINCT article_id) AS n_unique_ids,
               count(*) - count(DISTINCT article_id) AS duplicate_ids,
               count(DISTINCT product_code) AS n_products,
               count(DISTINCT product_type_name) AS n_product_types,
               count(DISTINCT product_group_name) AS n_product_groups,
               count(DISTINCT department_name) AS n_departments,
               count(DISTINCT garment_group_name) AS n_garment_groups,
               count(*) FILTER (WHERE length(article_id) <> 10) AS bad_article_id_length
        FROM {view}
        """,
    )
    summary["nulls"] = null_counts(
        con, view, ["article_id", "prod_name", "product_type_name", "product_group_name", "detail_desc"]
    )
    summary["product_group_distribution"] = _rows(
        con, f"SELECT product_group_name AS value, count(*) AS n FROM {view} GROUP BY 1 ORDER BY n DESC"
    )
    return summary


def referential_integrity(
    con: duckdb.DuckDBPyConnection,
    tx: str = "raw_transactions",
    customers: str = "raw_customers",
    articles: str = "raw_articles",
) -> dict[str, Any]:
    return _one(
        con,
        f"""
        SELECT
          (SELECT count(*) FROM {tx} t ANTI JOIN {customers} c USING (customer_id)) AS tx_unknown_customer,
          (SELECT count(*) FROM {tx} t ANTI JOIN {articles} a USING (article_id))   AS tx_unknown_article,
          (SELECT count(*) FROM {customers} c ANTI JOIN (SELECT DISTINCT customer_id FROM {tx}) t
              USING (customer_id))                                                   AS customers_without_tx,
          (SELECT count(*) FROM {articles} a ANTI JOIN (SELECT DISTINCT article_id FROM {tx}) t
              USING (article_id))                                                    AS articles_without_tx
        """,
    )
