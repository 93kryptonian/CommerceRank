"""Interim (typed raw) -> processed (clean, integer-keyed) datasets.

Implements the handling decisions recorded in ``configs/quality.yaml`` (Day 2):

customers
    - ``customer_idx`` INT32, dense and deterministic (ordered by ``customer_id``)
    - FN / Active -> booleans (null = false)
    - club_member_status / fashion_news_frequency normalised to upper-case canonical labels; null -> 'UNKNOWN'
    - ``age_missing`` flag + ``age_bucket``; age itself stays null when unknown (no imputation at storage time)
    - ``postal_code`` is NOT carried into processed (schema version 2, P0-8 data minimisation): no feature, model or
      serving path uses it. It stays only in the git-ignored raw and interim layers under the documented retention rule
      (docs/deployment.md). The dominant placeholder code is still detected, and only its count is reported.
articles
    - ``article_idx`` INT32 (ordered by ``article_id``); raw ``article_id`` kept for interpretation
    - missing ``detail_desc`` -> '' ; ``is_unknown_category`` flag ("Unknown"/-1 kept as its own category)
transactions (line level, 1 row = 1 item, lossless vs raw)
    - raw string IDs replaced by ``customer_idx`` / ``article_idx`` (mapping lives in customers/articles)
    - ``is_price_outlier`` flag (price outside [low, high] x article median price)
    - NOT deduplicated: identical rows are multi-unit purchases
interactions (day x customer x article)
    - ``quantity`` = number of item rows; ``revenue`` = summed price; channel split
    - this is where Day 2's "quantity from identical rows" is materialised

Leakage note: ``is_price_outlier`` uses the article median over the *full* history. It is a data-cleaning
flag only and must not be used directly as a model feature.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import duckdb

from commercerank.config import PreprocessingSettings

# 1: original layout (processed customers carried postal_code and postal_code_is_placeholder)
# 2: P0-8 data minimisation, both postal columns dropped from processed customers; every other column unchanged
PROCESSED_SCHEMA_VERSION = 2


def _lit(p: Path | str) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def _copy(
    con: duckdb.DuckDBPyConnection, select_sql: str, out: Path, compression: str, partitioned: bool = False
) -> None:
    opts = f"FORMAT parquet, COMPRESSION {compression}"
    if partitioned:
        _reset_dir(out)
        opts += ", PARTITION_BY (year, month)"
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({select_sql}) TO {_lit(out)} ({opts})")


# --------------------------------------------------------------------------- SQL builders
def detect_postal_placeholder(con: duckdb.DuckDBPyConnection, min_share: float) -> str | None:
    """Return the dominant postal code if its share of customers exceeds ``min_share``.

    The value is a hash; callers must not log or print it.
    """
    row = con.execute(
        """
        SELECT postal_code, count(*) / sum(count(*)) OVER () AS share, count(*) AS n
        FROM customers GROUP BY 1 ORDER BY count(*) DESC LIMIT 1
        """
    ).fetchall()
    if row and row[0][2] > 1 and row[0][1] > min_share:
        return row[0][0]
    return None


def clean_customers_sql() -> str:
    """Processed customers, schema 2: no postal columns (the placeholder is only counted, in ``run_preprocessing``)."""
    return """
        SELECT
            (row_number() OVER (ORDER BY customer_id) - 1)::INTEGER                      AS customer_idx,
            customer_id,
            coalesce(FN = 1.0, false)                                                   AS fn_subscribed,
            coalesce(Active = 1.0, false)                                               AS is_active,
            coalesce(upper(club_member_status), 'UNKNOWN')                              AS club_member_status,
            coalesce(upper(fashion_news_frequency), 'UNKNOWN')                          AS fashion_news_frequency,
            age,
            age IS NULL                                                                 AS age_missing,
            CASE WHEN age IS NULL THEN 'unknown'
                 WHEN age >= 70 THEN '70+'
                 ELSE lpad(((age // 10) * 10)::VARCHAR, 2, '0') || 's' END              AS age_bucket
        FROM customers
    """


CLEAN_ARTICLES_SQL = """
    SELECT
        (row_number() OVER (ORDER BY article_id) - 1)::INTEGER AS article_idx,
        * EXCLUDE (detail_desc),
        coalesce(detail_desc, '')                              AS detail_desc,
        (product_type_no < 0 OR product_group_name = 'Unknown') AS is_unknown_category
    FROM articles
"""


def clean_transactions_sql(cfg: PreprocessingSettings) -> str:
    return f"""
        WITH med AS (SELECT article_id, median(price) AS med FROM transactions GROUP BY 1)
        SELECT
            t.t_dat,
            c.customer_idx,
            a.article_idx,
            t.price,
            t.sales_channel_id,
            (t.price < {cfg.price_outlier_low} * m.med OR t.price > {cfg.price_outlier_high} * m.med) AS is_price_outlier,
            year(t.t_dat)::SMALLINT AS year,
            month(t.t_dat)::TINYINT AS month
        FROM transactions t
        JOIN clean_customers c USING (customer_id)
        JOIN clean_articles  a USING (article_id)
        JOIN med m USING (article_id)
    """


INTERACTIONS_SQL = """
    SELECT
        t_dat,
        customer_idx,
        article_idx,
        count(*)::SMALLINT                                   AS quantity,
        sum(price)                                           AS revenue,
        count(*) FILTER (WHERE sales_channel_id = 2)::SMALLINT AS qty_channel_2,
        bool_or(is_price_outlier)                            AS any_price_outlier,
        year(t_dat)::SMALLINT AS year,
        month(t_dat)::TINYINT AS month
    FROM clean_transactions
    GROUP BY t_dat, customer_idx, article_idx
"""


def register_clean_views(
    con: duckdb.DuckDBPyConnection, out: dict[str, Path], only: tuple[str, ...] | None = None
) -> None:
    """Bind ``clean_<name>`` views directly to processed outputs (independent of the interim view names)."""
    for name in only or ("customers", "articles", "transactions", "interactions"):
        path = out[name]
        src = (
            f"read_parquet({_lit(path / '**' / '*.parquet')}, hive_partitioning = true)"
            if name in ("transactions", "interactions")
            else f"read_parquet({_lit(path)})"
        )
        con.execute(f"CREATE OR REPLACE VIEW clean_{name} AS SELECT * FROM {src}")


# --------------------------------------------------------------------------- pipeline
def run_preprocessing(
    con: duckdb.DuckDBPyConnection,
    out: dict[str, Path],
    cfg: PreprocessingSettings,
    compression: str = "zstd",
) -> dict[str, Any]:
    """Build processed datasets from views ``transactions``/``customers``/``articles`` (interim).

    ``out`` keys: customers, articles, transactions, interactions. Returns a summary dict (aggregates only).
    """
    placeholder = detect_postal_placeholder(con, cfg.postal_placeholder_min_share)
    placeholder_rows = (
        con.execute("SELECT count(*) FROM customers WHERE postal_code = ?", [placeholder]).fetchall()[0][0]
        if placeholder is not None
        else 0
    )

    _copy(con, clean_customers_sql(), out["customers"], compression)
    _copy(con, CLEAN_ARTICLES_SQL, out["articles"], compression)
    register_clean_views(con, out, only=("customers", "articles"))

    _copy(con, clean_transactions_sql(cfg), out["transactions"], compression, partitioned=True)
    register_clean_views(con, out, only=("transactions",))
    _copy(con, INTERACTIONS_SQL, out["interactions"], compression, partitioned=True)
    register_clean_views(con, out, only=("interactions",))
    summary = summarize(con)
    summary["customers"]["postal_code_placeholder"] = (
        placeholder_rows  # counted on interim; the column is not in processed
    )
    return {
        "schema_version": PROCESSED_SCHEMA_VERSION,
        "postal_placeholder_detected": placeholder is not None,
        **summary,
    }


def summarize(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    q = lambda sql: con.execute(sql).fetchall()[0]  # noqa: E731
    c = q(
        """SELECT count(*), count(*) FILTER (WHERE age_missing), NULL,
                  count(*) FILTER (WHERE fn_subscribed), count(*) FILTER (WHERE is_active),
                  count(*) FILTER (WHERE fashion_news_frequency = 'UNKNOWN'),
                  count(*) FILTER (WHERE club_member_status = 'UNKNOWN')
           FROM clean_customers"""
    )
    a = q(
        "SELECT count(*), count(*) FILTER (WHERE is_unknown_category), count(*) FILTER (WHERE detail_desc = '') FROM clean_articles"
    )
    t = q("SELECT count(*), count(*) FILTER (WHERE is_price_outlier) FROM clean_transactions")
    i = q(
        """SELECT count(*), sum(quantity), max(quantity), count(*) FILTER (WHERE quantity > 1),
                  count(*) FILTER (WHERE quantity > 10) FROM clean_interactions"""
    )
    return {
        "customers": {
            "rows": c[0],
            "age_missing": c[1],
            "postal_code_placeholder": c[2],
            "fn_subscribed": c[3],
            "is_active": c[4],
            "fashion_news_frequency_unknown": c[5],
            "club_member_status_unknown": c[6],
        },
        "articles": {"rows": a[0], "unknown_category": a[1], "empty_description": a[2]},
        "transactions": {"rows": t[0], "price_outliers": t[1]},
        "interactions": {
            "rows": i[0],
            "total_quantity": int(i[1]),
            "max_quantity": i[2],
            "multi_unit_rows": i[3],
            "rows_above_weight_cap": i[4],
        },
    }


# --------------------------------------------------------------------------- output contract
CONTRACT_CHECKS: dict[str, str] = {
    # name -> SQL returning a single boolean (true = pass)
    "transactions_lossless": "SELECT (SELECT count(*) FROM clean_transactions) = (SELECT count(*) FROM transactions)",
    "interactions_quantity_lossless": "SELECT (SELECT sum(quantity) FROM clean_interactions) = (SELECT count(*) FROM transactions)",
    "revenue_lossless": """SELECT abs((SELECT sum(revenue) FROM clean_interactions) - (SELECT sum(price) FROM transactions))
                                  < 1e-6 * (SELECT sum(price) FROM transactions)""",
    "customers_lossless": "SELECT (SELECT count(*) FROM clean_customers) = (SELECT count(*) FROM customers)",
    "articles_lossless": "SELECT (SELECT count(*) FROM clean_articles) = (SELECT count(*) FROM articles)",
    "customer_idx_dense_unique": """SELECT count(DISTINCT customer_idx) = count(*) AND min(customer_idx) = 0
                                           AND max(customer_idx) = count(*) - 1 FROM clean_customers""",
    "article_idx_dense_unique": """SELECT count(DISTINCT article_idx) = count(*) AND min(article_idx) = 0
                                          AND max(article_idx) = count(*) - 1 FROM clean_articles""",
    "article_idx_follows_article_id_order": """SELECT bool_and(ok) FROM (
              SELECT article_id > lag(article_id) OVER (ORDER BY article_idx) OR article_idx = 0 AS ok FROM clean_articles)""",
    "transactions_no_null_keys": """SELECT count(*) FILTER (WHERE customer_idx IS NULL OR article_idx IS NULL
                                           OR t_dat IS NULL OR price IS NULL) = 0 FROM clean_transactions""",
    "interactions_unique_grain": """SELECT count(*) = (SELECT count(*) FROM (SELECT DISTINCT t_dat, customer_idx, article_idx
                                           FROM clean_interactions)) FROM clean_interactions""",
    "news_frequency_canonical": """SELECT bool_and(fashion_news_frequency IN ('NONE', 'REGULARLY', 'MONTHLY', 'UNKNOWN'))
                                   FROM clean_customers""",
    "club_status_canonical": """SELECT bool_and(club_member_status IN ('ACTIVE', 'PRE-CREATE', 'LEFT CLUB', 'UNKNOWN'))
                                FROM clean_customers""",
    "id_mapping_roundtrip": """SELECT count(*) = 0 FROM (
              SELECT customer_id, article_id FROM transactions
              EXCEPT ALL
              SELECT c.customer_id, a.article_id FROM clean_transactions t
              JOIN clean_customers c USING (customer_idx) JOIN clean_articles a USING (article_idx))""",
}


def validate_outputs(con: duckdb.DuckDBPyConnection, skip: set[str] | None = None) -> dict[str, bool]:
    """Run the processed-data contract. Needs interim views and ``clean_*`` views registered."""
    skip = skip or set()
    return {name: bool(con.execute(sql).fetchall()[0][0]) for name, sql in CONTRACT_CHECKS.items() if name not in skip}
