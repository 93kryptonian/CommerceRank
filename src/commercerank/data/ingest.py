"""Lazy raw ingestion: DuckDB views over the raw CSVs with explicit schemas.

Nothing is materialised here; every query streams from disk. Views:
``raw_transactions``, ``raw_customers``, ``raw_articles``.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from commercerank.config import Settings
from commercerank.data.schemas import RAW_SCHEMAS


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _columns_struct(schema: dict[str, str]) -> str:
    items = ", ".join(f"{_sql_literal(c)}: {_sql_literal(t)}" for c, t in schema.items())
    return "{" + items + "}"


def read_csv_sql(path: Path, table: str) -> str:
    """SQL expression that reads one raw CSV with its declared schema (strict)."""
    schema = RAW_SCHEMAS[table]
    return (
        f"read_csv({_sql_literal(str(path))}, header = true, delim = ',', quote = '\"', "
        f"columns = {_columns_struct(schema)}, dateformat = '%Y-%m-%d', strict_mode = true)"
    )


def register_raw_views(con: duckdb.DuckDBPyConnection, raw_paths: dict[str, Path]) -> None:
    """Create ``raw_<table>`` views for each table in ``raw_paths``."""
    for table, path in raw_paths.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"Raw file for '{table}' not found: {path}")
        con.execute(f"CREATE OR REPLACE VIEW raw_{table} AS SELECT * FROM {read_csv_sql(path, table)}")


def register_parquet_views(
    con: duckdb.DuckDBPyConnection,
    transactions_dir: Path,
    customers_parquet: Path,
    articles_parquet: Path,
    interactions_dir: Path | None = None,
) -> None:
    """Create ``transactions`` / ``customers`` / ``articles`` (and optionally ``interactions``) views."""
    tx_glob = _sql_literal(str(transactions_dir / "**" / "*.parquet"))
    con.execute(
        f"CREATE OR REPLACE VIEW transactions AS SELECT * FROM read_parquet({tx_glob}, hive_partitioning = true)"
    )
    con.execute(
        f"CREATE OR REPLACE VIEW customers AS SELECT * FROM read_parquet({_sql_literal(str(customers_parquet))})"
    )
    con.execute(f"CREATE OR REPLACE VIEW articles AS SELECT * FROM read_parquet({_sql_literal(str(articles_parquet))})")
    if interactions_dir is not None:
        ix_glob = _sql_literal(str(interactions_dir / "**" / "*.parquet"))
        con.execute(
            f"CREATE OR REPLACE VIEW interactions AS SELECT * FROM read_parquet({ix_glob}, hive_partitioning = true)"
        )


def register_interim_views(con: duckdb.DuckDBPyConnection, s: Settings) -> None:
    """Typed 1:1 copy of the raw data (string IDs). Used by quality checks, profiling and EDA."""
    register_parquet_views(con, s.interim_transactions_dir, s.interim_customers, s.interim_articles)


def register_processed_views(con: duckdb.DuckDBPyConnection, s: Settings) -> None:
    """Cleaned, integer-keyed data (Day 4 output). Used by features, retrieval and ranking."""
    register_parquet_views(
        con, s.processed_transactions_dir, s.processed_customers, s.processed_articles, s.processed_interactions_dir
    )
