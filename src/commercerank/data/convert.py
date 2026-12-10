"""CSV -> Parquet conversion (typed, zstd, transactions hive-partitioned by year/month)."""

from __future__ import annotations

import shutil
from pathlib import Path

import duckdb


def _lit(p: Path | str) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def write_transactions(
    con: duckdb.DuckDBPyConnection,
    out_dir: Path,
    compression: str = "zstd",
    row_group_size: int = 1_000_000,
) -> None:
    """Write ``raw_transactions`` partitioned by year/month.

    No deduplication: identical (customer, article, date, price) rows are
    legitimate multi-unit purchases.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
            SELECT
                t_dat,
                customer_id,
                article_id,
                price,
                sales_channel_id,
                year(t_dat)::SMALLINT  AS year,
                month(t_dat)::TINYINT  AS month
            FROM raw_transactions
        )
        TO {_lit(out_dir)} (
            FORMAT parquet,
            COMPRESSION {compression},
            ROW_GROUP_SIZE {int(row_group_size)},
            PARTITION_BY (year, month)
        )
        """
    )


def write_table(
    con: duckdb.DuckDBPyConnection,
    view: str,
    out_file: Path,
    compression: str = "zstd",
) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY (SELECT * FROM {view}) TO {_lit(out_file)} (FORMAT parquet, COMPRESSION {compression})")
