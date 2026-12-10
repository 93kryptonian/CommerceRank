"""DuckDB connection factory with the project's memory/thread budget."""

from __future__ import annotations

from pathlib import Path

import duckdb

from commercerank.config import Settings, get_settings


def connect(database: str | Path = ":memory:", settings: Settings | None = None) -> duckdb.DuckDBPyConnection:
    s = settings or get_settings()
    s.duckdb.temp_directory.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(database))
    con.execute(f"SET memory_limit = '{s.duckdb.memory_limit}'")
    con.execute(f"SET threads = {int(s.duckdb.threads)}")
    con.execute(f"SET temp_directory = '{s.duckdb.temp_directory}'")
    con.execute("SET preserve_insertion_order = false")  # lower memory for large COPYs
    return con
