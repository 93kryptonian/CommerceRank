"""P0-8 one-off: rewrite processed customers.parquet in place without the postal columns (processed schema 2).

Approved decision C8: in place and without a backup, because a backup would keep exactly the column being removed; the
file can be rebuilt from raw and interim (scripts/preprocess.py, which now writes schema 2).

Checks before the file is replaced (any failure leaves the old file untouched):
  - the new file is built by the same SQL the pipeline now uses (clean_customers_sql);
  - row count, customer_idx and every kept column are identical to the old file (EXCEPT ALL in both directions);
  - the new file has no column containing "postal".
Writes reports/processed_schema_v2_migration.json (aggregates only; no identifier or postal value is printed or stored).
Light compute (seconds). Never touches transactions, interactions, articles, features or w00_test.

    uv run python scripts/migrate_processed_customers_v2.py
"""

from __future__ import annotations

import json
import os
import time

import polars as pl

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_interim_views
from commercerank.data.preprocess import PROCESSED_SCHEMA_VERSION, _lit, clean_customers_sql


def main() -> int:
    s = get_settings()
    path = s.processed_customers
    old_cols = pl.read_parquet_schema(path)
    if not [c for c in old_cols if "postal" in c]:
        print("processed customers already have no postal columns: nothing to do")
        return 0
    con = connect()
    register_interim_views(con, s)
    tmp = path.with_suffix(".v2.tmp.parquet")
    con.execute(f"COPY ({clean_customers_sql()}) TO {_lit(tmp)} (FORMAT parquet, COMPRESSION {s.parquet.compression})")
    new_cols = list(pl.read_parquet_schema(tmp))
    kept = [c for c in old_cols if "postal" not in c]
    sel = ", ".join(kept)
    q = lambda sql: con.execute(sql).fetchall()[0][0]  # noqa: E731
    checks = {
        "same_columns_minus_postal": new_cols == kept,
        "no_postal_column": not [c for c in new_cols if "postal" in c],
        "same_rows": q(f"SELECT count(*) FROM read_parquet({_lit(path)})") == q(f"SELECT count(*) FROM read_parquet({_lit(tmp)})"),
        "old_minus_new_empty": q(f"SELECT count(*) FROM (SELECT {sel} FROM read_parquet({_lit(path)}) EXCEPT ALL SELECT {sel} FROM read_parquet({_lit(tmp)}))") == 0,
        "new_minus_old_empty": q(f"SELECT count(*) FROM (SELECT {sel} FROM read_parquet({_lit(tmp)}) EXCEPT ALL SELECT {sel} FROM read_parquet({_lit(path)}))") == 0,
    }  # fmt: skip
    record = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "decision": "C8 (owner, G0): rewrite in place without a backup",
        "processed_schema_version": PROCESSED_SCHEMA_VERSION,
        "file": "data/processed/customers.parquet",
        "dropped_columns": [c for c in old_cols if "postal" in c],
        "kept_columns": kept,
        "rows": q(f"SELECT count(*) FROM read_parquet({_lit(tmp)})"),
        "checks": checks,
        "passed": all(checks.values()),
    }
    if not record["passed"]:
        tmp.unlink()
        print(json.dumps(record["checks"], indent=2))
        return 1
    os.replace(tmp, path)
    out = s.paths.reports_dir / "processed_schema_v2_migration.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"processed customers rewritten (schema {PROCESSED_SCHEMA_VERSION}, {record['rows']:,} rows); record -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
