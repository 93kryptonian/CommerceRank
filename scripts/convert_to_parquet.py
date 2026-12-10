"""Convert raw CSVs to typed Parquet (data/interim) and verify row counts round-trip."""

from __future__ import annotations

import time

from commercerank.config import get_settings
from commercerank.data.convert import write_table, write_transactions
from commercerank.data.db import connect
from commercerank.data.ingest import register_interim_views, register_raw_views
from commercerank.utils.logging import get_logger

log = get_logger()


def main() -> None:
    s = get_settings()
    con = connect()
    register_raw_views(con, {t: s.raw_path(t) for t in ("transactions", "customers", "articles")})
    comp = s.parquet.compression

    for name, fn in (
        ("articles", lambda: write_table(con, "raw_articles", s.interim_articles, comp)),
        ("customers", lambda: write_table(con, "raw_customers", s.interim_customers, comp)),
        ("transactions", lambda: write_transactions(con, s.interim_transactions_dir, comp, s.parquet.row_group_size)),
    ):
        t0 = time.time()
        fn()
        log.info("converted", table=name, secs=round(time.time() - t0, 1))

    # Round-trip check: raw and processed row counts must match exactly.
    register_interim_views(con, s)
    for t in ("transactions", "customers", "articles"):
        raw_n = con.execute(f"SELECT count(*) FROM raw_{t}").fetchone()[0]
        pq_n = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        log.info("row count check", table=t, raw=raw_n, parquet=pq_n, ok=raw_n == pq_n)
        if raw_n != pq_n:
            raise SystemExit(f"Row count mismatch for {t}: raw={raw_n} parquet={pq_n}")


if __name__ == "__main__":
    main()
