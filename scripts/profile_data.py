"""Profile the datasets with DuckDB SQL -> reports/data_profile.json.

Usage: uv run python scripts/profile_data.py [--source raw|interim]
"""

from __future__ import annotations

import argparse
import json
import time

from commercerank.config import get_settings
from commercerank.data import profile as P
from commercerank.data.db import connect
from commercerank.data.ingest import register_interim_views, register_raw_views
from commercerank.utils.logging import get_logger

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["raw", "interim"], default="interim")
    args = ap.parse_args()

    s = get_settings()
    con = connect()
    if args.source == "raw":
        register_raw_views(con, {t: s.raw_path(t) for t in ("transactions", "customers", "articles")})
        views = {"tx": "raw_transactions", "customers": "raw_customers", "articles": "raw_articles"}
    else:
        register_interim_views(con, s)
        views = {"tx": "transactions", "customers": "customers", "articles": "articles"}

    t0 = time.time()
    report = {
        "source": args.source,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "transactions": P.profile_transactions(con, views["tx"]),
        "customers": P.profile_customers(con, views["customers"]),
        "articles": P.profile_articles(con, views["articles"]),
        "referential_integrity": P.referential_integrity(con, views["tx"], views["customers"], views["articles"]),
    }
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    out = s.paths.reports_dir / "data_profile.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    log.info("profile written", path=str(out), secs=report["elapsed_seconds"])


if __name__ == "__main__":
    main()
