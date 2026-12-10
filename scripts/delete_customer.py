"""Partial deletion, category A (docs/deployment.md): remove one customer from HMAC serving stores and app logs.

    COMMERCERANK_ID_KEY=... uv run python scripts/delete_customer.py --store artifacts/serving_hmac_none [--log app.log] [--dry-run]

The customer id is read from a hidden prompt (or one line on stdin), never from the command line, so it does not land in
shell history or process listings. Output is counts only. Restart the API afterwards: it holds the store in memory.
Categories B to D (raw, interim, processed mapping, features, scores, reports, deprecated stores, model weights, Docker
logs, backups) are NOT handled here; the procedure document lists who does what.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

from commercerank.serving.deletion import delete_customer
from commercerank.serving.identity import IdentityKey
from commercerank.serving.store import CUSTOMER_ID_RE


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", action="append", type=Path, default=[], help="HMAC-keyed store directory (repeatable)")
    ap.add_argument("--log", action="append", type=Path, default=[], help="application log file (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not a.store and not a.log:
        ap.error("give at least one --store or --log")
    ident = IdentityKey.from_env()
    assert ident is not None
    cid = (getpass.getpass("customer id (hidden): ") if sys.stdin.isatty() else sys.stdin.readline()).strip()
    if not CUSTOMER_ID_RE.match(cid):
        print("not a 64-character customer id; nothing done")
        return 2
    res = delete_customer(cid, ident, a.store, a.log, dry_run=a.dry_run)
    verb = "would remove" if a.dry_run else "removed"
    print(f"{verb}: {res.pool_rows_removed} pool rows; log lines: {sum(res.log_lines_removed.values())}")
    if not res.found:
        print("the customer was not found in the given stores or logs")
    if res.pool_rows_removed and not a.dry_run:
        print("restart the API so the in-memory store no longer holds the removed rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
