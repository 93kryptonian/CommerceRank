"""Build processed (clean, integer-keyed) datasets from the interim layer.

Writes data/processed/{customers,articles}.parquet, transactions/, interactions/ and
reports/preprocessing_report_v2.json (processed schema 2; the schema-1 report is kept as history).
Exits 1 if any output-contract check fails.
"""

from __future__ import annotations

import json
import time

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_interim_views
from commercerank.data.preprocess import run_preprocessing, validate_outputs
from commercerank.utils.logging import get_logger

log = get_logger()


def main() -> None:
    s = get_settings()
    con = connect()
    register_interim_views(con, s)

    t0 = time.time()
    summary = run_preprocessing(
        con,
        out={
            "customers": s.processed_customers,
            "articles": s.processed_articles,
            "transactions": s.processed_transactions_dir,
            "interactions": s.processed_interactions_dir,
        },
        cfg=s.preprocessing,
        compression=s.parquet.compression,
    )
    build_s = round(time.time() - t0, 1)
    log.info("processed datasets written", secs=build_s)

    t1 = time.time()
    checks = validate_outputs(con)
    for name, ok in checks.items():
        log.info("contract", check=name, ok=ok)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": s.preprocessing.model_dump(),
        "build_seconds": build_s,
        "validate_seconds": round(time.time() - t1, 1),
        "summary": summary,
        "contract": checks,
        "contract_passed": all(checks.values()),
    }
    out = s.paths.reports_dir / "preprocessing_report_v2.json"
    out.write_text(json.dumps(report, indent=2))
    log.info("report written", path=str(out), contract_passed=report["contract_passed"])
    if not report["contract_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
