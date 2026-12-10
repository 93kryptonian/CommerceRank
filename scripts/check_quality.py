"""Run the data quality contract -> reports/data_quality_report.{json,md}.

Exit code 1 if any rule fails (usable as a pipeline gate).
Usage: uv run python scripts/check_quality.py [--source raw|interim]
"""

from __future__ import annotations

import argparse
import json
import time

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_interim_views, register_raw_views
from commercerank.data.quality import CheckResult, load_quality_config, run_checks, summarize
from commercerank.utils.logging import get_logger

log = get_logger()
ICON = {"pass": "✅", "warn": "⚠️", "fail": "❌", "info": "ℹ️"}


def to_markdown(meta: dict, results: list[CheckResult]) -> str:
    s = meta["summary"]
    lines = [
        "# Data Quality Report",
        "",
        f"Source: `{meta['source']}` · generated {meta['generated_at']} · {meta['elapsed_seconds']} s",
        "",
        f"**{s['pass']} pass · {s['warn']} warn · {s['fail']} fail · {s['info']} info** ({s['total']} rules)",
        "",
    ]
    for table in ("transactions", "customers", "articles"):
        lines += [
            f"## {table.capitalize()}",
            "",
            "| | Rule | Failing | Total | Ratio | Description |",
            "|---|---|--:|--:|--:|---|",
        ]
        for r in (r for r in results if r.table == table):
            lines.append(
                f"| {ICON[r.status]} | `{r.id}` | {r.failing:,} | {r.total:,} | {r.ratio:.4%} | {r.description} |"
            )
        lines.append("")
    actions = [r for r in results if r.action]
    if actions:
        lines += [
            "## Handling decisions (input to Day 4 preprocessing)",
            "",
            "| Rule | Status | Action |",
            "|---|---|---|",
        ]
        lines += [f"| `{r.id}` | {ICON[r.status]} {r.status} | {r.action} |" for r in actions]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["raw", "interim"], default="interim")
    args = ap.parse_args()

    s = get_settings()
    con = connect()
    if args.source == "raw":
        register_raw_views(con, {t: s.raw_path(t) for t in ("transactions", "customers", "articles")})
        views = {t: f"raw_{t}" for t in ("transactions", "customers", "articles")}
    else:
        register_interim_views(con, s)
        views = {t: t for t in ("transactions", "customers", "articles")}

    cfg = load_quality_config()
    t0 = time.time()
    results = run_checks(con, cfg, views)
    meta = {
        "source": args.source,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "summary": summarize(results),
    }
    report = {**meta, "checks": [r.model_dump() for r in results]}
    out_dir = s.paths.reports_dir
    (out_dir / "data_quality_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "data_quality_report.md").write_text(to_markdown(meta, results))

    for r in results:
        log.info(r.id, status=r.status, failing=r.failing, ratio=f"{r.ratio:.4%}")
    log.info("quality report written", **meta["summary"], secs=meta["elapsed_seconds"])
    if meta["summary"]["fail"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
