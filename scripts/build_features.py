"""Build point-in-time customer features for every evaluation fold.

    data/features/customer_features/<fold>/customer_features.parquet  (+ meta.json)
    reports/customer_features_report.{json,md}

Exits 1 if any contract check fails. Usage: uv run python scripts/build_features.py [--folds w01_validation ...]
"""

from __future__ import annotations

import argparse
import json
import time

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold
from commercerank.features.customer import (
    build_customer_features,
    feature_columns,
    feature_meta,
    load_feature_config,
    signal_table,
    validate_customer_features,
    write_meta,
)
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()
DESCRIBE_COLS = [
    "n_items", "n_baskets", "days_since_last", "tenure_days", "baskets_per_30d", "avg_gap_days",
    "items_28d", "avg_price", "price_rel_article", "share_channel2", "n_product_types", "top_product_type_share", "pg_entropy",
]  # fmt: skip


def describe(con, path) -> dict:
    out = {}
    for c in DESCRIBE_COLS:
        mn, p50, p90, mx, nulls, n = con.execute(
            f"""SELECT min({c}), quantile_cont({c}, 0.5), quantile_cont({c}, 0.9), max({c}),
                       count(*) FILTER (WHERE {c} IS NULL), count(*) FROM read_parquet('{path}')"""
        ).fetchall()[0]
        out[c] = {"min": mn, "p50": p50, "p90": p90, "max": mx, "null_share": nulls / n}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", help="fold names (default: all)")
    args = ap.parse_args()

    s = get_settings()
    cfg = load_feature_config()
    splits = s.paths.features_dir / "splits"
    names = args.folds or sorted(p.name for p in splits.iterdir() if p.is_dir())
    con = connect()
    register_processed_views(con, s)

    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "feature_version": cfg.feature_version,
        "n_columns": len(feature_columns(cfg.customer)),
        "folds": {},
    }
    failed = False
    for name in names:
        fold = load_fold(splits, name)
        out_dir = s.paths.features_dir / "customer_features" / name
        path = out_dir / "customer_features.parquet"
        t0 = time.time()
        build_customer_features(con, fold.cutoff, cfg.customer, path, s.parquet.compression)
        build_s = time.time() - t0
        checks = validate_customer_features(con, cfg.customer, path, fold.cutoff)
        ok = all(checks.values())
        failed |= not ok
        write_meta(out_dir / "meta.json", feature_meta(cfg, fold.cutoff, name))
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{path}')").fetchall()[0][0]
        entry = {
            "cutoff": fold.cutoff.isoformat(),
            "rows": rows,
            "size_mb": round(path.stat().st_size / 2**20, 1),
            "build_seconds": round(build_s, 1),
            "contract_passed": ok,
            "failed_checks": [k for k, v in checks.items() if not v],
            "signal": signal_table(con, path, splits / name / "labels.parquet"),
        }
        if fold.role == "validation":
            entry["describe"] = describe(con, path)
        report["folds"][name] = entry
        log.info("features", fold=name, rows=rows, mb=entry["size_mb"], secs=entry["build_seconds"], contract=ok)

    suffix = "" if not args.folds else "_partial"
    (s.paths.reports_dir / f"customer_features_report{suffix}.json").write_text(
        json.dumps(round_floats(report), indent=2, default=str)
    )
    if not args.folds:
        (s.paths.reports_dir / "customer_features_report.md").write_text(to_markdown(report, cfg))
    if failed:
        raise SystemExit(1)


def to_markdown(r: dict, cfg) -> str:
    val = next((n for n in r["folds"] if n.endswith("validation")), None)
    L = [
        "# Customer Features Report",
        "",
        f"Feature version `{r['feature_version']}` · {r['n_columns']} columns · point-in-time: each fold uses history up to its own cutoff only.",
        "",
        "| Fold | Cutoff | Customers with history | Size (MB) | Build (s) | Contract |",
        "|---|---|--:|--:|--:|---|",
    ]
    for n, f in r["folds"].items():
        L.append(
            f"| `{n}` | {f['cutoff']} | {f['rows']:,} | {f['size_mb']} | {f['build_seconds']} | {'✅' if f['contract_passed'] else '❌ ' + ', '.join(f['failed_checks'])} |"
        )
    if val:
        sg = r["folds"][val]["signal"]
        L += [
            "",
            f"## Univariate signal — next-week purchase rate (fold `{val}`)",
            "",
            f"Population: all {sg['customers_with_history']:,} customers with history. Base rate: **{sg['base_rate']:.2%}**.",
            "",
        ]
        for feat, rows in sg["buckets"].items():
            L += [f"**{feat}**", "", "| Bucket | Customers | Buys in next 7 days | Lift vs base |", "|---|--:|--:|--:|"]
            for b in rows:
                L.append(
                    f"| {b['bucket']} | {b['customers']:,} | {b['buy_rate']:.2%} | {b['buy_rate'] / sg['base_rate']:.1f}× |"
                )
            L.append("")
        L += [
            f"## Distributions (fold `{val}`)",
            "",
            "| Feature | min | median | p90 | max | null share |",
            "|---|--:|--:|--:|--:|--:|",
        ]
        for c, d in r["folds"][val]["describe"].items():
            f = lambda v: "–" if v is None else f"{v:,.3g}"  # noqa: E731
            L.append(
                f"| `{c}` | {f(d['min'])} | {f(d['p50'])} | {f(d['p90'])} | {f(d['max'])} | {d['null_share']:.1%} |"
            )
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
