"""Build point-in-time product features for every evaluation fold.

    data/features/product_features/<fold>/product_features.parquet  (+ meta.json)
    reports/product_features_report.{json,md}

Exits 1 if any contract check fails. Usage: uv run python scripts/build_product_features.py [--folds ...]
"""

from __future__ import annotations

import argparse
import json
import time

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold
from commercerank.features.customer import load_feature_config
from commercerank.features.product import (
    build_product_features,
    feature_columns,
    signal_table,
    validate_product_features,
)
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()
DESCRIBE = [
    "n_sales_total", "sales_7d", "sales_28d", "pop_rank_28d", "momentum_7d_vs_28d", "median_price",
    "price_ratio_28d_vs_median", "days_since_first_sale", "days_since_last_sale", "repeat_buyer_share", "share_channel2",
]  # fmt: skip


def describe(con, path) -> dict:
    out = {}
    for c in DESCRIBE:
        mn, p50, p90, mx, nulls, n = con.execute(
            f"""SELECT min({c}), quantile_cont({c}, 0.5), quantile_cont({c}, 0.9), max({c}),
                       count(*) FILTER (WHERE {c} IS NULL), count(*) FROM read_parquet('{path}')"""
        ).fetchall()[0]
        out[c] = {"min": mn, "p50": p50, "p90": p90, "max": mx, "null_share": nulls / n}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*")
    args = ap.parse_args()
    s = get_settings()
    fcfg = load_feature_config()
    splits = s.paths.features_dir / "splits"
    names = args.folds or sorted(p.name for p in splits.iterdir() if p.is_dir())
    con = connect()
    register_processed_views(con, s)

    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "feature_version": fcfg.product_feature_version,
        "n_columns": len(feature_columns(fcfg.product)),
        "folds": {},
    }
    failed = False
    for name in names:
        fold = load_fold(splits, name)
        out_dir = s.paths.features_dir / "product_features" / name
        path = out_dir / "product_features.parquet"
        t0 = time.time()
        build_product_features(con, fold.cutoff, fcfg.product, path, s.parquet.compression)
        build_s = time.time() - t0
        checks = validate_product_features(con, fcfg.product, path, fold.cutoff)
        ok = all(checks.values())
        failed |= not ok
        (out_dir / "meta.json").write_text(
            json.dumps(
                {
                    "feature_version": fcfg.product_feature_version,
                    "cutoff": fold.cutoff.isoformat(),
                    "fold": name,
                    "columns": feature_columns(fcfg.product),
                    "config": fcfg.product.model_dump(),
                },
                indent=2,
            )
        )
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{path}')").fetchall()[0][0]
        entry = {
            "cutoff": fold.cutoff.isoformat(),
            "rows": rows,
            "size_mb": round(path.stat().st_size / 2**20, 2),
            "build_seconds": round(build_s, 1),
            "n_checks": len(checks),
            "contract_passed": ok,
            "failed_checks": [k for k, v in checks.items() if not v],
            "signal": signal_table(con, path, splits / name / "labels.parquet"),
        }
        if fold.role == "validation":
            entry["describe"] = describe(con, path)
        report["folds"][name] = entry
        log.info("features", fold=name, rows=rows, secs=entry["build_seconds"], contract=ok)

    suffix = "_partial" if args.folds else ""
    (s.paths.reports_dir / f"product_features_report{suffix}.json").write_text(
        json.dumps(round_floats(report), indent=2, default=str)
    )
    if not args.folds:
        (s.paths.reports_dir / "product_features_report.md").write_text(to_markdown(report))
    if failed:
        raise SystemExit(1)


def to_markdown(r: dict) -> str:
    val = next((n for n in r["folds"] if n.endswith("validation")), None)
    first = next(iter(r["folds"].values()))
    L = [
        "# Product Features Report",
        "",
        f"Feature version `{r['feature_version']}` · {r['n_columns']} columns · {first['n_checks']} contract checks per fold · "
        "rows = articles with at least one sale up to each fold's cutoff.",
        "",
        "| Fold | Cutoff | Articles | Size (MB) | Build (s) | Contract |",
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
            f"## Univariate signal against the next 7 days (fold `{val}`)",
            "",
            f"{sg['articles_with_history']:,} articles have history; **{sg['share_selling_next_week']:.1%}** of them sell next week. "
            f"**{sg['label_pairs_on_articles_with_features']:.1%}** of the {sg['label_pairs']:,} label pairs are on articles that have "
            "features; the rest are unseen articles (the ceiling for any history-based source).",
            "",
        ]
        for feat, rows in sg["buckets"].items():
            L += [
                f"**{feat}**",
                "",
                "| Bucket | Articles | Sell next week | Mean buyers next week |",
                "|---|--:|--:|--:|",
            ]
            for b in rows:
                share = "–" if b["share_selling"] is None else f"{b['share_selling']:.1%}"
                mean = "–" if b["mean_next_buyers"] is None else f"{b['mean_next_buyers']:.2f}"
                L.append(f"| {b['bucket']} | {b['articles']:,} | {share} | {mean} |")
            L.append("")
        L += [
            f"## Distributions (fold `{val}`)",
            "",
            "| Feature | min | median | p90 | max | null share |",
            "|---|--:|--:|--:|--:|--:|",
        ]
        for c, d in r["folds"][val]["describe"].items():
            g = lambda v: "–" if v is None else f"{v:,.3g}"  # noqa: E731
            L.append(
                f"| `{c}` | {g(d['min'])} | {g(d['p50'])} | {g(d['p90'])} | {g(d['max'])} | {d['null_share']:.1%} |"
            )
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
