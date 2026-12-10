"""Content fingerprints of every pipeline output.

Order-independent and duplicate-sensitive (sum of 64-bit row hashes as HUGEINT), so two builds from the same raw
files must produce identical fingerprints regardless of parallelism or file layout. Floats are rounded where a
parallel summation order could change the last bits (revenue).
"""

from __future__ import annotations

import json
from typing import Any

import duckdb

from commercerank.config import Settings
from commercerank.data.ingest import register_interim_views
from commercerank.data.preprocess import register_clean_views
from commercerank.evaluation.split import load_fold
from commercerank.features.customer import feature_columns as customer_columns
from commercerank.features.customer import load_feature_config
from commercerank.features.product import feature_columns as product_columns

# reports/data_fingerprint.json is the schema-1 record (history, never rewritten); schema 2 writes the versioned file below
FINGERPRINT_FILE = "data_fingerprint_v2.json"

TABLES = {
    # name -> (view, hashed expression)
    "interim.transactions": ("transactions", "t_dat, customer_id, article_id, price, sales_channel_id"),
    "interim.customers": (
        "customers",
        "customer_id, FN, Active, club_member_status, fashion_news_frequency, age, postal_code",
    ),
    "interim.articles": (
        "articles",
        "article_id, product_code, prod_name, product_type_no, department_no, detail_desc",
    ),
    "processed.customers": (
        "clean_customers",
        "customer_idx, customer_id, fn_subscribed, is_active, club_member_status, fashion_news_frequency, age, "
        "age_bucket",  # processed schema 2: no postal columns (P0-8); the v1 fingerprint file keeps the old hash
    ),
    "processed.articles": ("clean_articles", "article_idx, article_id, product_code, detail_desc, is_unknown_category"),
    "processed.transactions": (
        "clean_transactions",
        "t_dat, customer_idx, article_idx, price, sales_channel_id, is_price_outlier",
    ),
    "processed.interactions": (
        "clean_interactions",
        "t_dat, customer_idx, article_idx, quantity, round(revenue, 9), qty_channel_2, any_price_outlier",
    ),
}


def compute_fingerprints(con: duckdb.DuckDBPyConnection, s: Settings) -> dict[str, Any]:
    """Fingerprint interim, processed and split outputs (raw-file checksums come from ``raw_manifest.json``)."""
    register_interim_views(con, s)
    register_clean_views(
        con,
        {
            "customers": s.processed_customers,
            "articles": s.processed_articles,
            "transactions": s.processed_transactions_dir,
            "interactions": s.processed_interactions_dir,
        },
    )
    out: dict[str, Any] = {}
    for name, (view, cols) in TABLES.items():
        rows, h = con.execute(f"SELECT count(*), sum(hash({cols})::HUGEINT) FROM {view}").fetchall()[0]
        out[name] = {"rows": rows, "hash": str(h)}

    splits = s.paths.features_dir / "splits"
    for d in sorted(p for p in splits.iterdir() if p.is_dir()):
        f = load_fold(splits, d.name)
        lab = f"read_parquet('{d / 'labels.parquet'}')"
        tc = f"read_parquet('{d / 'target_customers.parquet'}')"
        r1 = con.execute(
            f"SELECT count(*), sum(hash(customer_idx, article_idx, quantity)::HUGEINT) FROM {lab}"
        ).fetchall()[0]
        r2 = con.execute(
            f"SELECT count(*), sum(hash(customer_idx, n_target_articles, history_segment, hist_baskets)::HUGEINT) FROM {tc}"
        ).fetchall()[0]
        out[f"splits.{f.name}.labels"] = {"rows": r1[0], "hash": str(r1[1])}
        out[f"splits.{f.name}.target_customers"] = {"rows": r2[0], "hash": str(r2[1])}

    fcfg = load_feature_config()
    for kind, cols_fn, cfg_part, fname in (
        ("customer", customer_columns, fcfg.customer, "customer_features"),
        ("product", product_columns, fcfg.product, "product_features"),
    ):
        root = s.paths.features_dir / fname
        if not root.exists():
            continue
        cols = ", ".join(cols_fn(cfg_part))
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            rows, h = con.execute(
                f"SELECT count(*), sum(hash({cols})::HUGEINT) FROM read_parquet('{d / f'{fname}.parquet'}')"
            ).fetchall()[0]
            out[f"features.{kind}.{d.name}"] = {"rows": rows, "hash": str(h)}
    return out


def raw_checksums(s: Settings) -> dict[str, str]:
    manifest = json.loads((s.paths.reports_dir / "raw_manifest.json").read_text())
    return {k: v["sha256"] for k, v in manifest["files"].items()}
