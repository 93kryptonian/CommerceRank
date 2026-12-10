from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from commercerank.serving.identity import SCHEME_HMAC, IdentityKey

# Synthetic identifiers and a test-only secret.
IDENT = IdentityKey("integration-test-secret-" + "0" * 32)
CUST_A = "a" * 64
COLS = [
    "relevance_rank",
    "article_idx",
    "relevance_score",
    "propensity",
    "unit_margin",
    "promotion_flag",
    "inventory_status",
    "product_code_idx",
    "product_type_no",
]
POOL_A = [
    (1, 9.0, 0.100, 0.010, False, "in_stock", 1, 1),
    (2, 8.0, 0.090, 0.030, False, "in_stock", 1, 1),
    (3, 7.0, 0.080, 0.020, True, "in_stock", 2, 1),
    (4, 6.0, 0.070, 0.050, False, "out_of_stock", 3, 2),
    (5, 5.0, 0.060, 0.040, False, "low_stock", 4, 2),
]


def write_store(directory: Path, pool_rows=None, products=None, meta=None, drop_pool_cols=()) -> Path:
    """Write a minimal valid store; arguments override parts of it so tests can break exactly one thing."""
    rows = (
        pool_rows
        if pool_rows is not None
        else [(IDENT.store_key(CUST_A), rank, *r) for rank, r in enumerate(POOL_A, 1)]
    )
    pool = pl.DataFrame(rows, schema=["customer_key", *COLS], orient="row")
    pool.drop(list(drop_pool_cols)).write_parquet(directory / "pool.parquet")
    prod = products if products is not None else [
        {"article_idx": i, "article_id": f"{i:010d}", "prod_name": f"Item {i}", "product_type_name": "T", "product_group_name": "G", "department_name": "D", "colour_group_name": "Black",
         "list_price": 0.03, "unit_margin": 0.02, "estimated_margin_rate": 0.5, "promotion_flag": False, "inventory_status": "in_stock", "business_priority": 2}
        for i in range(1, 7)
    ]  # fmt: skip
    pl.DataFrame(prod).write_parquet(directory / "products.parquet")
    pl.DataFrame(
        {"rank": [1], "article_id": [f"{6:010d}"], "name": ["Item 6"], "product_type": ["T"], "colour": ["Black"]}
    ).write_parquet(directory / "fallback.parquet")
    (directory / "meta.json").write_text(
        json.dumps(
            meta
            if meta is not None
            else {
                "model_version": "t",
                "snapshot": "s",
                "reference_margin": 0.02,
                "key_scheme": SCHEME_HMAC,
                "key_id": IDENT.key_id,
            }
        )
    )
    return directory


@pytest.fixture
def make_store(tmp_path):
    def _make(**kwargs) -> Path:
        d = tmp_path / f"store{len(list(tmp_path.iterdir()))}"
        d.mkdir()
        return write_store(d, **kwargs)

    return _make
