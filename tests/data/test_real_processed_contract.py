"""Processed-data contract on the real dataset (skipped when data is absent, e.g. in CI)."""

from __future__ import annotations

import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_interim_views
from commercerank.data.preprocess import register_clean_views, validate_outputs

s = get_settings()
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not s.processed_articles.exists(), reason="processed dataset not available"),
]


def test_processed_contract_holds():
    con = connect()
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
    failed = [k for k, ok in validate_outputs(con).items() if not ok]
    assert failed == []


def test_processed_customers_have_no_postal_columns():
    """P0-8: no unused personal attribute in processed (the postal code lives only in git-ignored raw and interim)."""
    import polars as pl

    assert not [c for c in pl.read_parquet_schema(s.processed_customers) if "postal" in c]
