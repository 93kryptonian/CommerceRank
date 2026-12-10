from __future__ import annotations

import pytest

from commercerank.config import PreprocessingSettings
from commercerank.data.preprocess import detect_postal_placeholder, run_preprocessing, validate_outputs


def _outs(tmp_path):
    return {
        "customers": tmp_path / "customers.parquet",
        "articles": tmp_path / "articles.parquet",
        "transactions": tmp_path / "transactions",
        "interactions": tmp_path / "interactions",
    }


@pytest.fixture
def valid_con(con):
    """Fixture views with referentially valid transactions only."""
    con.execute(
        """CREATE VIEW transactions AS SELECT * FROM raw_transactions
           WHERE customer_id IN (SELECT customer_id FROM raw_customers)
             AND article_id IN (SELECT article_id FROM raw_articles)"""
    )
    con.execute("CREATE VIEW customers AS SELECT * FROM raw_customers")
    con.execute("CREATE VIEW articles AS SELECT * FROM raw_articles")
    return con


def test_full_pipeline_passes_contract(valid_con, tmp_path):
    summary = run_preprocessing(valid_con, _outs(tmp_path), PreprocessingSettings())
    assert all(validate_outputs(valid_con).values())
    assert summary["transactions"]["rows"] == 3
    # The two identical fixture rows collapse into one interaction with quantity 2.
    assert summary["interactions"] == {
        "rows": 2,
        "total_quantity": 3,
        "max_quantity": 2,
        "multi_unit_rows": 1,
        "rows_above_weight_cap": 0,
    }


def test_customer_cleaning(valid_con, tmp_path):
    run_preprocessing(valid_con, _outs(tmp_path), PreprocessingSettings())
    rows = {
        r[0]: r[1:]
        for r in valid_con.execute(
            """SELECT customer_id, customer_idx, fn_subscribed, is_active,
                      fashion_news_frequency, age_missing, age_bucket
               FROM clean_customers"""
        ).fetchall()
    }
    assert rows["c1"] == (0, True, True, "REGULARLY", False, "20s")
    assert rows["c2"] == (1, False, False, "NONE", True, "unknown")
    assert rows["c4"][-1] == "60s"


def test_article_cleaning_and_ids(valid_con, tmp_path):
    run_preprocessing(valid_con, _outs(tmp_path), PreprocessingSettings())
    rows = valid_con.execute("SELECT article_id, article_idx, detail_desc FROM clean_articles ORDER BY 2").fetchall()
    assert rows == [("0108775015", 0, "Jersey top, narrow straps."), ("0108775044", 1, "")]
    cols = {r[0] for r in valid_con.execute("DESCRIBE clean_transactions").fetchall()}
    assert "customer_id" not in cols and "article_id" not in cols  # raw IDs live only in the mapping tables


def test_unknown_references_break_contract(con, tmp_path):
    # Unfiltered fixture contains an unknown customer and article -> lossless checks must fail.
    for t in ("transactions", "customers", "articles"):
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM raw_{t}")
    run_preprocessing(con, _outs(tmp_path), PreprocessingSettings())
    checks = validate_outputs(con)
    assert checks["transactions_lossless"] is False
    assert checks["id_mapping_roundtrip"] is False


def test_postal_placeholder_detection(con):
    con.execute("CREATE TABLE customers AS SELECT * FROM raw_customers")
    assert detect_postal_placeholder(con, 0.01) is None  # all codes unique -> no placeholder
    con.execute("UPDATE customers SET postal_code = 'p1'")
    assert detect_postal_placeholder(con, 0.5) == "p1"
    assert detect_postal_placeholder(con, 1.0) is None


def test_processed_customers_carry_no_postal_code(valid_con, tmp_path):
    """P0-8 (schema 2): the unused postal code never reaches the processed layer; its placeholder is only counted."""
    import polars as pl

    from commercerank.data.preprocess import PROCESSED_SCHEMA_VERSION

    out = _outs(tmp_path)
    summary = run_preprocessing(valid_con, out, PreprocessingSettings())
    cols = pl.read_parquet(out["customers"]).columns
    assert not [c for c in cols if "postal" in c]
    assert summary["schema_version"] == PROCESSED_SCHEMA_VERSION == 2
    assert "postal_code_placeholder" in summary["customers"]
