from __future__ import annotations

import duckdb
import pytest

from commercerank.data.ingest import register_raw_views
from commercerank.data.schemas import RAW_SCHEMAS


@pytest.mark.parametrize("table", ["transactions", "customers", "articles"])
def test_raw_view_schema_matches_contract(con, table):
    cols = con.execute(f"DESCRIBE raw_{table}").fetchall()
    actual = {name: dtype for name, dtype, *_ in cols}
    assert list(actual) == list(RAW_SCHEMAS[table])
    for col, expected in RAW_SCHEMAS[table].items():
        assert actual[col] == expected, col


def test_article_id_preserves_leading_zeros(con):
    ids = {r[0] for r in con.execute("SELECT article_id FROM raw_articles").fetchall()}
    assert ids == {"0108775015", "0108775044"}
    tx_ids = {r[0] for r in con.execute("SELECT article_id FROM raw_transactions").fetchall()}
    assert "0108775015" in tx_ids


def test_dates_parsed_as_date(con):
    lo, hi = con.execute("SELECT min(t_dat)::VARCHAR, max(t_dat)::VARCHAR FROM raw_transactions").fetchone()
    assert (lo, hi) == ("2019-12-30", "2020-01-15")


def test_quoted_commas_in_description(con):
    desc = con.execute("SELECT detail_desc FROM raw_articles WHERE article_id = '0108775015'").fetchone()[0]
    assert desc == "Jersey top, narrow straps."


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        register_raw_views(duckdb.connect(), {"transactions": tmp_path / "nope.csv"})


def test_bad_header_type_fails_strictly(tmp_path):
    p = tmp_path / "transactions_train.csv"
    p.write_text("t_dat,customer_id,article_id,price,sales_channel_id\nnot-a-date,c1,1,0.1,2\n")
    c = duckdb.connect()
    register_raw_views(c, {"transactions": p})
    with pytest.raises(duckdb.Error):
        c.execute("SELECT * FROM raw_transactions").fetchall()
