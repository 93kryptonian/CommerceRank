from __future__ import annotations

from commercerank.data import profile as P
from commercerank.data.convert import write_table, write_transactions
from commercerank.data.ingest import register_parquet_views


def test_transactions_partitioned_and_not_deduplicated(con, tmp_path):
    out = tmp_path / "transactions"
    write_transactions(con, out)
    parts = sorted(p.relative_to(out).parts[:2] for p in out.rglob("*.parquet"))
    assert ("year=2019", "month=12") in parts
    assert ("year=2020", "month=1") in parts

    write_table(con, "raw_customers", tmp_path / "c.parquet")
    write_table(con, "raw_articles", tmp_path / "a.parquet")
    register_parquet_views(con, out, tmp_path / "c.parquet", tmp_path / "a.parquet")
    # Duplicate purchase rows are legitimate and must survive conversion.
    assert con.execute("SELECT count(*) FROM transactions").fetchone()[0] == 4
    assert con.execute("SELECT count(*) FROM articles").fetchone()[0] == 2
    # Leading zeros survive the round trip.
    assert con.execute("SELECT count(*) FROM transactions WHERE article_id = '0108775015'").fetchone()[0] == 2


def test_profile_transactions(con):
    p = P.profile_transactions(con)
    assert p["row_count"] == 4
    assert p["n_customers"] == 3
    assert p["exact_duplicate_rows"] == 1
    assert p["min_date"] == "2019-12-30"
    assert p["nulls"]["customer_id"] == 0


def test_profile_customers_and_articles(con):
    c = P.profile_customers(con)
    assert c["row_count"] == 3 and c["duplicate_ids"] == 0
    assert c["nulls"]["age"] == 1
    a = P.profile_articles(con)
    assert a["row_count"] == 2 and a["bad_article_id_length"] == 0
    assert a["nulls"]["detail_desc"] == 1


def test_referential_integrity(con):
    r = P.referential_integrity(con)
    assert r["tx_unknown_customer"] == 1  # c3
    assert r["tx_unknown_article"] == 1  # 0999999999
    assert r["customers_without_tx"] == 1  # c4
    assert r["articles_without_tx"] == 0
