from __future__ import annotations

import math
from datetime import date

import duckdb
import pytest

from commercerank.features.customer import (
    build_customer_features,
    feature_columns,
    load_feature_config,
    validate_customer_features,
)

CUTOFF = date(2020, 9, 8)
CFG = load_feature_config().customer

# (t_dat, customer, article, quantity, revenue, qty_channel_2)
ROWS = [
    ("2020-09-08", 0, 0, 2, 0.04, 2),  # age 0
    ("2020-09-01", 0, 1, 1, 0.03, 0),  # age 7
    ("2020-06-01", 0, 0, 1, 0.02, 1),  # age 99
    ("2020-08-01", 1, 3, 12, 0.24, 0),  # age 38, quantity above the cap of 10
    ("2020-08-20", 3, 1, 1, 0.06, 0),  # age 19 (makes article 1's median price 0.045)
]
FUTURE = [
    ("2020-09-10", 0, 2, 5, 0.50, 5),  # after the cutoff: must never influence any feature
    ("2020-09-12", 2, 0, 1, 0.02, 1),  # customer with no history at all
    ("2020-09-15", 1, 1, 9, 9.00, 0),
]
# article -> (index group, product group, product type)
ARTICLES = {
    0: ("Ladieswear", "Garment Upper body", 1),
    1: ("Ladieswear", "Garment Lower body", 2),
    2: ("Divided", "Accessories", 4),
    3: ("Menswear", "Swimwear", 3),
}


def make_con(include_future: bool = True) -> duckdb.DuckDBPyConnection:
    rows = ROWS + (FUTURE if include_future else [])
    c = duckdb.connect()
    c.execute(
        "CREATE TABLE interactions(t_dat DATE, customer_idx INT, article_idx INT, quantity INT, "
        "revenue DOUBLE, qty_channel_2 INT)"
    )
    c.executemany("INSERT INTO interactions VALUES (?, ?, ?, ?, ?, ?)", rows)
    c.execute(
        "CREATE TABLE transactions(t_dat DATE, customer_idx INT, article_idx INT, price DOUBLE, sales_channel_id INT)"
    )
    for t, cu, a, q, rev, _ in rows:  # one transaction row per item
        c.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, 2)", [(t, cu, a, rev / q)] * q)
    c.execute(
        "CREATE TABLE articles(article_idx INT, index_group_name VARCHAR, product_group_name VARCHAR, "
        "product_type_no INT)"
    )
    c.executemany("INSERT INTO articles VALUES (?, ?, ?, ?)", [(a, *v) for a, v in ARTICLES.items()])
    return c


def build(con, tmp_path, cutoff=CUTOFF):
    path = tmp_path / "cf.parquet"
    build_customer_features(con, cutoff, CFG, path)
    return path


def table(con, path):
    return {
        r[0]: dict(zip(feature_columns(CFG), r, strict=True))
        for r in con.execute(f"SELECT * FROM read_parquet('{path}')").fetchall()
    }


def test_columns_match_catalogue_and_cold_start_has_no_row(tmp_path):
    con = make_con()
    path = build(con, tmp_path)
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()]
    assert cols == feature_columns(CFG)
    assert sorted(table(con, path)) == [0, 1, 3]  # customer 2 only buys after the cutoff -> no row


def test_hand_computed_values_customer_0(tmp_path):
    con = make_con()
    f = table(con, build(con, tmp_path))[0]
    approx = pytest.approx
    assert (f["n_items"], f["n_items_capped"], f["n_baskets"], f["n_articles"]) == (4, 4, 3, 2)
    assert (f["days_since_last"], f["tenure_days"]) == (0, 99)
    assert f["baskets_per_30d"] == approx(3 * 30 / 100, rel=1e-5)
    assert f["avg_gap_days"] == approx(99 / 2, rel=1e-5)
    assert f["avg_basket_size"] == approx(4 / 3, rel=1e-5) and f["avg_basket_value"] == approx(0.09 / 3, rel=1e-5)
    assert (f["items_7d"], f["items_28d"], f["items_84d"]) == (2, 3, 3)  # age 99 falls outside every window
    assert (f["baskets_7d"], f["baskets_28d"], f["baskets_84d"]) == (1, 2, 2)
    assert f["spend_7d"] == approx(0.04, rel=1e-5) and f["spend_84d"] == approx(0.07, rel=1e-5)
    assert f["total_spend"] == approx(0.09, rel=1e-5) and f["avg_price"] == approx(0.09 / 4, rel=1e-5)
    # (0.04/0.02 + 0.03/0.045 + 0.02/0.02) / 4 items; article 1's median is 0.045 because customer 3 paid 0.06
    assert f["price_rel_article"] == approx((2 + 0.03 / 0.045 + 1) / 4, rel=1e-5)
    assert f["share_channel2"] == approx(3 / 4)
    assert f["share_ig_ladieswear"] == approx(1.0) and f["share_ig_menswear"] == approx(0.0)
    assert f["share_pg_upper_body"] == approx(0.75) and f["share_pg_lower_body"] == approx(0.25)
    assert f["r84_share_pg_upper_body"] == approx(2 / 3) and f["r84_share_pg_lower_body"] == approx(1 / 3)
    assert (f["n_product_types"], f["top_product_type_no"]) == (2, 1)
    assert f["top_product_type_share"] == approx(0.75)
    assert f["pg_entropy"] == approx(-(0.75 * math.log(0.75) + 0.25 * math.log(0.25)), rel=1e-5)


def test_quantity_cap_single_basket_and_null_gap(tmp_path):
    con = make_con()
    f = table(con, build(con, tmp_path))[1]
    assert (f["n_items"], f["n_items_capped"], f["n_baskets"]) == (12, 10, 1)
    assert f["avg_gap_days"] is None  # one basket -> no gap
    assert f["baskets_per_30d"] == pytest.approx(30 / 39, rel=1e-5)
    assert f["share_pg_swimwear"] == pytest.approx(1.0) and f["pg_entropy"] == pytest.approx(0.0, abs=1e-6)


def test_recent_shares_are_null_without_recent_purchases(tmp_path):
    con = make_con()
    # customer 1's only purchase is 38 days old: inside 84d -> not null; shrink the window by moving the cutoff
    path = build(con, tmp_path, date(2020, 12, 31))  # customer 1's purchase is now 152 days old
    f = table(con, path)[1]
    assert f["items_84d"] == 0 and f["r84_share_ig_menswear"] is None and f["r84_share_pg_swimwear"] is None


def test_future_rows_never_change_features(tmp_path):
    """Point-in-time property: the table at cutoff C is identical with or without any data after C."""
    with_future, without = make_con(True), make_con(False)
    a = table(with_future, build(with_future, tmp_path / "a"))
    b = table(without, build(without, tmp_path / "b"))
    assert a == b
    # and an extreme future purchase for an existing customer changes nothing either
    with_future.execute("INSERT INTO interactions VALUES (DATE '2020-09-09', 0, 3, 500, 999.0, 500)")
    c = table(with_future, build(with_future, tmp_path / "c"))
    assert a == c


def test_contract_passes_on_valid_table_and_detects_corruption(tmp_path):
    con = make_con()
    path = build(con, tmp_path)
    assert all(validate_customer_features(con, CFG, path, CUTOFF).values())

    bad = tmp_path / "bad.parquet"
    con.execute(
        "COPY (SELECT * REPLACE (share_ig_ladieswear + 0.5 AS share_ig_ladieswear) "
        f"FROM read_parquet('{path}')) TO '{bad}'"
    )
    assert validate_customer_features(con, CFG, bad, CUTOFF)["index_group_shares_sum_to_one"] is False

    bad2 = tmp_path / "bad2.parquet"
    con.execute(f"COPY (SELECT * REPLACE (items_7d + 100 AS items_7d) FROM read_parquet('{path}')) TO '{bad2}'")
    assert validate_customer_features(con, CFG, bad2, CUTOFF)["window_counts_monotone"] is False

    bad3 = tmp_path / "bad3.parquet"
    con.execute(f"COPY (SELECT * FROM read_parquet('{path}') WHERE customer_idx <> 3) TO '{bad3}'")
    assert validate_customer_features(con, CFG, bad3, CUTOFF)["covers_exactly_customers_with_history"] is False


def test_item_conservation_detects_dropped_history(tmp_path):
    con = make_con()
    path = build(con, tmp_path)
    con.execute(
        "INSERT INTO interactions VALUES (DATE '2020-09-02', 3, 0, 4, 0.08, 0)"
    )  # history grows after the build
    assert validate_customer_features(con, CFG, path, CUTOFF)["item_conservation"] is False
