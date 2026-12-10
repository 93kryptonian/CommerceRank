from __future__ import annotations

from datetime import date

import duckdb
import pytest

from commercerank.features.customer import load_feature_config
from commercerank.features.product import (
    build_product_features,
    feature_columns,
    validate_product_features,
)

CUTOFF = date(2020, 9, 8)
CFG = load_feature_config().product

# (t_dat, customer, article, quantity, revenue, qty_channel_2)
ROWS = [
    ("2020-09-08", 0, 0, 2, 0.04, 2),  # age 0
    ("2020-09-05", 1, 0, 1, 0.02, 0),  # age 3
    ("2020-09-01", 0, 0, 1, 0.03, 1),  # age 7
    ("2020-06-01", 0, 0, 12, 0.24, 0),  # age 99; quantity above the cap of 10
    ("2020-09-07", 2, 1, 3, 0.09, 0),  # age 1, colour variant of article 0 (same product_code)
    ("2020-08-20", 1, 2, 1, 0.10, 1),  # age 19
]
FUTURE = [
    ("2020-09-10", 0, 3, 5, 0.25, 0),  # article 3 launches after the cutoff -> no row
    ("2020-09-12", 3, 0, 100, 99.0, 100),  # huge future sale of a known article
]
# article -> (type, dept, index group, section, garment group, colour, colour master, appearance, product_code, unknown)
ARTICLES = {
    0: (1, 10, 1, 1, 1, 1, 1, 1, "P1", False),
    1: (1, 10, 1, 1, 1, 2, 1, 1, "P1", False),
    2: (2, 20, 1, 1, 1, 1, 1, 1, "P2", False),
    3: (2, 20, 1, 1, 1, 1, 1, 1, "P3", False),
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
    for t, cu, a, q, rev, _ in rows:
        c.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, 2)", [(t, cu, a, rev / q)] * q)
    c.execute(
        "CREATE TABLE articles(article_idx INT, product_type_no INT, department_no INT, index_group_no INT, "
        "section_no INT, garment_group_no INT, colour_group_code INT, perceived_colour_master_id INT, "
        "graphical_appearance_no INT, product_code VARCHAR, is_unknown_category BOOLEAN)"
    )
    c.executemany(
        "INSERT INTO articles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [(a, *v) for a, v in ARTICLES.items()]
    )
    return c


def build(con, tmp_path, cutoff=CUTOFF):
    path = tmp_path / "pf.parquet"
    build_product_features(con, cutoff, CFG, path)
    return path


def table(con, path):
    rows = con.execute(f"SELECT * FROM read_parquet('{path}')").fetchall()
    return {r[0]: dict(zip(feature_columns(CFG), r, strict=True)) for r in rows}


def test_columns_and_point_in_time_catalogue(tmp_path):
    con = make_con()
    path = build(con, tmp_path)
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()]
    assert cols == feature_columns(CFG)
    assert sorted(table(con, path)) == [0, 1, 2]  # article 3 only sells after the cutoff


def test_hand_computed_values_article_0(tmp_path):
    con = make_con()
    f = table(con, build(con, tmp_path))[0]
    approx = pytest.approx
    assert (f["n_sales_total"], f["n_buyers_total"]) == (14, 2)  # 2 + 1 + 1 + 10 (capped)
    assert (f["sales_7d"], f["sales_28d"], f["sales_84d"]) == (3, 4, 4)  # age 99 is outside every window
    assert (f["buyers_7d"], f["buyers_28d"], f["buyers_84d"]) == (2, 2, 2)
    expected_decay = 2 + 1 * 2 ** (-3 / 7) + 1 * 2 ** (-7 / 7)  # window 90 days excludes the age-99 row
    assert f["pop_decay_hl7"] == approx(expected_decay, rel=1e-5)
    assert (f["n_sale_days"], f["days_since_last_sale"], f["days_since_first_sale"]) == (4, 0, 99)
    assert f["sales_per_sale_day"] == approx(14 / 4)
    assert f["repeat_buyer_share"] == approx(0.5)  # customer 0 bought on 3 days, customer 1 on one
    assert f["share_channel2"] == approx(3 / 16)  # raw quantities: (2 + 0 + 1 + 0) / (2 + 1 + 1 + 12)
    assert f["median_price"] == approx(0.02) and f["avg_price"] == approx(0.33 / 16, rel=1e-5)
    assert f["avg_price_28d"] == approx(0.09 / 4, rel=1e-5)
    assert f["price_ratio_28d_vs_median"] == approx(0.0225 / 0.02, rel=1e-5)
    assert f["momentum_7d_vs_28d"] == approx((3 / 7) / (4 / 28), rel=1e-5)
    assert f["first_sale_near_data_start"] is True  # first sale is the first day of data: launch date unknown


def test_ranks_ties_and_category_popularity(tmp_path):
    con = make_con()
    t = table(con, build(con, tmp_path))
    assert (t[0]["pop_rank_7d"], t[1]["pop_rank_7d"], t[2]["pop_rank_7d"]) == (
        1,
        1,
        3,
    )  # articles 0 and 1 tie at 3 sales
    assert (t[0]["pop_rank_28d"], t[1]["pop_rank_28d"], t[2]["pop_rank_28d"]) == (1, 2, 3)
    assert (t[0]["pop_rank_in_type_28d"], t[1]["pop_rank_in_type_28d"], t[2]["pop_rank_in_type_28d"]) == (1, 2, 1)
    assert t[0]["pop_share_7d"] == pytest.approx(3 / 6) and t[2]["pop_share_28d"] == pytest.approx(1 / 8)
    assert t[0]["type_share_28d"] == pytest.approx(7 / 8) and t[2]["type_share_28d"] == pytest.approx(1 / 8)
    assert t[0]["dept_share_28d"] == pytest.approx(7 / 8)
    assert t[0]["article_share_in_type_28d"] == pytest.approx(4 / 7)
    assert (t[0]["product_sales_28d"], t[0]["product_n_variants"]) == (7, 2)  # colour variants share a product_code
    assert (t[0]["price_pctile_in_type"], t[1]["price_pctile_in_type"], t[2]["price_pctile_in_type"]) == (0.0, 1.0, 0.0)
    assert t[1]["first_sale_near_data_start"] is False and t[2]["first_sale_near_data_start"] is False


def test_null_semantics_without_recent_sales(tmp_path):
    con = make_con()
    path = build(con, tmp_path, date(2020, 12, 31))  # nothing sold in the last 84 days
    t = table(con, path)
    assert all(f["sales_28d"] == 0 for f in t.values())
    assert all(f["avg_price_28d"] is None and f["price_ratio_28d_vs_median"] is None for f in t.values())
    assert all(f["momentum_7d_vs_28d"] is None and f["pop_share_28d"] is None for f in t.values())
    assert all(validate_product_features(con, CFG, path, date(2020, 12, 31)).values())


def test_future_rows_never_change_features(tmp_path):
    with_future, without = make_con(True), make_con(False)
    a = table(with_future, build(with_future, tmp_path / "a"))
    b = table(without, build(without, tmp_path / "b"))
    assert a == b
    with_future.execute("INSERT INTO interactions VALUES (DATE '2020-09-09', 5, 1, 900, 999.0, 900)")
    assert a == table(with_future, build(with_future, tmp_path / "c"))


def test_contract_passes_and_detects_corruption(tmp_path):
    con = make_con()
    path = build(con, tmp_path)
    assert all(validate_product_features(con, CFG, path, CUTOFF).values())

    def corrupt(name: str, replace: str) -> dict[str, bool]:
        bad = tmp_path / f"{name}.parquet"
        con.execute(f"COPY (SELECT * REPLACE ({replace}) FROM read_parquet('{path}')) TO '{bad}'")
        return validate_product_features(con, CFG, bad, CUTOFF)

    assert corrupt("w", "sales_7d + 100 AS sales_7d")["window_counts_monotone"] is False
    assert corrupt("r", "pop_rank_28d + 5 AS pop_rank_28d")["rank_28d_consistent_with_sales"] is False
    assert corrupt("s", "n_sales_total + 1 AS n_sales_total")["sales_conservation"] is False
    assert corrupt("p", "-median_price AS median_price")["positive_prices"] is False
    bad = tmp_path / "missing.parquet"
    con.execute(f"COPY (SELECT * FROM read_parquet('{path}') WHERE article_idx <> 2) TO '{bad}'")
    assert validate_product_features(con, CFG, bad, CUTOFF)["covers_exactly_articles_with_history"] is False
