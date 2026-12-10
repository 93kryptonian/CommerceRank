from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import duckdb
import pytest

from commercerank.features.customer import feature_columns as customer_columns
from commercerank.features.customer import load_feature_config
from commercerank.features.product import feature_columns as product_columns
from commercerank.ranking.dataset import (
    CAND_COLS,
    ID_COLS,
    LABEL_COLS,
    PAIR_COLS,
    AssembleConfig,
    assemble_fold,
    build_pair_features,
    feature_names,
)

CUTOFF = date(2020, 9, 8)
FOLD = SimpleNamespace(name="w01", cutoff=CUTOFF)
CFG = load_feature_config()

# article -> (product_code, type, dept, colour, group)
ARTICLES = {
    0: ("P1", 10, 1, 1, "Upper"),
    1: ("P1", 10, 1, 2, "Upper"),  # another colour of article 0
    2: ("P2", 11, 1, 1, "Lower"),
    3: ("P3", 12, 2, 3, "Upper"),
    4: ("P4", 10, 2, 1, "Upper"),
}
# (t_dat, customer, article, quantity, revenue)
HIST = [
    ("2020-09-01", 0, 0, 2, 0.04),  # age 7
    ("2020-06-01", 0, 0, 1, 0.02),  # age 99
    ("2020-08-15", 0, 2, 1, 0.03),  # age 24
    ("2020-09-05", 1, 1, 1, 0.02),  # age 3
    ("2020-09-02", 9, 3, 1, 0.05),  # another customer, gives article 3 a median price
]
FUTURE = [("2020-09-12", 0, 3, 50, 99.0), ("2020-09-10", 1, 0, 9, 9.0)]
CANDS = [(0, 0), (0, 1), (0, 3), (1, 0), (2, 3)]


def make_con(future: bool = False) -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute(
        "CREATE TABLE articles(article_idx INT, product_code VARCHAR, product_type_no INT, department_no INT, colour_group_code INT, product_group_name VARCHAR)"
    )
    c.executemany("INSERT INTO articles VALUES (?, ?, ?, ?, ?, ?)", [(a, *v) for a, v in ARTICLES.items()])
    rows = HIST + (FUTURE if future else [])
    c.execute(
        "CREATE TABLE hist_interactions(t_dat DATE, customer_idx INT, article_idx INT, quantity INT, revenue DOUBLE)"
    )
    c.executemany("INSERT INTO hist_interactions VALUES (?, ?, ?, ?, ?)", rows)
    c.execute("CREATE TABLE hist_transactions(t_dat DATE, customer_idx INT, article_idx INT, price DOUBLE)")
    for t, cu, a, q, rev in rows:
        c.executemany("INSERT INTO hist_transactions VALUES (?, ?, ?, ?)", [(t, cu, a, rev / q)] * q)
    c.execute("CREATE TABLE cand_pairs(customer_idx INT, article_idx INT)")
    c.executemany("INSERT INTO cand_pairs VALUES (?, ?)", CANDS)
    return c


def pairs(con) -> dict[tuple[int, int], dict]:
    build_pair_features(con, CUTOFF)
    cols = ["customer_idx", "article_idx", *PAIR_COLS]
    rows = con.execute("SELECT * FROM pair_feats").fetchall()
    return {(r[0], r[1]): dict(zip(cols, r, strict=True)) for r in rows}


def test_pair_features_hand_computed():
    f = pairs(make_con())
    a = f[(0, 0)]  # customer 0 bought article 0 on two days (3 items); capped total of customer 0 = 4 items
    assert (a["n_prev_days_article"], a["prev_qty_article"], a["days_since_last_article"]) == (2, 3, 7)
    assert (a["n_prev_days_product"], a["days_since_last_product"]) == (2, 7)
    assert a["cust_share_type"] == pytest.approx(0.75) and a["cust_share_dept"] == pytest.approx(1.0)
    assert a["cust_share_colour"] == pytest.approx(1.0) and a["cust_share_group"] == pytest.approx(0.75)
    assert a["cust_share_type_84d"] == pytest.approx(2 / 3)  # last 84 days: 2 items of type 10 out of 3
    assert a["price_vs_cust_avg"] == pytest.approx(0.02 / (0.09 / 4), rel=1e-4)

    v = f[(0, 1)]  # another colour of a product the customer already bought
    assert (v["n_prev_days_article"], v["prev_qty_article"], v["days_since_last_article"]) == (0, 0, None)
    assert (v["n_prev_days_product"], v["days_since_last_product"]) == (2, 7)
    assert v["cust_share_type"] == pytest.approx(0.75) and v["cust_share_colour"] == pytest.approx(0.0)

    n = f[(0, 3)]  # nothing in common with the customer's history except the product group
    assert (n["n_prev_days_product"], n["days_since_last_product"]) == (0, None)
    assert n["cust_share_type"] == 0 and n["cust_share_dept"] == 0 and n["cust_share_group"] == pytest.approx(0.75)
    assert n["cust_share_type_84d"] == pytest.approx(0.0)

    other = f[(1, 0)]  # customer 1 bought article 1, a variant of article 0
    assert other["n_prev_days_article"] == 0 and (other["n_prev_days_product"], other["days_since_last_product"]) == (
        1,
        3,
    )
    assert other["cust_share_type"] == pytest.approx(1.0) and other["cust_share_colour"] == pytest.approx(0.0)

    cold = f[(2, 3)]  # customer without history
    assert cold["n_prev_days_article"] == 0 and cold["cust_share_type"] is None and cold["price_vs_cust_avg"] is None


def test_pair_features_ignore_rows_after_the_cutoff():
    assert pairs(make_con(future=False)) == pairs(make_con(future=True))


# --------------------------------------------------------------------------- full assembly
def write_inputs(tmp_path):
    con = make_con()
    fdir = tmp_path
    (fdir / "candidates" / "w01").mkdir(parents=True)
    (fdir / "customer_features" / "w01").mkdir(parents=True)
    (fdir / "product_features" / "w01").mkdir(parents=True)
    cand_values = ", ".join(
        f"({cu}, {a}, {i + 1}, 0.5, 1, 1, 1, 1.0, NULL, NULL, NULL, NULL, NULL, NULL, 0.25)"
        for i, (cu, a) in enumerate(CANDS)
    )
    con.execute(
        f"""COPY (SELECT * FROM (VALUES {cand_values}) t(customer_idx, article_idx, final_rank, rrf_score, src_mask, n_sources,
                 rep_rank, rep_score, als_rank, als_score, content_rank, content_score, pop_rank, pop_score, als_affinity))
            TO '{fdir / "candidates/w01/candidates.parquet"}' (FORMAT parquet)"""
    )
    ccols = ", ".join(f"1.5 AS {c}" for c in customer_columns(CFG.customer) if c not in ("customer_idx", "asof_date"))
    con.execute(
        f"COPY (SELECT c AS customer_idx, DATE '2020-09-08' AS asof_date, {ccols} FROM range(0, 2) t(c)) TO '{fdir / 'customer_features/w01/customer_features.parquet'}' (FORMAT parquet)"
    )
    pcols = ", ".join(f"2.5 AS {c}" for c in product_columns(CFG.product) if c not in ("article_idx", "asof_date"))
    con.execute(
        f"COPY (SELECT a AS article_idx, DATE '2020-09-08' AS asof_date, {pcols} FROM range(0, 5) t(a)) TO '{fdir / 'product_features/w01/product_features.parquet'}' (FORMAT parquet)"
    )
    con.execute("CREATE TABLE fold_labels(customer_idx INT, article_idx INT, quantity INT)")
    con.executemany("INSERT INTO fold_labels VALUES (?, ?, ?)", [(0, 0, 2), (2, 3, 1)])
    con.execute(
        "CREATE TABLE customers(customer_idx INT, age SMALLINT, age_missing BOOLEAN, club_member_status VARCHAR, "
        "fashion_news_frequency VARCHAR, fn_subscribed BOOLEAN, is_active BOOLEAN)"
    )
    con.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (0, 30, False, "ACTIVE", "NONE", True, True),
            (1, None, True, "LEFT CLUB", "Regularly".upper(), False, False),
            (2, 50, False, "UNKNOWN", "UNKNOWN", False, False),
        ],
    )
    return con


def read(con, path):
    return con.execute(f"SELECT * FROM read_parquet('{path}')").fetchall(), [
        d[0] for d in con.execute(f"SELECT * FROM read_parquet('{path}') LIMIT 0").description
    ]


def test_assembled_columns_labels_and_static_encoding(tmp_path):
    con = write_inputs(tmp_path)
    out = tmp_path / "ranking.parquet"
    stats = assemble_fold(con, FOLD, tmp_path, out, AssembleConfig(), CFG)
    rows, cols = read(con, out)
    assert cols == [*ID_COLS, *feature_names(CFG), *LABEL_COLS]
    assert stats["rows"] == 5 and stats["positives"] == 2
    by = {(r[0], r[1]): dict(zip(cols, r, strict=True)) for r in rows}
    assert (
        by[(0, 0)]["label"] == 1
        and by[(0, 0)]["label_qty"] == 2
        and by[(2, 3)]["label"] == 1
        and by[(0, 1)]["label"] == 0
    )
    assert (
        by[(0, 0)]["c_n_items"] == 1.5 and by[(0, 0)]["p_n_sales_total"] == 2.5
    )  # prefixed customer / product features joined
    assert by[(2, 3)]["c_n_items"] is None  # no customer features for a cold-start customer
    assert (by[(0, 0)]["s_club"], by[(1, 0)]["s_club"], by[(0, 0)]["s_news"], by[(1, 0)]["s_news"]) == (0, 2, 0, 1)
    assert by[(1, 0)]["s_age"] is None and by[(1, 0)]["s_age_missing"] == 1
    assert by[(0, 0)]["als_affinity"] == pytest.approx(0.25) and by[(0, 0)]["n_prev_days_article"] == 2
    assert [r[0] for r in rows] == sorted(r[0] for r in rows)  # ordered by customer


def test_negative_sampling_keeps_positives_and_is_deterministic(tmp_path):
    con = write_inputs(tmp_path)
    only_pos = tmp_path / "pos.parquet"
    stats = assemble_fold(con, FOLD, tmp_path, only_pos, AssembleConfig(negative_pct=0), CFG)
    assert stats["rows"] == 2 and stats["positives"] == 2
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    cfg = AssembleConfig(customer_pct=60, negative_pct=50, seed=3)
    assemble_fold(con, FOLD, tmp_path, a, cfg, CFG)
    assemble_fold(con, FOLD, tmp_path, b, cfg, CFG)
    assert read(con, a)[0] == read(con, b)[0]
    assert assemble_fold(con, FOLD, tmp_path, tmp_path / "c.parquet", AssembleConfig(customer_pct=0), CFG)["rows"] == 0


def test_feature_names_have_no_duplicates_and_static_group_can_be_dropped():
    names = feature_names(CFG)
    assert len(names) == len(set(names))
    assert all(n.startswith(("c_", "p_", "s_")) or n in CAND_COLS or n in PAIR_COLS for n in names)
    assert set(feature_names(CFG)) - set(feature_names(CFG, include_static=False)) == {
        n for n in names if n.startswith("s_")
    }
    assert not (
        {"customer_idx", "article_idx", "label", "label_qty"} & set(names)
    )  # nothing that identifies or leaks the label
