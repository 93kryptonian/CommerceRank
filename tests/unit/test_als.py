from __future__ import annotations

import math
from datetime import date

import duckdb
import numpy as np
import pytest
import scipy.sparse as sp

from commercerank.retrieval.als import (
    ALSConfig,
    RecVariant,
    active_articles,
    build_liked,
    build_matrix,
    fit_als,
    recommend,
    recs_table,
)

CUTOFF = date(2020, 9, 8)
SHAPE = (6, 5)
# (t_dat, customer, article, quantity)
ROWS = [
    ("2020-09-08", 0, 0, 2),  # age 0
    ("2020-09-01", 0, 0, 1),  # age 7
    ("2020-06-01", 0, 0, 12),  # age 99, quantity above the cap of 10
    ("2020-09-05", 1, 3, 1),  # age 3
    ("2020-03-01", 2, 4, 1),  # age 191
]
FUTURE = [("2020-09-10", 0, 4, 50), ("2020-09-12", 3, 1, 5)]


def make_con(future: bool = True) -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute("CREATE TABLE hist_interactions(t_dat DATE, customer_idx INT, article_idx INT, quantity INT)")
    c.executemany("INSERT INTO hist_interactions VALUES (?, ?, ?, ?)", ROWS + (FUTURE if future else []))
    # emulate the cutoff filter that register_history_views applies
    c.execute(f"DELETE FROM hist_interactions WHERE t_dat > DATE '{CUTOFF}'")
    return c


def w(con, cfg, u=0, a=0) -> float:
    return float(build_matrix(con, CUTOFF, cfg, SHAPE)[u, a])


# --------------------------------------------------------------------------- weighting
def test_weightings_hand_computed():
    con = make_con()
    assert w(con, ALSConfig(weighting="capped")) == pytest.approx(2 + 1 + 10)  # 12 items capped at 10
    assert w(con, ALSConfig(weighting="log")) == pytest.approx(math.log(1 + 13), rel=1e-5)
    assert w(con, ALSConfig(weighting="binary")) == pytest.approx(1.0)
    assert w(con, ALSConfig(weighting="capped"), u=1, a=3) == pytest.approx(1.0)


def test_decay_and_history_window():
    con = make_con()
    hl = 7.0
    expected = 2 * 1 + 1 * 2 ** (-7 / hl) + 10 * 2 ** (-99 / hl)
    assert w(con, ALSConfig(weighting="capped", half_life_days=hl)) == pytest.approx(expected, rel=1e-5)
    assert w(con, ALSConfig(weighting="capped", history_days=30)) == pytest.approx(3.0)  # age-99 row excluded
    assert w(con, ALSConfig(weighting="binary", half_life_days=hl)) == pytest.approx(1.0)  # max decay = age 0
    assert w(con, ALSConfig(weighting="capped", history_days=30), u=2, a=4) == 0.0  # outside the window


def test_bm25_keeps_sparsity_pattern_and_positive_weights():
    con = make_con()
    plain = build_matrix(con, CUTOFF, ALSConfig(weighting="capped"), SHAPE)
    bm25 = build_matrix(con, CUTOFF, ALSConfig(weighting="bm25"), SHAPE)
    assert bm25.nnz == plain.nnz and (bm25.data > 0).all()
    assert (bm25.indices == plain.indices).all()


def test_matrix_is_point_in_time():
    with_future, without = make_con(True), make_con(False)
    for weighting in ("binary", "capped", "log", "bm25"):
        cfg = ALSConfig(weighting=weighting, half_life_days=30)
        a, b = build_matrix(with_future, CUTOFF, cfg, SHAPE), build_matrix(without, CUTOFF, cfg, SHAPE)
        assert (a != b).nnz == 0


def test_liked_matrix_uses_full_history_and_active_articles_window():
    con = make_con()
    liked = build_liked(con, SHAPE)
    assert liked[2, 4] == 1 and liked.nnz == 3  # the old purchase counts as liked
    assert list(active_articles(con, CUTOFF, 30)) == [0, 3]  # article 4 last sold 191 days ago
    assert list(active_articles(con, CUTOFF, 365)) == [0, 3, 4]


def test_config_validation_and_names():
    with pytest.raises(ValueError):
        ALSConfig(weighting="tfidf")
    assert ALSConfig(history_days=90, half_life_days=30).name.endswith("h90-hl30")
    assert RecVariant(n=100, active_days=None, filter_liked=False).name == "n100_actNone_any"


# --------------------------------------------------------------------------- the model
def two_cluster_matrix(seed: int = 0) -> sp.csr_matrix:
    """Users 0-19 only buy items 0-9, users 20-39 only items 10-19 (5 random items each)."""
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for u in range(40):
        pool = np.arange(0, 10) if u < 20 else np.arange(10, 20)
        for i in rng.choice(pool, 5, replace=False):
            rows.append(u)
            cols.append(i)
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(41, 20))  # user 40: no history


CFG = ALSConfig(factors=4, regularization=0.1, iterations=10, alpha=10.0, weighting="binary")


def test_als_recovers_the_cluster_structure_and_never_returns_liked_items():
    mat = two_cluster_matrix()
    model = fit_als(mat, CFG)
    users, ids, scores = recommend(model, mat, np.arange(41), n=3, filter_liked=True)
    assert 40 not in users and len(users) == 40  # cold-start user skipped
    in_cluster = []
    for u, row in zip(users, ids, strict=True):
        assert not (set(row) & set(mat[u].indices)), "an already-bought item was recommended"
        own = range(0, 10) if u < 20 else range(10, 20)
        in_cluster += [a in own for a in row]
    # chance is 50%; a 4-factor model on 40 customers recovers 99% (one imperfect list is expected on so little data)
    assert np.mean(in_cluster) >= 0.95
    assert (scores[:, :-1] >= scores[:, 1:]).all()  # sorted by score


def test_recommend_restricted_items_returns_real_article_ids():
    mat = two_cluster_matrix()
    model = fit_als(mat, CFG)
    allowed = np.array([2, 5, 12, 15], dtype=np.int32)
    users, ids, _ = recommend(model, mat, np.array([0, 25]), n=2, items=allowed, filter_liked=False)
    assert set(ids.ravel()) <= set(allowed)
    assert set(ids[0]) <= {2, 5} and set(ids[1]) <= {12, 15}  # each user's own cluster within the allowed set


def test_fit_is_deterministic_for_a_seed():
    mat = two_cluster_matrix()
    a, b = fit_als(mat, CFG), fit_als(mat, CFG)
    assert np.array_equal(a.user_factors, b.user_factors) and np.array_equal(a.item_factors, b.item_factors)
    c = fit_als(mat, ALSConfig(**{**CFG.to_dict(), "seed": 1}))
    assert not np.array_equal(a.item_factors, c.item_factors)


def test_recs_table_drops_unfilled_slots():
    con = duckdb.connect()
    users = np.array([7, 9], dtype=np.int32)
    ids = np.array([[3, 4, -1], [5, 6, 8]], dtype=np.int32)
    scores = np.array([[0.9, 0.8, -np.inf], [0.5, 0.4, 0.3]], dtype=np.float32)
    recs_table(con, "r", users, ids, scores)
    rows = con.execute("SELECT customer_idx, article_idx, rank FROM r ORDER BY 1, 3").fetchall()
    assert rows == [(7, 3, 1), (7, 4, 2), (9, 5, 1), (9, 6, 2), (9, 8, 3)]
