from __future__ import annotations

import math
from datetime import date

import duckdb
import pytest

from commercerank.evaluation.metrics import evaluate, validate_recs
from commercerank.evaluation.split import Fold
from commercerank.retrieval.baselines import BaselineSpec, build_recs, expand_grid

CUTOFF = date(2020, 9, 8)
FOLD = Fold("w01_validation", "validation", 1, CUTOFF, date(2020, 9, 9), date(2020, 9, 15))


def make_con() -> duckdb.DuckDBPyConnection:
    """Customer 0 -> relevant {10, 11, 12}; customer 1 -> relevant {20}; customer 2 -> relevant {30..49} (20 items)."""
    c = duckdb.connect()
    c.execute("CREATE TABLE fold_targets(customer_idx INT, n_target_articles INT, history_segment VARCHAR)")
    c.execute("INSERT INTO fold_targets VALUES (0, 3, 'active'), (1, 1, 'recent'), (2, 20, 'lapsed')")
    rows = [(0, a) for a in (10, 11, 12)] + [(1, 20)] + [(2, a) for a in range(30, 50)]
    c.execute("CREATE TABLE fold_labels(customer_idx INT, article_idx INT)")
    c.executemany("INSERT INTO fold_labels VALUES (?, ?)", rows)
    c.execute("CREATE TABLE hist_interactions(t_dat DATE, customer_idx INT, article_idx INT, quantity INT)")
    c.execute("INSERT INTO hist_interactions VALUES (DATE '2020-09-07', 9, 10, 1), (DATE '2020-09-07', 9, 11, 1)")
    return c


def set_recs(c, rows):
    c.execute("CREATE OR REPLACE TABLE recs(customer_idx INT, article_idx INT, rank INT)")
    if rows:
        c.executemany("INSERT INTO recs VALUES (?, ?, ?)", rows)


def test_hand_computed_metrics():
    c = make_con()
    # customer 0: hits at ranks 1 and 3 of 3 relevant
    set_recs(c, [(0, 10, 1), (0, 99, 2), (0, 11, 3), (0, 98, 4)])
    c.execute("DELETE FROM fold_targets WHERE customer_idx <> 0")
    r = evaluate(c, CUTOFF.isoformat())
    assert r["map"] == pytest.approx((1 / 1 + 2 / 3) / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["precision"] == pytest.approx(2 / 12)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert r["ndcg"] == pytest.approx((1 + 1 / math.log2(4)) / ideal)


def test_perfect_and_empty_lists():
    c = make_con()
    # perfect: relevant articles first. Customer 2 has 20 relevant but only 12 slots -> AP normalised by min(m, k)
    set_recs(c, [(0, 10, 1), (0, 11, 2), (0, 12, 3), (1, 20, 1)] + [(2, 30 + i, i + 1) for i in range(12)])
    r = evaluate(c, CUTOFF.isoformat())
    assert r["map"] == pytest.approx(1.0)
    assert r["ndcg"] == pytest.approx(1.0)
    assert r["recall"] == pytest.approx((1.0 + 1.0 + 12 / 20) / 3)
    # no recommendations at all -> everything scores 0 (customers without recs are not dropped)
    set_recs(c, [])
    r0 = evaluate(c, CUTOFF.isoformat())
    assert (r0["map"], r0["recall"], r0["ndcg"], r0["n_customers"]) == (0.0, 0.0, 0.0, 3)
    assert r0["customers_with_recs"] == 0.0


def test_segments_and_coverage():
    c = make_con()
    set_recs(c, [(0, 10, 1), (1, 99, 1), (2, 30, 1)])
    r = evaluate(c, CUTOFF.isoformat())
    assert set(r["segments"]) == {"active", "recent", "lapsed"}
    assert r["segments"]["active"]["map"] == pytest.approx(1 / 3)  # hit at rank 1, m=3
    assert r["segments"]["recent"]["map"] == 0.0
    assert r["distinct_recommended"] == 3
    assert r["active_catalog"] == 2  # articles 10 and 11 sold within 28 days before cutoff
    assert r["catalog_coverage"] == pytest.approx(0.5)  # only article 10 of the 2 active articles is recommended
    assert r["stale_slot_share"] == pytest.approx(2 / 3)  # articles 99 and 30 are outside the active catalogue


@pytest.mark.parametrize(
    "rows",
    [
        [(0, 10, 0)],  # rank below 1
        [(0, 10, 13)],  # rank above k
        [(0, 10, 1), (0, 11, 1)],  # duplicate rank
        [(0, 10, 1), (0, 10, 2)],  # duplicate article
        [(7, 10, 1)],  # customer outside evaluation population
    ],
)
def test_invalid_recs_rejected(rows):
    c = make_con()
    set_recs(c, rows)
    with pytest.raises(ValueError, match="Invalid recs"):
        validate_recs(c)


# --------------------------------------------------------------------------- baselines on the same toy data
def baseline_con():
    c = make_con()
    c.execute("DELETE FROM hist_interactions")
    c.execute("CREATE TABLE articles(article_idx INT, product_type_no INT)")
    c.executemany("INSERT INTO articles VALUES (?, ?)", [(a, 1 if a < 20 else 2) for a in range(0, 60)])
    # history: article 10 sold 5x on 09-07 (hot), article 11 3x on 09-01, article 5 1x on 08-01;
    # customer 0 bought article 11 and article 5 before.
    c.execute(
        """INSERT INTO hist_interactions VALUES
           (DATE '2020-09-07', 8, 10, 5), (DATE '2020-09-01', 8, 11, 3), (DATE '2020-08-01', 8, 5, 1),
           (DATE '2020-09-01', 0, 11, 1), (DATE '2020-08-01', 0, 5, 1)"""
    )
    return c


@pytest.mark.parametrize(
    "spec",
    [
        BaselineSpec("global_all"),
        BaselineSpec("recent", {"window_days": 7}),
        BaselineSpec("decay", {"half_life": 7}),
        BaselineSpec("category", {"half_life": 7, "profile_days": 90, "n_types": 2}),
        BaselineSpec("repurchase", {"half_life": 30}),
    ],
)
def test_every_baseline_yields_valid_recs(spec):
    c = baseline_con()
    build_recs(c, FOLD, spec, k=3)
    validate_recs(c, k=3)
    got = c.execute("SELECT customer_idx, count(*) FROM recs GROUP BY 1 ORDER BY 1").fetchall()
    assert got == [(0, 3), (1, 3), (2, 3)]  # every evaluation customer gets a full list, even without history


def test_recent_window_changes_ranking():
    c = baseline_con()
    build_recs(c, FOLD, BaselineSpec("recent", {"window_days": 3}), k=3)
    top_recent = c.execute("SELECT article_idx FROM recs WHERE customer_idx = 1 AND rank = 1").fetchall()[0][0]
    assert top_recent == 10  # 5 sales in the last 3 days
    build_recs(c, FOLD, BaselineSpec("global_all"), k=3)
    assert c.execute("SELECT article_idx FROM recs WHERE customer_idx = 1 ORDER BY rank").fetchall() == [
        (10,),
        (11,),
        (5,),
    ]


def test_repurchase_ranks_own_history_first_and_fills_with_popularity():
    c = baseline_con()
    build_recs(c, FOLD, BaselineSpec("repurchase", {"half_life": 30}), k=3)
    cust0 = [a for (a,) in c.execute("SELECT article_idx FROM recs WHERE customer_idx = 0 ORDER BY rank").fetchall()]
    assert cust0[:2] == [11, 5]  # own items, most recent first
    assert cust0[2] == 10  # popularity fill
    cust1 = [a for (a,) in c.execute("SELECT article_idx FROM recs WHERE customer_idx = 1 ORDER BY rank").fetchall()]
    assert cust1[0] == 10  # no history -> pure popularity


def test_baselines_ignore_future_labels():
    """Labels (fold_labels) must not influence any baseline."""
    c = baseline_con()
    specs = [
        BaselineSpec("recent", {"window_days": 7}),
        BaselineSpec("repurchase", {"half_life": 30}),
        BaselineSpec("category", {"half_life": 7, "profile_days": 90, "n_types": 2}),
    ]
    out = {}
    for flavour in ("real", "empty"):
        if flavour == "empty":
            c.execute("DELETE FROM fold_labels")
        for sp in specs:
            build_recs(c, FOLD, sp, k=3)
            out.setdefault(sp.name, []).append(c.execute("SELECT * FROM recs ORDER BY 1, 3").fetchall())
    assert all(v[0] == v[1] for v in out.values())


def test_expand_grid():
    assert [s.name for s in expand_grid("global_all", {})] == ["global_all"]
    specs = expand_grid("category", {"half_life": [4, 7], "n_types": [3]})
    assert [s.params for s in specs] == [{"half_life": 4, "n_types": 3}, {"half_life": 7, "n_types": 3}]
