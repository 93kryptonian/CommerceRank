from __future__ import annotations

from datetime import date

import duckdb
import polars as pl
import pytest

from commercerank.evaluation.compare import (
    exposure,
    paired,
    per_customer,
    ranks_from_scores,
    register_ranked,
    summarize,
)

CUTOFF = date(2020, 9, 8)


def make_con() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute("CREATE TABLE fold_targets(customer_idx INT, n_target_articles INT, history_segment VARCHAR)")
    c.executemany("INSERT INTO fold_targets VALUES (?, ?, ?)", [(0, 3, "active"), (1, 1, "recent")])
    c.execute("CREATE TABLE fold_labels(customer_idx INT, article_idx INT)")
    c.executemany("INSERT INTO fold_labels VALUES (?, ?)", [(0, 10), (0, 11), (0, 12), (1, 20)])
    c.execute("CREATE TABLE hist_interactions(t_dat DATE, customer_idx INT, article_idx INT)")
    # articles 10, 11, 20, 30 sold in the last 28 days; 99 sold long ago; 40 sold after the cutoff (must be ignored)
    c.executemany(
        "INSERT INTO hist_interactions VALUES (?, ?, ?)",
        [
            ("2020-09-01", 7, 10),
            ("2020-09-02", 7, 11),
            ("2020-09-03", 7, 20),
            ("2020-09-04", 7, 30),
            ("2020-01-01", 7, 99),
            ("2020-09-20", 7, 40),
        ],
    )
    return c


def test_ranks_from_scores_orders_by_score_and_breaks_ties_by_article():
    df = pl.DataFrame(
        {"customer_idx": [0, 0, 0, 1, 1], "article_idx": [5, 3, 4, 8, 9], "score": [0.5, 0.9, 0.5, 1.0, 2.0]}
    )
    r = ranks_from_scores(df, k=2).sort("customer_idx", "rank")
    assert r.rows() == [
        (0, 3, 1),
        (0, 4, 2),
        (1, 9, 1),
        (1, 8, 2),
    ]  # 4 and 5 tie at 0.5 -> lower id first; k=2 truncates


def test_per_customer_metrics_hand_computed():
    con = make_con()
    # customer 0: hits at ranks 1 and 3 of 3 relevant; customer 1: relevant article at rank 2
    ranked = pl.DataFrame(
        {"customer_idx": [0, 0, 0, 1, 1], "article_idx": [10, 99, 11, 5, 20], "rank": [1, 2, 3, 1, 2]}
    )
    register_ranked(con, "r", ranked)
    df = per_customer(con, "r", 12)
    assert df["customer_idx"].to_list() == [0, 1]
    assert df["ap"][0] == pytest.approx((1 + 2 / 3) / 3) and df["ap"][1] == pytest.approx(0.5)
    assert df["recall"].to_list() == pytest.approx([2 / 3, 1.0])
    s = summarize({12: df})
    assert (
        s["map_12"] == pytest.approx(((1 + 2 / 3) / 3 + 0.5) / 2)
        and s["n_customers"] == 2
        and s["map_12_ci"][0] <= s["map_12"] <= s["map_12_ci"][1]
    )


def test_recall_at_larger_k_counts_later_hits():
    con = make_con()
    register_ranked(con, "r", pl.DataFrame({"customer_idx": [0, 0, 0], "article_idx": [99, 10, 11], "rank": [1, 2, 3]}))
    assert per_customer(con, "r", 1)["recall"][0] == 0.0
    assert per_customer(con, "r", 3)["recall"][0] == pytest.approx(2 / 3)


def test_exposure_coverage_stale_share_and_concentration():
    con = make_con()
    # active catalogue at the cutoff = {10, 11, 20, 30}; article 99 is stale; 40 is after the cutoff and must not count
    ranked = pl.DataFrame({"customer_idx": [0, 0, 1, 1], "article_idx": [10, 99, 10, 40], "rank": [1, 2, 1, 2]})
    register_ranked(con, "r", ranked)
    e = exposure(con, "r", CUTOFF, k=12)
    assert e["distinct_recommended"] == 3 and e["active_catalog"] == 4
    assert e["catalog_coverage"] == pytest.approx(1 / 4)  # only article 10 is in the active catalogue
    assert e["stale_slot_share"] == pytest.approx(2 / 4)  # 99 and 40 are not in the active catalogue as of the cutoff
    assert e["top1_slot_share"] == pytest.approx(2 / 4) and e["top100_slot_share"] == pytest.approx(1.0)


def test_paired_comparison_requires_alignment_and_detects_a_gap():
    con = make_con()
    good = pl.DataFrame({"customer_idx": [0, 0, 0, 1], "article_idx": [10, 11, 12, 20], "rank": [1, 2, 3, 1]})
    bad = pl.DataFrame({"customer_idx": [0, 1], "article_idx": [99, 98], "rank": [1, 1]})
    register_ranked(con, "good", good)
    register_ranked(con, "bad", bad)
    a, b = per_customer(con, "good", 12), per_customer(con, "bad", 12)
    r = paired(a, b)
    assert r["mean_diff"] > 0 and r["mean_a"] == pytest.approx(1.0) and r["mean_b"] == 0.0
    with pytest.raises(ValueError):
        paired(a, b.filter(pl.col("customer_idx") == 0))
