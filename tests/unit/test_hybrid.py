from __future__ import annotations

import duckdb
import numpy as np
import pytest

from commercerank.retrieval.hybrid import (
    FusionConfig,
    add_als_affinity,
    als_affinity,
    fuse,
    provenance_report,
)


def make_con() -> duckdb.DuckDBPyConnection:
    """Customer 0 has all four sources; customer 1 is a cold-start customer (popularity only)."""
    c = duckdb.connect()
    spec = {
        "repurchase": [(0, 10, 1, 1.0), (0, 11, 2, 0.5)],
        "als": [(0, 20, 1, 0.9), (0, 10, 2, 0.8), (0, 21, 3, 0.7)],
        "content": [(0, 30, 1, 0.6), (0, 20, 2, 0.5)],
        "popularity": [(0, 40, 1, 9.0), (0, 41, 2, 8.0), (0, 42, 3, 7.0), (0, 10, 4, 6.0)]
        + [(1, 40, 1, 9.0), (1, 41, 2, 8.0), (1, 42, 3, 7.0), (1, 10, 4, 6.0)],
    }
    for name, rows in spec.items():
        c.execute(f"CREATE TABLE src_{name}(customer_idx INT, article_idx INT, rank INT, score DOUBLE)")
        c.executemany(f"INSERT INTO src_{name} VALUES (?, ?, ?, ?)", rows)
    return c


def lists(con) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for cu, a in con.execute(
        "SELECT customer_idx, article_idx FROM candidates ORDER BY customer_idx, final_rank"
    ).fetchall():
        out.setdefault(cu, []).append(a)
    return out


ONE_EACH = {"repurchase": 1, "als": 1, "content": 1, "popularity": 1}


def test_quota_method_hand_computed():
    con = make_con()
    fuse(con, FusionConfig(method="quota", list_length=5, quotas=ONE_EACH))
    # picked: 10 (rep 1), 20 (als 1), 30 (content 1), 40 (pop 1). Order by RRF: 10 (3 sources) > 20 (2) > 30 = 40 (tie -> lower id).
    # Fill: 11 and 41 tie at 1/62 -> 11.
    assert lists(con)[0] == [10, 20, 30, 40, 11]


def test_quota_guarantee_keeps_a_source_that_rrf_alone_would_drop():
    k4 = dict(list_length=4, weights={"repurchase": 1, "als": 1, "content": 1, "popularity": 0.1})
    con = make_con()
    fuse(con, FusionConfig(method="rrf", **k4))
    assert lists(con)[0] == [10, 20, 30, 11]  # the popularity-only article 40 is outscored
    fuse(con, FusionConfig(method="quota", quotas=ONE_EACH, **k4))
    assert lists(con)[0] == [10, 20, 30, 40]  # ... but its quota guarantees it a slot


def test_provenance_columns():
    con = make_con()
    fuse(con, FusionConfig(method="quota", list_length=5, quotas=ONE_EACH))
    row = con.execute(
        """SELECT src_mask, n_sources, rep_rank, als_rank, content_rank, pop_rank, rep_score, als_score, content_score
           FROM candidates WHERE customer_idx = 0 AND article_idx = 10"""
    ).fetchall()[0]
    assert row[:6] == (1 + 2 + 8, 3, 1, 2, None, 4)
    assert row[6] == pytest.approx(1.0) and row[7] == pytest.approx(0.8) and row[8] is None
    only_content = con.execute("SELECT src_mask, n_sources FROM candidates WHERE article_idx = 30").fetchall()[0]
    assert only_content == (4, 1)


def test_lists_are_unique_contiguous_bounded_and_cold_start_gets_popularity_only():
    con = make_con()
    fuse(con, FusionConfig(method="quota", list_length=5, quotas=ONE_EACH))
    assert lists(con)[1] == [40, 41, 42, 10]  # fewer than k: only the popularity list exists for this customer
    for cu in (0, 1):
        ranks = [
            r[0]
            for r in con.execute(f"SELECT final_rank FROM candidates WHERE customer_idx = {cu} ORDER BY 1").fetchall()
        ]
        assert ranks == list(range(1, len(ranks) + 1)) and len(ranks) <= 5
        assert con.execute(
            f"SELECT count(*) = count(DISTINCT article_idx) FROM candidates WHERE customer_idx = {cu}"
        ).fetchall()[0][0]
    assert con.execute("SELECT max(src_mask) FROM candidates WHERE customer_idx = 1").fetchall()[0][0] == 8


def test_missing_sources_are_skipped_and_leave_null_columns():
    con = make_con()
    fuse(
        con,
        FusionConfig(method="rrf", list_length=10),
        tables={"repurchase": "src_repurchase", "popularity": "src_popularity"},
    )
    assert (
        con.execute(
            "SELECT count(*) FROM candidates WHERE als_rank IS NOT NULL OR content_rank IS NOT NULL"
        ).fetchall()[0][0]
        == 0
    )
    assert set(lists(con)[0]) == {10, 11, 40, 41, 42}


def test_config_validation_and_names():
    with pytest.raises(ValueError):
        FusionConfig(method="average")
    with pytest.raises(ValueError):
        FusionConfig(quotas={"tiktok": 5})
    assert FusionConfig(method="rrf").name.startswith("rrf[") and FusionConfig().name.startswith("quota[")


def test_als_affinity_dot_products_in_chunks():
    uf = np.array([[1, 2], [3, 4]], dtype=np.float32)
    itf = np.array([[1, 0], [0, 1], [2, 2]], dtype=np.float32)
    got = als_affinity(uf, itf, np.array([0, 0, 1]), np.array([0, 1, 2]), chunk=2)
    assert list(got) == [1.0, 2.0, 14.0]


def test_add_als_affinity_covers_every_candidate():
    con = make_con()
    fuse(con, FusionConfig(method="quota", list_length=5, quotas=ONE_EACH))
    uf = np.arange(2 * 3, dtype=np.float32).reshape(2, 3)
    itf = np.ones((50, 3), dtype=np.float32)
    add_als_affinity(con, uf, itf)
    n, nn = con.execute("SELECT count(*), count(als_affinity) FROM candidates_aff").fetchall()[0]
    assert n == nn == con.execute("SELECT count(*) FROM candidates").fetchall()[0][0]
    assert con.execute("SELECT als_affinity FROM candidates_aff WHERE customer_idx = 1 LIMIT 1").fetchall()[0][
        0
    ] == pytest.approx(12.0)


def test_provenance_report():
    con = make_con()
    fuse(con, FusionConfig(method="quota", list_length=5, quotas=ONE_EACH))
    con.execute("CREATE TABLE fold_labels(customer_idx INT, article_idx INT)")
    con.executemany("INSERT INTO fold_labels VALUES (?, ?)", [(0, 10), (0, 40), (0, 50)])  # 50 is not a candidate
    r = provenance_report(con)
    assert r["recall_pairs"] == pytest.approx(2 / 3) and r["unreached"] == pytest.approx(1 / 3)
    assert r["hit_by_source"] == {
        "repurchase": pytest.approx(1 / 3),
        "als": pytest.approx(1 / 3),
        "content": 0.0,
        "popularity": pytest.approx(2 / 3),
    }
    assert r["hit_only_by_source"]["popularity"] == pytest.approx(1 / 3) and r["hit_by_multiple"] == pytest.approx(
        1 / 3
    )
