"""ALS on the real dataset (skipped when data/splits are absent). Uses a small, fast configuration."""

from __future__ import annotations

import numpy as np
import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold, register_history_views
from commercerank.retrieval.als import (
    ALSConfig,
    active_articles,
    build_liked,
    build_matrix,
    fit_als,
    recommend,
    run_experiment,
)

s = get_settings()
SPLITS = s.paths.features_dir / "splits"
FOLD = "w55_train"  # smallest history -> fastest
pytestmark = [pytest.mark.data, pytest.mark.skipif(not SPLITS.exists(), reason="splits not built")]
SMALL = ALSConfig(factors=8, iterations=2, alpha=10.0, weighting="capped", history_days=90)


@pytest.fixture(scope="module")
def ctx():
    con = connect()
    register_processed_views(con, s)
    fold = load_fold(SPLITS, FOLD)
    register_history_views(con, fold.cutoff)
    shape = (
        con.execute("SELECT count(*) FROM customers").fetchall()[0][0],
        con.execute("SELECT count(*) FROM articles").fetchall()[0][0],
    )
    return con, fold, shape


def test_matrix_only_contains_recent_history_and_matches_the_data(ctx):
    con, fold, shape = ctx
    m = build_matrix(con, fold.cutoff, SMALL, shape)
    expected = con.execute(
        f"""SELECT count(*) FROM (SELECT DISTINCT customer_idx, article_idx FROM hist_interactions
                                WHERE (DATE '{fold.cutoff}' - t_dat) < 90)"""
    ).fetchall()[0][0]
    assert m.nnz == expected and (m.data > 0).all()
    assert build_matrix(con, fold.cutoff, ALSConfig(history_days=None), shape).nnz > m.nnz  # the full history is larger


def test_matrix_does_not_depend_on_data_after_the_cutoff(ctx):
    con, fold, shape = ctx
    cut = f"DATE '{fold.cutoff.isoformat()}'"
    base = build_matrix(con, fold.cutoff, ALSConfig(weighting="log", half_life_days=30), shape)

    t = connect()
    register_processed_views(t, s)
    ix = f"read_parquet('{s.processed_interactions_dir}/**/*.parquet', hive_partitioning = true)"
    t.execute(
        f"""CREATE OR REPLACE VIEW interactions AS
            SELECT * REPLACE (CASE WHEN t_dat > {cut} THEN quantity * 100 ELSE quantity END AS quantity,
                              CASE WHEN t_dat > {cut} THEN 99 ELSE article_idx END AS article_idx) FROM {ix}"""
    )
    register_history_views(t, fold.cutoff)
    tampered = build_matrix(t, fold.cutoff, ALSConfig(weighting="log", half_life_days=30), shape)
    assert (base != tampered).nnz == 0


def test_recommendations_exclude_bought_and_inactive_articles_and_skip_cold_start(ctx):
    con, fold, shape = ctx
    matrix, liked = build_matrix(con, fold.cutoff, SMALL, shape), build_liked(con, shape)
    model = fit_als(matrix, SMALL)
    active = active_articles(con, fold.cutoff, 28)
    rng = np.random.default_rng(0)
    users = rng.choice(shape[0], 400, replace=False).astype(np.int32)
    kept, ids, _ = recommend(model, liked, users, n=20, items=active, filter_liked=True)
    assert 0 < len(kept) <= len(users)
    assert set(kept) == {u for u in users if liked.indptr[u + 1] > liked.indptr[u]}  # cold-start customers skipped
    assert set(np.unique(ids[ids >= 0])) <= set(active)  # only the active catalogue
    for u, row in zip(kept[:100], ids[:100], strict=True):
        assert not (set(row[row >= 0]) & set(liked[u].indices))  # nothing already bought


def test_run_experiment_returns_consistent_metrics():
    res = run_experiment(SMALL.to_dict(), FOLD, [dict(n=50, active_days=28, filter_liked=True)], ks=(12, 50), threads=2)
    v = res["variants"]["n50_act28_new"]
    assert res["nnz"] > 0 and v["users_with_recs"] > 0
    for label in ("std", "new"):
        assert 0 <= v[label]["12"]["recall"] <= v[label]["50"]["recall"] <= 1  # recall can only grow with K
    # the new-pair population is a subset of customers with labels and has fewer label pairs per customer
    assert v["new"]["50"]["n_customers"] <= v["std"]["50"]["n_customers"]
