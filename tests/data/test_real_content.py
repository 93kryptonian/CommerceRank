"""Content-based retrieval on the real catalogue and folds (skipped when data/splits are absent)."""

from __future__ import annotations

import numpy as np
import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.metrics import validate_recs
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.retrieval.content import ContentConfig, load_item_features, neighbours, recommend_content

s = get_settings()
SPLITS = s.paths.features_dir / "splits"
FOLD = "w55_train"
pytestmark = [pytest.mark.data, pytest.mark.skipif(not SPLITS.exists(), reason="splits not built")]
META = ContentConfig(top_k=5)


@pytest.fixture(scope="module")
def feat():
    con = connect()
    register_processed_views(con, s)
    return load_item_features(con, with_text=True, text_dim=64, cache_dir=s.paths.artifacts_dir / "content")


@pytest.fixture(scope="module")
def fold_con():
    con = connect()
    register_processed_views(con, s)
    fold = load_fold(SPLITS, FOLD)
    register_fold_eval_views(con, SPLITS, fold)
    return con, fold


def test_features_are_aligned_and_complete(feat):
    assert feat.n_items == 105_542 and feat.text.shape == (105_542, 64)
    assert np.allclose(np.linalg.norm(feat.text, axis=1), 1.0, atol=1e-4)
    assert all(len(v) == feat.n_items for v in feat.codes.values())


def test_colour_variants_are_the_nearest_neighbours(feat):
    """With the default weights an article's other colours of the same product rank before unrelated articles."""
    pc = feat.codes["w_product"]
    counts = np.bincount(pc)
    multi = np.flatnonzero(counts[pc] >= 2)
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(multi, 300, replace=False)).astype(np.int32)
    q, c, _ = neighbours(feat, META, sample, np.arange(feat.n_items, dtype=np.int32))
    hits = []
    for a in sample:
        nb = c[q == a]
        hits.append(len(nb) > 0 and pc[nb[0]] == pc[a])  # the first neighbour is another colour of the same product
    assert np.mean(hits) > 0.95


def test_neighbours_stay_in_the_department_and_never_include_the_article_itself(feat):
    sample = np.arange(0, feat.n_items, 997, dtype=np.int32)
    q, c, sim = neighbours(feat, META, sample, np.arange(feat.n_items, dtype=np.int32))
    assert (feat.department[q] == feat.department[c]).all() and (q != c).all()
    assert (sim > 0).all() and (sim <= 1).all()


def test_text_embedding_neighbours_share_the_product_type(feat):
    text_only = ContentConfig(
        **{**{k: 0.0 for k in ContentConfig().to_dict() if k.startswith("w_")}, "w_text": 1.0, "top_k": 5}
    )
    sample = np.arange(0, feat.n_items, 499, dtype=np.int32)
    q, c, _ = neighbours(feat, text_only, sample, np.arange(feat.n_items, dtype=np.int32))
    same_type = feat.codes["w_type"][q] == feat.codes["w_type"][c]
    assert same_type.mean() > 0.8  # descriptions alone recover the product type for >80% of neighbours


def test_recommendations_are_valid_deterministic_and_respect_the_catalogue(fold_con, feat):
    con, fold = fold_con
    recommend_content(con, fold.cutoff, META, feat, n=50)
    validate_recs(con, "content_recs", 50)  # ranks 1..50, unique, only evaluated customers
    first = con.execute("SELECT customer_idx, article_idx, rank FROM content_recs ORDER BY 1, 3").fetchall()
    bought = con.execute(
        """SELECT count(*) FROM content_recs r SEMI JOIN (SELECT DISTINCT customer_idx, article_idx FROM hist_interactions)
           h USING (customer_idx, article_idx)"""
    ).fetchall()[0][0]
    inactive = con.execute(
        f"""SELECT count(*) FROM content_recs r ANTI JOIN (SELECT DISTINCT article_idx FROM hist_interactions
            WHERE (DATE '{fold.cutoff}' - t_dat) < {META.candidate_days}) a USING (article_idx)"""
    ).fetchall()[0][0]
    assert bought == 0 and inactive == 0
    recommend_content(con, fold.cutoff, META, feat, n=50)
    assert first == con.execute("SELECT customer_idx, article_idx, rank FROM content_recs ORDER BY 1, 3").fetchall()


def test_recommendations_ignore_everything_after_the_cutoff(feat):
    """Even if the history view were NOT cutoff-filtered, the SQL guards must ignore later rows."""
    fold = load_fold(SPLITS, FOLD)
    cut = f"DATE '{fold.cutoff.isoformat()}'"

    base = connect()
    register_processed_views(base, s)
    register_fold_eval_views(base, SPLITS, fold)
    recommend_content(base, fold.cutoff, META, feat, n=30)

    t = connect()
    register_processed_views(t, s)
    register_fold_eval_views(t, SPLITS, fold)
    ix = f"read_parquet('{s.processed_interactions_dir}/**/*.parquet', hive_partitioning = true)"
    t.execute(  # unfiltered history with tampered future rows
        f"""CREATE OR REPLACE VIEW hist_interactions AS
            SELECT * REPLACE (CASE WHEN t_dat > {cut} THEN quantity * 100 ELSE quantity END AS quantity,
                              CASE WHEN t_dat > {cut} THEN (article_idx + 1) % 100000 ELSE article_idx END AS article_idx)
            FROM {ix}"""
    )
    recommend_content(t, fold.cutoff, META, feat, n=30)
    q = "SELECT customer_idx, article_idx, rank FROM content_recs ORDER BY 1, 3"
    assert base.execute(q).fetchall() == t.execute(q).fetchall()
