"""Ranking dataset and model on the real data (skipped when they are absent)."""

from __future__ import annotations

import json

import polars as pl
import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.ranking.dataset import PAIR_COLS, AssembleConfig, assemble_fold, feature_names

s = get_settings()
SPLITS = s.paths.features_dir / "splits"
RANK = s.paths.features_dir / "ranking"
MODEL = s.paths.artifacts_dir / "ranker" / "lgbm_v1"
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not (RANK / "w01_validation" / "eval_full.parquet").exists(), reason="ranking data not built"),
]


def test_only_training_folds_and_validation_were_assembled():
    # w00_test exists as history: its single 25% scoring input (eval_full.parquet), and nothing else. That is not
    # permission to use it; the evaluation protocol refuses the spent fold (tests/unit/test_protocol.py).
    folds = {p.name for p in RANK.iterdir() if p.is_dir()}
    assert all(load_fold(SPLITS, f).role in ("train", "validation") for f in folds - {"w00_test"})
    if "w00_test" in folds:  # directory listing only; no data is read
        assert {p.name for p in (RANK / "w00_test").iterdir()} == {"eval_full.parquet"}


def test_features_exclude_ids_and_labels_and_match_the_model():
    meta = json.loads((MODEL / "meta.json").read_text())
    assert meta["features"] == feature_names()
    assert not ({"customer_idx", "article_idx", "label", "label_qty"} & set(meta["features"]))
    assert meta["validation_fold"] == "w01_validation" and "w00_test" not in meta["train_folds"]


def test_pair_features_ignore_everything_after_the_cutoff(tmp_path):
    """Replace all post-cutoff history with extreme values (history view NOT cutoff-filtered): the features must not change."""
    fold = load_fold(SPLITS, "w55_train")
    cut = f"DATE '{fold.cutoff.isoformat()}'"
    cfg = AssembleConfig(customer_pct=10, negative_pct=20, seed=5)

    base = connect()
    register_processed_views(base, s)
    register_fold_eval_views(base, SPLITS, fold)
    assemble_fold(base, fold, s.paths.features_dir, tmp_path / "a.parquet", cfg)

    t = connect()
    register_processed_views(t, s)
    register_fold_eval_views(t, SPLITS, fold)
    ix = f"read_parquet('{s.processed_interactions_dir}/**/*.parquet', hive_partitioning = true)"
    tx = f"read_parquet('{s.processed_transactions_dir}/**/*.parquet', hive_partitioning = true)"
    t.execute(
        f"""CREATE OR REPLACE VIEW hist_interactions AS
            SELECT * REPLACE (CASE WHEN t_dat > {cut} THEN quantity * 100 ELSE quantity END AS quantity,
                              CASE WHEN t_dat > {cut} THEN revenue * 50 ELSE revenue END AS revenue,
                              CASE WHEN t_dat > {cut} THEN (article_idx + 3) % 100000 ELSE article_idx END AS article_idx) FROM {ix}"""
    )
    t.execute(
        f"CREATE OR REPLACE VIEW hist_transactions AS SELECT * REPLACE (CASE WHEN t_dat > {cut} THEN price * 50 ELSE price END AS price) FROM {tx}"
    )
    assemble_fold(t, fold, s.paths.features_dir, tmp_path / "b.parquet", cfg)

    a, b = pl.read_parquet(tmp_path / "a.parquet"), pl.read_parquet(tmp_path / "b.parquet")
    assert a.height == b.height > 1000
    for col in PAIR_COLS:
        assert a[col].fill_null(-1).equals(b[col].fill_null(-1)), col  # identical, nulls included


def test_validation_lists_are_the_hybrid_candidates_and_labels_are_target_window_purchases():
    fold = load_fold(SPLITS, "w01_validation")
    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, SPLITS, fold)
    full = str(RANK / "w01_validation" / "eval_full.parquet")
    cand = str(s.paths.features_dir / "candidates" / "w01_validation" / "candidates.parquet")
    same_rows = con.execute(
        f"SELECT (SELECT count(*) FROM read_parquet('{full}')) = (SELECT count(*) FROM read_parquet('{cand}'))"
    ).fetchall()[0][0]
    assert same_rows  # eval_full keeps every candidate (no sampling)
    # label == 1 exactly when the pair is in the target-window labels
    mismatch = con.execute(
        f"""SELECT count(*) FROM read_parquet('{full}') r LEFT JOIN fold_labels l USING (customer_idx, article_idx)
            WHERE (r.label = 1) <> (l.customer_idx IS NOT NULL)"""
    ).fetchall()[0][0]
    assert mismatch == 0


def test_model_beats_the_sprint1_baseline_on_validation():
    rep = json.loads((s.paths.reports_dir / "ranker_report.json").read_text())
    m = rep["metrics"]["model"]["12"]
    assert m["map"] > 0.0244 and m["ndcg"] > 0.0344  # Sprint 1 repurchase baseline on the same fold
    assert m["map"] < 0.10  # a leak would push a ranker for this task far above single-digit MAP@12
