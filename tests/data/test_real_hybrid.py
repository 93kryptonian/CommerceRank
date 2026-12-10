"""Integrity of the candidate files built by scripts/run_hybrid.py (skipped when they are absent)."""

from __future__ import annotations

import json

import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.evaluation.split import load_fold
from commercerank.retrieval.hybrid import BIT, SHORT, SOURCES

s = get_settings()
CAND = s.paths.features_dir / "candidates"
SPLITS = s.paths.features_dir / "splits"
pytestmark = [pytest.mark.data, pytest.mark.skipif(not CAND.exists(), reason="candidates not built")]
FOLDS = sorted(p.name for p in CAND.iterdir() if p.is_dir()) if CAND.exists() else []


@pytest.fixture(scope="module")
def con():
    return connect()


def path(fold: str) -> str:
    return str(CAND / fold / "candidates.parquet")


# The spent test week (w00_test) was assembled exactly once, for the documented 25% customer sample, and scored once
# (reports/test_week_evaluation.md). Its files exist as history only: this does not permit any new use of them.
SPENT = "w00_test"
SPENT_CUSTOMERS = 17_179
LIST_LENGTH = 200
READABLE = [f for f in FOLDS if f != SPENT]  # spent-week candidate rows are never read again (operating agreement)


def test_every_non_test_fold_was_built_and_the_test_fold_only_as_the_documented_sample():
    non_test = {p.name for p in SPLITS.iterdir() if p.is_dir() and load_fold(SPLITS, p.name).role != "test"}
    assert non_test <= set(FOLDS), "every non-test fold must have candidates"
    assert set(FOLDS) - non_test <= {SPENT}, "the only extra fold allowed is the spent test week"
    assert [f for f in FOLDS if load_fold(SPLITS, f).role == "test"] in ([], [SPENT])
    if SPENT in FOLDS:  # provenance file only; no customer data is read
        meta = json.loads((CAND / SPENT / "meta.json").read_text())
        assert meta["sample_pct"] == 25 and meta["customers"] == SPENT_CUSTOMERS


@pytest.mark.parametrize("fold", READABLE)
def test_lists_are_complete_unique_and_ranked(con, fold):
    n_cust, bad_len, dup, bad_rank = con.execute(
        f"""WITH c AS (SELECT customer_idx, count(*) n, count(DISTINCT article_idx) d, min(final_rank) lo, max(final_rank) hi
                       FROM read_parquet('{path(fold)}') GROUP BY 1)
            SELECT count(*), count(*) FILTER (WHERE n <> 200), count(*) FILTER (WHERE d <> n), count(*) FILTER (WHERE lo <> 1 OR hi <> n) FROM c"""
    ).fetchall()[0]
    assert n_cust > 50_000 and bad_len == 0 and dup == 0 and bad_rank == 0
    pop = con.execute(f"SELECT count(*) FROM read_parquet('{path(fold)}') WHERE als_affinity IS NULL").fetchall()[0][0]
    assert pop == 0


@pytest.mark.parametrize("fold", READABLE)
def test_provenance_columns_are_consistent(con, fold):
    mask_terms = " + ".join(f"CASE WHEN {SHORT[s_]}_rank IS NOT NULL THEN {BIT[s_]} ELSE 0 END" for s_ in SOURCES)
    n_terms = " + ".join(f"CASE WHEN {SHORT[s_]}_rank IS NOT NULL THEN 1 ELSE 0 END" for s_ in SOURCES)
    bad = con.execute(
        f"""SELECT count(*) FROM read_parquet('{path(fold)}')
            WHERE src_mask <> ({mask_terms}) OR n_sources <> ({n_terms}) OR n_sources = 0
               OR (rep_rank IS NOT NULL AND rep_score IS NULL) OR (als_rank IS NOT NULL AND als_score IS NULL)"""
    ).fetchall()[0][0]
    assert bad == 0


@pytest.mark.parametrize("fold", READABLE)
def test_candidates_are_articles_that_existed_at_the_cutoff(con, fold):
    """No candidate may be an article that first sold after the fold's cutoff (it would not exist yet)."""
    pf = s.paths.features_dir / "product_features" / fold / "product_features.parquet"
    unknown = con.execute(
        f"""SELECT count(*) FROM (SELECT DISTINCT article_idx FROM read_parquet('{path(fold)}')) c
            ANTI JOIN read_parquet('{pf}') p USING (article_idx)"""
    ).fetchall()[0][0]
    assert unknown == 0


def test_meta_records_the_configuration_used():
    meta = json.loads((CAND / "w01_validation" / "meta.json").read_text())
    assert {"fold", "cutoff", "fusion", "als", "content"} <= set(meta) and meta["cutoff"] == load_fold(
        SPLITS, "w01_validation"
    ).cutoff.isoformat()
