"""The evaluation protocol on the real w01 population (light: reads small files and single columns).

These tests do not train or score anything and never touch the spent test week's data.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from commercerank.config import get_settings
from commercerank.evaluation.protocol import load_protocol

s = get_settings()
FEATURES = s.paths.features_dir
TARGETS = FEATURES / "splits" / "w01_validation" / "target_customers.parquet"
SAMPLE = FEATURES / "ranking" / "w01_validation" / "eval_sample.parquet"
SCORES = FEATURES / "ranking" / "w01_validation" / "scores_propensity_v1.parquet"
pytestmark = [pytest.mark.data, pytest.mark.skipif(not TARGETS.exists(), reason="folds not built")]


@pytest.fixture(scope="module")
def protocol():
    return load_protocol()


@pytest.fixture(scope="module")
def targets() -> pl.DataFrame:
    return pl.read_parquet(TARGETS, columns=["customer_idx", "history_segment"])


def test_registered_populations_match_the_real_validation_week(protocol, targets):
    idx = targets["customer_idx"].to_numpy()
    assert len(idx) == len(np.unique(idx)) == 72_019
    found = protocol.check_expected(idx)  # raises if the count or the digest differs
    assert found["selection"]["customers"] == 35_954 and found["reporting"]["customers"] == 36_065


def test_both_populations_cover_every_segment_in_similar_proportions(protocol, targets):
    sel = targets.filter(pl.Series(protocol.mask(targets["customer_idx"].to_numpy(), "selection")))
    rep = targets.filter(pl.Series(protocol.mask(targets["customer_idx"].to_numpy(), "reporting")))
    for seg in ("active", "recent", "lapsed", "cold_start"):
        a, b = (sel["history_segment"] == seg).sum(), (rep["history_segment"] == seg).sum()
        assert a > 0 and b > 0 and abs(a - b) / max(a, b) < 0.1, seg


def test_cold_start_is_a_small_segment_in_the_reporting_population(protocol, targets):
    """Fixes the fact the P0-5 small-segment rule relies on (minimum large-segment size 5,000)."""
    rep = targets.filter(pl.Series(protocol.mask(targets["customer_idx"].to_numpy(), "reporting")))
    sizes = rep.group_by("history_segment").len().to_dict(as_series=False)
    by = dict(zip(sizes["history_segment"], sizes["len"], strict=True))
    assert by["cold_start"] < 5_000 <= min(by["active"], by["recent"], by["lapsed"])


@pytest.mark.skipif(not SAMPLE.exists(), reason="ranking data not built")
def test_the_legacy_early_stopping_sample_mixed_both_populations(protocol):
    """Characterisation of history: the pre-protocol sample is why the training scripts now filter it."""
    idx = pl.read_parquet(SAMPLE, columns=["customer_idx"])["customer_idx"].unique().to_numpy()
    assert protocol.mask(idx, "selection").any() and protocol.mask(idx, "reporting").any()
    filtered = idx[protocol.mask(idx, "selection")]
    protocol.assert_selection_only(filtered)  # what the scripts now pass to early stopping


@pytest.mark.skipif(not SCORES.exists(), reason="propensity scores not built")
def test_the_existing_calibration_split_is_the_same_parity_rule(protocol):
    """train_propensity fits the calibrator on even customers and evaluates on odd ones: identical to the protocol."""
    df = pl.read_parquet(SCORES, columns=["customer_idx", "calib_split"])
    idx = df["customer_idx"].to_numpy()
    fit = (df["calib_split"] == "fit").to_numpy()
    assert (fit == protocol.mask(idx, "selection")).all()
    assert ((~fit) == protocol.mask(idx, "reporting")).all()


def test_the_spent_test_week_is_registered_and_its_report_exists(protocol):
    assert "w00_test" in protocol.spent_folds
    assert (s.paths.reports_dir / "test_week_evaluation.json").exists()  # the single historical evaluation


def test_customer_index_is_dense_and_ordered_by_the_hashed_id():
    """Parity is 'hash-ordered' only while customer_idx follows customer_id order (ids are never printed)."""
    df = pl.read_parquet(s.processed_customers, columns=["customer_idx", "customer_id"]).sort("customer_idx")
    assert df["customer_idx"].to_list() == list(range(df.height))
    assert df["customer_id"].is_sorted(descending=False) and df["customer_id"].n_unique() == df.height
