from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from commercerank.business.scoring import expected_value, list_stats, overlap, scoring_frame, top_k
from commercerank.ranking.propensity import (
    Calibrator,
    PropensityParams,
    brier,
    brier_skill,
    calibration_summary,
    ece,
    log_loss,
    reliability,
    train_propensity,
)
from commercerank.ranking.train import Dataset


# --------------------------------------------------------------------------- calibration
def synthetic(n: int = 60_000, seed: int = 0):
    """True probability p; the model reports a distorted (over-confident) monotone score of it."""
    rng = np.random.default_rng(seed)
    p = rng.beta(0.6, 8, n)
    y = (rng.random(n) < p).astype(float)
    score = np.clip(p**0.5 * 1.6, 0, 1)  # monotone but badly calibrated (too high)
    return p, y, score


def test_isotonic_calibration_fixes_a_distorted_monotone_score():
    p, y, score = synthetic()
    half = len(y) // 2
    cal = Calibrator.fit(score[:half], y[:half])
    after = cal.transform(score[half:])
    assert ece(score[half:], y[half:]) > 5 * ece(after, y[half:])  # held-out half
    assert abs(after.mean() - y[half:].mean()) < 0.005
    assert brier(after, y[half:]) < brier(score[half:], y[half:])


def test_calibrator_is_monotone_clipped_and_serialises(tmp_path):
    _, y, score = synthetic(20_000, seed=1)
    cal = Calibrator.fit(score, y)
    grid = np.linspace(-1, 2, 200)
    out = cal.transform(grid)
    assert (
        (np.diff(out) >= -1e-12).all() and out.min() >= 0 and out.max() <= 1
    )  # monotone, in [0, 1], clipped outside the range
    cal.save(tmp_path / "c.json")
    again = Calibrator.load(tmp_path / "c.json")
    assert np.array_equal(again.transform(grid), out)


def test_numpy_interpolation_equals_sklearns_isotonic_transform():
    from sklearn.isotonic import IsotonicRegression

    _, y, score = synthetic(5_000, seed=2)
    iso = IsotonicRegression(out_of_bounds="clip", increasing=True, y_min=0.0, y_max=1.0).fit(score, y)
    cal = Calibrator.fit(score, y)
    grid = np.random.default_rng(3).uniform(-0.2, 1.2, 500)
    assert np.allclose(iso.predict(grid), cal.transform(grid), atol=1e-12)  # serving needs only numpy


def test_metrics_hand_computed():
    y = np.array([1, 0, 0, 0.0])
    p = np.array([0.5, 0.5, 0.0, 0.0])
    assert brier(p, y) == pytest.approx((0.25 + 0.25) / 4)
    assert log_loss(np.array([0.8, 0.2]), np.array([1.0, 0.0])) == pytest.approx(-np.log(0.8))
    assert brier_skill(np.full(4, 0.25), y) == pytest.approx(0.0)  # predicting the base rate has no skill
    assert brier_skill(y, y) == pytest.approx(1.0)
    r = reliability(np.array([0.1, 0.1, 0.9, 0.9]), np.array([0, 0, 1, 1.0]), bins=2)
    assert [x["observed_rate"] for x in r] == [0.0, 1.0] and ece(
        np.array([0.1, 0.1, 0.9, 0.9]), np.array([0, 0, 1, 1.0]), 2
    ) == pytest.approx(0.1)
    s = calibration_summary(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1.0]), bins=2)
    assert s["auc"] == pytest.approx(0.75) and s["n"] == 4


# --------------------------------------------------------------------------- the propensity model and the sampling correction
def make_dataset(n: int, keep_rate: float, seed: int) -> Dataset:
    """Positives at ~5% in the full population; negatives then kept with probability ``keep_rate``."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3)).astype(np.float32)
    logit = -3.6 + 1.5 * x[:, 0]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    keep = (y == 1) | (rng.random(n) < keep_rate)
    x, y = x[keep], y[keep]
    return Dataset(x, y, [1] * len(y), np.arange(len(y), dtype=np.int32), np.zeros(len(y), dtype=np.int32))


def test_weighting_restores_the_base_rate_after_negative_downsampling():
    feats = ["a", "b", "c"]
    truth = make_dataset(80_000, 1.0, seed=1)
    base_rate = truth.y.mean()
    sampled = make_dataset(80_000, 0.25, seed=1)
    assert sampled.y.mean() > 2 * base_rate  # the downsampled data over-represents positives
    small = dict(
        n_estimators=80, learning_rate=0.1, num_leaves=7, min_child_samples=50, n_jobs=1, early_stopping_rounds=20
    )
    fixed = train_propensity(sampled, None, feats, PropensityParams(negative_keep_rate=0.25, **small), log_every=1000)
    naive = train_propensity(sampled, None, feats, PropensityParams(negative_keep_rate=1.0, **small), log_every=1000)
    test = make_dataset(40_000, 1.0, seed=9)
    assert abs(fixed.predict(test.X).mean() - test.y.mean()) < 0.01  # corrected
    assert naive.predict(test.X).mean() > 2 * test.y.mean()  # uncorrected predictions are inflated about threefold
    with pytest.raises(ValueError):
        train_propensity(sampled, None, feats, PropensityParams(negative_keep_rate=0.0), log_every=1000)


# --------------------------------------------------------------------------- commercial value
def frames():
    scores = pl.DataFrame(
        {
            "customer_idx": [0, 0, 0, 1, 1],
            "article_idx": [10, 11, 12, 10, 12],
            "relevance_score": [3.0, 2.0, 1.0, 5.0, 4.0],
            "propensity": [0.30, 0.20, 0.10, 0.40, 0.30],
        }
    )
    business = pl.DataFrame(
        {
            "article_idx": [10, 11, 12],
            "unit_margin": [0.01, 0.05, 0.04],
            "estimated_margin_rate": [0.5, 0.6, 0.5],
            "selling_price": [0.02, 0.08, 0.06],
            "promotion_flag": [False, True, False],
            "inventory_status": ["in_stock", "low_stock", "out_of_stock"],
            "business_priority": [2, 4, 3],
        }
    )
    return scores, business


def test_expected_value_hand_computed_and_orderings_differ():
    scores, business = frames()
    df = scoring_frame(scores, business)
    ev = {(r["customer_idx"], r["article_idx"]): r["commercial_value"] for r in df.to_dicts()}
    assert (
        ev[(0, 10)] == pytest.approx(0.30 * 0.01)
        and ev[(0, 11)] == pytest.approx(0.20 * 0.05)
        and ev[(1, 12)] == pytest.approx(0.30 * 0.04)
    )
    assert expected_value(0.5, 0.2) == pytest.approx(0.1)
    rel, com = top_k(df, "relevance_score", 2), top_k(df, "commercial_value", 2)
    assert rel.filter(pl.col("customer_idx") == 0)["article_idx"].to_list() == [10, 11]  # most relevant first
    # customer 0 expected values: article 10 -> 0.003, 11 -> 0.010, 12 -> 0.004, so the margin-weighted order is 11, 12
    assert com.filter(pl.col("customer_idx") == 0)["article_idx"].to_list() == [11, 12]
    assert overlap(rel, com) == pytest.approx(
        (1 / 2 + 2 / 2) / 2
    )  # customer 0 shares {11}; customer 1 shares both articles


def test_top_k_breaks_ties_by_relevance_then_article():
    df = pl.DataFrame(
        {
            "customer_idx": [0, 0, 0],
            "article_idx": [5, 3, 4],
            "relevance_score": [1.0, 2.0, 2.0],
            "commercial_value": [0.1, 0.1, 0.1],
        }
    )
    assert top_k(df, "commercial_value", 3)["article_idx"].to_list() == [
        3,
        4,
        5,
    ]  # tie on value: higher relevance first, then lower id


def test_list_stats_and_missing_business_records():
    scores, business = frames()
    df = scoring_frame(scores, business)
    s = list_stats(top_k(df, "relevance_score", 2))
    assert (
        s["customers"] == 2
        and s["promotion_share"] == pytest.approx(1 / 4)
        and s["out_of_stock_share"] == pytest.approx(1 / 4)
    )
    assert s["expected_purchases_per_list"] == pytest.approx((0.3 + 0.2 + 0.4 + 0.3) / 2)
    with pytest.raises(ValueError):
        scoring_frame(scores, business.filter(pl.col("article_idx") != 12))
    with pytest.raises(ValueError):
        scoring_frame(scores.drop("propensity"), business)


def test_realized_metrics_use_actual_purchases_valued_with_the_synthetic_margin():
    scores, business = frames()
    scores = scores.with_columns(
        pl.Series("label", [1, 0, 0, 0, 1])
    )  # customer 0 bought article 10; customer 1 bought article 12
    s = list_stats(top_k(scoring_frame(scores, business), "relevance_score", 2))
    assert s["realized_hits_per_list"] == pytest.approx(2 / 2)  # two purchases over two lists
    assert s["realized_margin_per_list"] == pytest.approx((0.01 + 0.04) / 2)
    assert "realized_hits_per_list" not in list_stats(
        top_k(scoring_frame(scores.drop("label"), business), "relevance_score", 2)
    )
