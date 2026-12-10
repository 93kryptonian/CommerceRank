from __future__ import annotations

import numpy as np
import pytest

from commercerank.evaluation.stats import bootstrap_mean_ci, paired_bootstrap


def test_ci_brackets_mean_and_shrinks_with_n():
    rng = np.random.default_rng(1)
    small, large = rng.binomial(1, 0.3, 200), rng.binomial(1, 0.3, 20_000)
    m1, lo1, hi1 = bootstrap_mean_ci(small)
    m2, lo2, hi2 = bootstrap_mean_ci(large)
    assert lo1 < m1 < hi1 and lo2 < m2 < hi2
    assert (hi2 - lo2) < (hi1 - lo1) / 5
    assert abs(m2 - 0.3) < 0.02


def test_ci_coverage_is_near_nominal():
    rng = np.random.default_rng(7)
    hits = 0
    for s in range(100):
        x = rng.normal(5.0, 2.0, 300)
        _, lo, hi = bootstrap_mean_ci(x, n_boot=300, seed=s)
        hits += lo <= 5.0 <= hi
    assert 88 <= hits <= 100  # nominal 95%


def test_deterministic_given_seed():
    x = np.random.default_rng(0).random(500)
    assert bootstrap_mean_ci(x, seed=3) == bootstrap_mean_ci(x, seed=3)
    assert bootstrap_mean_ci(x, seed=3) != bootstrap_mean_ci(x, seed=4)


def test_paired_identical_models_have_no_difference():
    x = np.random.default_rng(0).random(1000)
    r = paired_bootstrap(x, x.copy())
    assert (r["mean_diff"], r["ci_low"], r["ci_high"]) == (0.0, 0.0, 0.0)
    assert not r["significant"]


def test_paired_detects_real_gap_and_ignores_noise():
    rng = np.random.default_rng(2)
    base = rng.random(5000)
    better = base + 0.05 + rng.normal(0, 0.02, 5000)
    r = paired_bootstrap(better, base)
    assert r["significant"] and r["ci_low"] > 0 and r["p_not_better"] == 0.0
    assert r["relative_lift"] == pytest.approx(0.05 / base.mean(), rel=0.1)
    noisy = base + rng.normal(0, 0.3, 5000)  # zero-mean noise
    assert not paired_bootstrap(noisy, base)["significant"]


def test_paired_pairing_gives_tighter_ci_than_unpaired_difference():
    rng = np.random.default_rng(5)
    base = rng.random(3000) * 10  # large customer-to-customer variation
    other = base + 0.2  # constant uplift
    paired = paired_bootstrap(other, base)
    _, lo_a, hi_a = bootstrap_mean_ci(other)
    assert (paired["ci_high"] - paired["ci_low"]) < (hi_a - lo_a) / 10


def test_misaligned_arrays_rejected():
    with pytest.raises(ValueError):
        paired_bootstrap(np.zeros(3), np.zeros(4))
