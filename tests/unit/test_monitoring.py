"""Drift (PSI) and alert rules: no-drift, shift detection, missing-value detection, thresholds, exposition format."""

import numpy as np

from commercerank.monitoring.alerts import evaluate, prometheus_text
from commercerank.monitoring.drift import drift_table, psi, severity


def _snap(**kw):
    base = {"model_version": "m", "request_count": 100, "error_count": 0, "error_rate": 0.0,
            "latency_ms": {"p50": 1.0, "p95": 2.0, "p99": 3.0, "window": 100}, "recommendation_requests": 100,
            "fallback_rate": 0.05, "empty_recommendation_rate": 0.0, "requests_by_endpoint": {"/health": 3}}  # fmt: skip
    return {**base, **kw}


def test_psi_near_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=20000), rng.normal(size=20000)
    assert psi(a, b) < 0.02
    assert psi(a, b + 1.0) > 0.25
    assert psi(a, a) == 0.0


def test_psi_flags_a_feature_that_starts_arriving_empty():
    rng = np.random.default_rng(1)
    a = rng.normal(size=5000)
    b = a.copy()
    b[:2500] = np.nan
    assert severity(psi(a, b)) == "major"


def test_psi_discrete_feature_and_unseen_value():
    ref = np.array([0, 1] * 500)
    assert psi(ref, ref) == 0.0
    assert psi(ref, np.full(1000, 7.0)) > 0.25  # a value never seen in the reference


def test_psi_is_invariant_to_sample_size_order_of_rows():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=4000), rng.normal(0.3, 1, size=4000)
    assert psi(a, b) == psi(a[::-1].copy(), b[::-1].copy())


def test_drift_table_sorted_and_labelled():
    rng = np.random.default_rng(3)
    ref = {"x": rng.normal(size=5000), "y": rng.normal(size=5000)}
    cur = {"x": rng.normal(size=5000), "y": rng.normal(2, 1, size=5000)}
    rows = drift_table(ref, cur)
    assert [r["feature"] for r in rows] == ["y", "x"]
    assert rows[0]["severity"] == "major" and rows[1]["severity"] == "stable"


def test_alerts_quiet_when_healthy_and_fire_when_not():
    assert evaluate(_snap()) == []
    fired = {a["alert"] for a in evaluate(_snap(error_rate=0.05, fallback_rate=0.9, empty_recommendation_rate=0.01,
                                                latency_ms={"p50": 1, "p95": 500, "p99": 600, "window": 100}))}  # fmt: skip
    assert fired == {"high_latency_p95", "high_error_rate", "high_fallback_rate", "empty_recommendations"}


def test_alerts_ignore_noisy_low_traffic():
    assert evaluate(_snap(request_count=3, error_rate=1.0, recommendation_requests=3, fallback_rate=1.0)) == []


def test_prometheus_text_has_expected_series():
    text = prometheus_text(_snap())
    assert 'commercerank_latency_ms{quantile="0.95"} 2.0' in text
    assert "commercerank_requests_total 100" in text and text.endswith("\n")
