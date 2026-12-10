"""Uncertainty for offline metrics: bootstrap over customers (the unit of evaluation).

Per-customer metric values (AP, recall, NDCG) are resampled with replacement; the paired variant resamples the
*same* customers for two models, so the CI of the difference reflects the model gap rather than customer mix.
"""

from __future__ import annotations

import numpy as np

N_BOOT = 1000


def _indices(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(0, n, size=n)


def bootstrap_mean_ci(
    x: np.ndarray, n_boot: int = N_BOOT, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean, lo, hi) with a percentile bootstrap interval."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.fromiter((x[_indices(rng, x.size)].mean() for _ in range(n_boot)), dtype=float, count=n_boot)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, alpha: float = 0.05, seed: int = 0
) -> dict[str, float]:
    """Compare model ``a`` against baseline ``b`` on the same customers (arrays aligned by customer).

    Returns the mean difference (a - b), its CI, the relative lift, and ``p_not_better`` = share of resamples where
    a is not better than b (a one-sided bootstrap p-value).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired arrays must be aligned (same customers, same order)")
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = _indices(rng, a.size)
        diffs[i] = a[idx].mean() - b[idx].mean()
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    mean_diff = float(a.mean() - b.mean())
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": mean_diff,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "relative_lift": mean_diff / float(b.mean()) if b.mean() else float("nan"),
        "p_not_better": float((diffs <= 0).mean()),
        "significant": bool(lo > 0 or hi < 0),
    }
