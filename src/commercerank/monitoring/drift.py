"""Population stability index (PSI) drift checks between a reference sample and a current sample.

Convention (industry rule of thumb, not a statistical test): PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
Bin edges come from the reference only, so the current sample can never move its own yardstick. Missing values form
their own bin, so a feature that starts arriving empty is flagged.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-4
MODERATE, MAJOR = 0.1, 0.25


def severity(value: float) -> str:
    return "major" if value > MAJOR else "moderate" if value > MODERATE else "stable"


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI of a numeric feature; NaN is its own bin; low-cardinality features use their distinct values."""
    ref, cur = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    ref_nan, cur_nan = np.isnan(ref), np.isnan(cur)
    ref_v, cur_v = ref[~ref_nan], cur[~cur_nan]
    if len(ref_v) == 0:
        return 0.0 if len(cur_v) == 0 and ref_nan.mean() == cur_nan.mean() else float("inf")
    values = np.unique(ref_v)
    if len(values) <= bins:  # discrete: one bin per reference value, plus "unseen"
        edges = np.concatenate([[-np.inf], (values[:-1] + values[1:]) / 2, [np.inf]])
    else:
        edges = np.unique(np.quantile(ref_v, np.linspace(0, 1, bins + 1)[1:-1]))
        edges = np.concatenate([[-np.inf], edges, [np.inf]])
    p = np.histogram(ref_v, edges)[0].astype(float)
    q = np.histogram(cur_v, edges)[0].astype(float)
    p = np.append(p, ref_nan.sum()) / len(ref)
    q = np.append(q, cur_nan.sum()) / len(cur)
    p, q = np.maximum(p, EPS), np.maximum(q, EPS)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_table(reference: dict[str, np.ndarray], current: dict[str, np.ndarray]) -> list[dict]:
    """PSI per shared feature, largest first."""
    rows = [{"feature": f, "psi": psi(reference[f], current[f])} for f in reference if f in current]
    for r in rows:
        r["severity"] = severity(r["psi"])
    return sorted(rows, key=lambda r: -r["psi"])
