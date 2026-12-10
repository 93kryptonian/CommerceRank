"""Purchase-propensity model and probability calibration.

Why a separate model: a calibrated LambdaMART score is a monotone transform of the relevance score, so it can never
re-order a customer's candidates. The propensity model is a binary classifier (log-loss objective) trained on the same
rows, so its ordering is genuinely different and its output is a probability-like quantity.

What the probability means (be explicit when reporting it): candidate lists exist for customers who bought something in
the target window, so P(bought | candidate) is conditional on "this customer buys at least one article that week". It is
a *relative propensity* across articles, not an unconditional purchase probability. Training negatives are downsampled;
``negative_keep_rate`` re-weights them (weight 1 / keep rate) so predictions are on the true candidate base rate.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from commercerank.evaluation.protocol import load_protocol
from commercerank.ranking.dataset import CATEGORICAL
from commercerank.ranking.train import Dataset


@dataclass(frozen=True)
class PropensityParams:
    n_estimators: int = 600
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 100
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 50
    seed: int = 42
    n_jobs: int = 8
    negative_keep_rate: float = (
        1.0  # fraction of negatives kept when the training data was built (re-weighted by 1/rate)
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def train_propensity(
    train: Dataset, valid: Dataset | None, features: list[str], p: PropensityParams, log_every: int = 50
) -> lgb.Booster:
    if not 0 < p.negative_keep_rate <= 1:
        raise ValueError("negative_keep_rate must be in (0, 1]")
    if valid is not None:  # evaluation protocol (P0-4): early stopping may only see the selection population
        load_protocol().assert_selection_only(valid.customer_idx, "propensity early stopping")
    cat_idx = [features.index(c) for c in CATEGORICAL if c in features]
    weights = np.where(train.y == 1, 1.0, 1.0 / p.negative_keep_rate).astype(np.float32)
    dtrain = lgb.Dataset(
        train.X,
        label=(train.y > 0).astype(np.int8),
        weight=weights,
        feature_name=features,
        categorical_feature=cat_idx or "auto",
        free_raw_data=False,
    )
    params = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": p.learning_rate, "num_leaves": p.num_leaves,
        "min_data_in_leaf": p.min_child_samples, "bagging_fraction": p.subsample, "bagging_freq": 1, "feature_fraction": p.colsample_bytree,
        "lambda_l2": p.reg_lambda, "seed": p.seed, "num_threads": p.n_jobs, "deterministic": True, "force_row_wise": True, "verbose": -1,
    }  # fmt: skip
    sets, names, callbacks = [dtrain], ["train"], [lgb.log_evaluation(log_every)]
    if valid is not None:
        sets.append(lgb.Dataset(valid.X, label=(valid.y > 0).astype(np.int8), reference=dtrain, free_raw_data=False))
        names.append("valid")
        callbacks.append(lgb.early_stopping(p.early_stopping_rounds, first_metric_only=True, verbose=True))
    return lgb.train(
        params, dtrain, num_boost_round=p.n_estimators, valid_sets=sets, valid_names=names, callbacks=callbacks
    )


# --------------------------------------------------------------------------- calibration
@dataclass
class Calibrator:
    """Monotone (isotonic) map from a score to a probability, stored as thresholds so it needs only numpy at serving time."""

    x: np.ndarray
    y: np.ndarray

    @classmethod
    def fit(cls, scores: np.ndarray, labels: np.ndarray, max_points: int = 2000) -> Calibrator:
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(out_of_bounds="clip", increasing=True, y_min=0.0, y_max=1.0).fit(
            np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.float64)
        )
        x, y = np.asarray(iso.X_thresholds_, dtype=np.float64), np.asarray(iso.y_thresholds_, dtype=np.float64)
        if (
            len(x) > max_points
        ):  # millions of breakpoints are useless at serving time: keep an evenly spaced subset (monotone is preserved)
            keep = np.unique(np.concatenate([[0, len(x) - 1], np.linspace(0, len(x) - 1, max_points).astype(int)]))
            x, y = x[keep], y[keep]
        return cls(x, y)

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(scores, dtype=np.float64), self.x, self.y)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"x": self.x.tolist(), "y": self.y.tolist()}))

    @classmethod
    def load(cls, path: Path) -> Calibrator:
        d = json.loads(path.read_text())
        return cls(np.asarray(d["x"]), np.asarray(d["y"]))


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Equal-count bins of predicted probability: mean prediction vs observed rate."""
    order = np.argsort(p, kind="stable")
    rows = []
    for chunk in np.array_split(order, bins):
        if len(chunk):
            rows.append(
                {
                    "n": int(len(chunk)),
                    "mean_predicted": float(p[chunk].mean()),
                    "observed_rate": float(y[chunk].mean()),
                }
            )
    return rows


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins."""
    n = len(p)
    return float(sum(r["n"] / n * abs(r["mean_predicted"] - r["observed_rate"]) for r in reliability(p, y, bins)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    q = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def brier_skill(p: np.ndarray, y: np.ndarray) -> float:
    """1 - Brier / Brier of always predicting the base rate (0 = no better than the base rate, 1 = perfect)."""
    base = brier(np.full(len(y), float(np.mean(y))), y)
    return 1.0 - brier(p, y) / base if base > 0 else 0.0


def calibration_summary(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    return {
        "n": int(len(y)), "base_rate": float(np.mean(y)), "mean_predicted": float(np.mean(p)), "ece": ece(p, y, bins), "brier": brier(p, y),
        "brier_skill": brier_skill(p, y), "log_loss": log_loss(p, y), "auc": float(roc_auc_score(y, p)), "reliability": reliability(p, y, bins),
    }  # fmt: skip
