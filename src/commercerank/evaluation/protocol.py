"""Evaluation protocol (P0-4): who is used to *select* and who is used to *report*, in code.

Every validation-week (w01) customer belongs to exactly one population, decided by the parity of ``customer_idx``:

    selection  even customer_idx   early stopping, hyper-parameter and model selection, calibrator fitting
    reporting  odd  customer_idx   every metric an experiment reports

``customer_idx`` is dense and ordered by the hashed ``customer_id`` (see ``data/preprocess.py``), so parity is
deterministic and unrelated to purchase behaviour ("customer-index parity, hash-ordered").

This is a retrospective governance control, NOT an untouched holdout: w01 was already used for early stopping on both
halves, for the margin weight, for the v1/v2 decision and for every published number before this protocol existed.
The split removes *future* leakage between selection and reporting; it cannot restore independence that was already
spent (docs/model-evaluation.md). The test week (w00) is spent and must never be used again.

No statistics live here beyond the pre-registered bootstrap settings (consumed by the P0-5 gate); the module only
decides membership and refuses forbidden combinations.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, model_validator

from commercerank.config import CONFIG_DIR

PROTOCOL_PATH = CONFIG_DIR / "evaluation.yaml"
Population = Literal["selection", "reporting"]
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


class ProtocolViolation(Exception):
    """An operation would break the evaluation protocol (for example, early stopping on the reporting population)."""


class RollingOrigin(BaseModel):
    enabled: bool = False
    weeks: list[str] = []
    note: str = ""


class Bootstrap(BaseModel):
    """Pre-registered settings for the P0-5 gate. NOT consumed by P0-4 code (``evaluation.stats.N_BOOT`` stays 1000)."""

    resamples_decision: int
    resamples_borderline_rerun: int
    seed: int
    ci_level: float
    borderline_mc_error_multiple: float


class ExpectedPopulation(BaseModel):
    customers: int
    digest: str


class Expected(BaseModel):
    """What the real w01 evaluation population must look like; a drift means the customer index changed."""

    source: str
    selection: ExpectedPopulation
    reporting: ExpectedPopulation


class Protocol(BaseModel):
    version: str
    governance: str
    fold: str
    selection_parity: int
    reporting_parity: int
    seeds: list[int]
    spent_folds: list[str]
    rolling_origin: RollingOrigin
    bootstrap: Bootstrap
    expected: Expected

    @model_validator(mode="after")
    def _check(self) -> Protocol:
        if {self.selection_parity, self.reporting_parity} != {0, 1}:
            raise ValueError("selection_parity and reporting_parity must be 0 and 1 in either order")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be a non-empty list of distinct integers")
        if not self.spent_folds:
            raise ValueError("spent_folds must list the spent test fold")
        if self.governance != "retrospective":
            raise ValueError("governance must be 'retrospective': the split is not an untouched holdout")
        return self

    # ------------------------------------------------------------------ membership
    def parity(self, population: Population) -> int:
        if population == "selection":
            return self.selection_parity
        if population == "reporting":
            return self.reporting_parity
        raise ValueError(f"unknown population {population!r}")

    def mask(self, customer_idx: np.ndarray, population: Population) -> np.ndarray:
        """Boolean mask of the customers that belong to ``population``."""
        idx = np.asarray(customer_idx)
        if idx.dtype.kind not in "iu":
            raise TypeError(f"customer_idx must be an integer array, got {idx.dtype}")
        if idx.size and idx.min() < 0:
            raise ValueError("customer_idx must be non-negative")
        return (idx % 2) == self.parity(population)

    def population_of(self, customer_idx: int) -> Population:
        return "selection" if int(customer_idx) % 2 == self.selection_parity else "reporting"

    def sql(self, population: Population, column: str = "customer_idx") -> str:
        """SQL predicate selecting ``population`` (``column`` must be a plain identifier)."""
        if not _IDENT.match(column):
            raise ValueError(f"not a plain column name: {column!r}")
        return f"({column} % 2 = {self.parity(population)})"

    # ------------------------------------------------------------------ guards
    def assert_selection_only(self, customer_idx: np.ndarray, purpose: str = "early stopping") -> None:
        """Raise if any reporting-population customer is about to be used for model selection."""
        n_bad = int(self.mask(customer_idx, "reporting").sum())
        if n_bad:
            raise ProtocolViolation(
                f"{purpose} received {n_bad:,} rows of the reporting population; only the selection population "
                f"(customer_idx parity {self.selection_parity}) may be used for it"
            )

    def assert_fold_allowed(self, name: str, role: str | None = None, allow_spent: bool = False) -> None:
        """Raise for the spent test week (and any fold with role 'test') unless the caller says it is historical."""
        if allow_spent:
            return
        if name in self.spent_folds or role == "test":
            raise ProtocolViolation(
                f"fold {name!r} is the spent test week: it was scored once on a 25% sample and must not be used "
                "for tuning, selection, scoring or evaluation again"
            )

    # ------------------------------------------------------------------ reproducibility
    def check_expected(self, customer_idx: np.ndarray) -> dict[str, dict[str, Any]]:
        """Compare the real evaluation population with ``expected`` and raise on any difference."""
        idx = np.asarray(customer_idx)
        found = {
            p: {"customers": int(self.mask(idx, p).sum()), "digest": population_digest(idx[self.mask(idx, p)])}
            for p in ("selection", "reporting")
        }
        for p in ("selection", "reporting"):
            want: ExpectedPopulation = getattr(self.expected, p)
            if found[p]["customers"] != want.customers or found[p]["digest"] != want.digest:
                raise ProtocolViolation(
                    f"{p} population differs from the registered one: found {found[p]}, expected "
                    f"{want.model_dump()} (the customer index changed)"
                )
        return found


def population_digest(customer_idx: np.ndarray) -> str:
    """Order-independent fingerprint of a set of customer indices (16 hex characters)."""
    ids = np.unique(np.asarray(customer_idx, dtype="<i8"))
    return hashlib.sha256(ids.tobytes()).hexdigest()[:16]


def load_protocol(path: Path = PROTOCOL_PATH) -> Protocol:
    with path.open() as f:
        return Protocol(**yaml.safe_load(f)["protocol"])
