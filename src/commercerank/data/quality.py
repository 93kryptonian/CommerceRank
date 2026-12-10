"""Declarative, SQL-based data quality checks (rules live in configs/quality.yaml).

Each rule produces ``failing`` and ``total`` counts; status is derived from the ratio
against ``warn_above`` / ``fail_above``. Only aggregates are produced — never row-level IDs.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Literal

import duckdb
import yaml
from pydantic import BaseModel, model_validator

from commercerank.config import CONFIG_DIR

Status = Literal["pass", "warn", "fail", "info"]
Table = Literal["transactions", "customers", "articles"]


_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")


def bind(sql: str, bindings: dict[str, str]) -> str:
    """Substitute ``{name}`` placeholders; leaves regex quantifiers like ``{64}`` untouched."""

    def repl(m: re.Match[str]) -> str:
        if m.group(1) not in bindings:
            raise KeyError(f"Unbound placeholder {{{m.group(1)}}}")
        return bindings[m.group(1)]

    return _PLACEHOLDER.sub(repl, sql)


class Rule(BaseModel):
    id: str
    table: Table
    dimension: str
    description: str
    failing: str | None = None  # aggregate expression over {table}
    query: str | None = None  # full query returning (failing, total)
    warn_above: float | None = None
    fail_above: float | None = None
    severity: Literal["error", "info"] = "error"
    action: str | None = None  # agreed handling policy, consumed by Day 4 preprocessing

    @model_validator(mode="after")
    def _one_of(self) -> Rule:
        if (self.failing is None) == (self.query is None):
            raise ValueError(f"{self.id}: exactly one of 'failing' or 'query' is required")
        return self

    def sql(self, bindings: dict[str, str]) -> str:
        if self.query is not None:
            return bind(self.query, bindings)
        expr = bind(self.failing, bindings)
        return f"SELECT {expr} AS failing, count(*) AS total FROM {bindings[self.table]}"


class CheckResult(BaseModel):
    id: str
    table: str
    dimension: str
    description: str
    severity: str
    status: Status
    failing: int
    total: int
    ratio: float
    warn_above: float | None
    fail_above: float | None
    elapsed_s: float
    action: str | None = None


class QualityConfig(BaseModel):
    expectations: dict[str, str] = {}
    rules: list[Rule]


def load_quality_config(path: Path = CONFIG_DIR / "quality.yaml") -> QualityConfig:
    with path.open() as f:
        cfg = QualityConfig(**yaml.safe_load(f))
    ids = [r.id for r in cfg.rules]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate rule ids: {sorted(dupes)}")
    return cfg


def classify(rule: Rule, ratio: float) -> Status:
    if rule.fail_above is not None and ratio > rule.fail_above and rule.severity != "info":
        return "fail"
    if rule.warn_above is not None and ratio > rule.warn_above:
        return "warn"
    return "info" if rule.severity == "info" else "pass"


def run_checks(
    con: duckdb.DuckDBPyConnection,
    cfg: QualityConfig,
    views: dict[str, str],
) -> list[CheckResult]:
    bindings = {**cfg.expectations, **views}
    results: list[CheckResult] = []
    for rule in cfg.rules:
        t0 = time.time()
        failing, total = con.execute(rule.sql(bindings)).fetchone()
        failing, total = int(failing or 0), int(total or 0)
        ratio = failing / total if total else 0.0
        results.append(
            CheckResult(
                id=rule.id,
                table=rule.table,
                dimension=rule.dimension,
                description=" ".join(rule.description.split()),
                severity=rule.severity,
                status=classify(rule, ratio),
                failing=failing,
                total=total,
                ratio=ratio,
                warn_above=rule.warn_above,
                fail_above=rule.fail_above,
                elapsed_s=round(time.time() - t0, 2),
                action=rule.action,
            )
        )
    return results


def summarize(results: list[CheckResult]) -> dict[str, int]:
    out = {"pass": 0, "warn": 0, "fail": 0, "info": 0}
    for r in results:
        out[r.status] += 1
    out["total"] = len(results)
    return out
