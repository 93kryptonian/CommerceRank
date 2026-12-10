"""Leakage-safe temporal folds.

A :class:`Fold` simulates making recommendations at the end of ``cutoff`` (inclusive):

    history  : t_dat <= cutoff                       -> features, candidates, model fitting
    target   : cutoff < t_dat <= cutoff + window     -> labels only

Downstream code must read history exclusively through :func:`register_fold_views`, which exposes
``hist_interactions`` / ``hist_transactions`` already filtered to the cutoff. Labels are exposed as
``fold_labels`` only when explicitly requested.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import duckdb
import yaml
from pydantic import BaseModel

from commercerank.config import CONFIG_DIR
from commercerank.evaluation.protocol import Population, load_protocol

Role = Literal["train", "validation", "test"]


# --------------------------------------------------------------------------- config
class FoldSpec(BaseModel):
    target_week: int
    role: Role


class SegmentSpec(BaseModel):
    active_days: int = 28
    recent_days: int = 84


class SplitConfig(BaseModel):
    reference_date: str = "auto"
    target_window_days: int = 7
    folds: list[FoldSpec]
    segments: SegmentSpec = SegmentSpec()


def load_split_config(path: Path = CONFIG_DIR / "evaluation.yaml") -> SplitConfig:
    with path.open() as f:
        return SplitConfig(**yaml.safe_load(f)["split"])


# --------------------------------------------------------------------------- folds
@dataclass(frozen=True)
class Fold:
    name: str
    role: Role
    target_week: int
    cutoff: date  # last observable day (inclusive)
    target_start: date  # cutoff + 1
    target_end: date  # inclusive

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {k: (v.isoformat() if isinstance(v, date) else v) for k, v in d.items()}


def make_folds(reference_date: date, cfg: SplitConfig) -> list[Fold]:
    """Build folds whose target windows tile backwards from ``reference_date`` (inclusive)."""
    w = cfg.target_window_days
    folds = []
    for spec in cfg.folds:
        target_end = reference_date - timedelta(days=w * spec.target_week)
        target_start = target_end - timedelta(days=w - 1)
        folds.append(
            Fold(
                name=f"w{spec.target_week:02d}_{spec.role}",
                role=spec.role,
                target_week=spec.target_week,
                cutoff=target_start - timedelta(days=1),
                target_start=target_start,
                target_end=target_end,
            )
        )
    validate_folds(folds)
    return sorted(folds, key=lambda f: f.cutoff)


def validate_folds(folds: list[Fold]) -> None:
    """Structural leakage guards: disjoint windows and train < validation < test in time."""
    names = [f.name for f in folds]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate folds: {names}")
    ordered = sorted(folds, key=lambda f: f.target_start)
    for a, b in zip(ordered, ordered[1:], strict=False):
        if a.target_end >= b.target_start:
            raise ValueError(f"Overlapping target windows: {a.name} and {b.name}")
    for f in folds:
        if not (f.cutoff < f.target_start <= f.target_end):
            raise ValueError(f"Invalid window in {f.name}")

    def last_end(role: Role) -> date | None:
        ends = [f.target_end for f in folds if f.role == role]
        return max(ends) if ends else None

    def first_start(role: Role) -> date | None:
        starts = [f.target_start for f in folds if f.role == role]
        return min(starts) if starts else None

    for earlier, later in (("train", "validation"), ("validation", "test"), ("train", "test")):
        e, s = last_end(earlier), first_start(later)
        if e is not None and s is not None and e >= s:
            raise ValueError(f"All {earlier} targets must end before {later} targets start ({e} >= {s})")


def resolve_reference_date(con: duckdb.DuckDBPyConnection, cfg: SplitConfig, view: str = "interactions") -> date:
    if cfg.reference_date != "auto":
        return date.fromisoformat(cfg.reference_date)
    return con.execute(f"SELECT max(t_dat) FROM {view}").fetchall()[0][0]


# --------------------------------------------------------------------------- views
def register_history_views(con: duckdb.DuckDBPyConnection, cutoff: date) -> None:
    """Create ``hist_interactions`` / ``hist_transactions`` containing only rows with ``t_dat <= cutoff``."""
    c = f"DATE '{cutoff.isoformat()}'"
    con.execute(f"CREATE OR REPLACE VIEW hist_interactions AS SELECT * FROM interactions WHERE t_dat <= {c}")
    con.execute(f"CREATE OR REPLACE VIEW hist_transactions AS SELECT * FROM transactions WHERE t_dat <= {c}")


def register_fold_views(con: duckdb.DuckDBPyConnection, fold: Fold, with_labels: bool = False) -> None:
    """Expose only what is observable at ``fold.cutoff``.

    Requires processed views ``interactions`` and ``transactions``. Creates:
      hist_interactions, hist_transactions  (t_dat <= cutoff)
      fold_labels                           (only if ``with_labels``)
    """
    register_history_views(con, fold.cutoff)
    if with_labels:
        con.execute(f"CREATE OR REPLACE VIEW fold_labels AS {labels_sql(fold)}")
    else:
        con.execute("DROP VIEW IF EXISTS fold_labels")


def assert_no_future(con: duckdb.DuckDBPyConnection, view: str, cutoff: date, date_col: str = "t_dat") -> None:
    """Raise if ``view`` contains any row after ``cutoff``. Cheap guard for feature/candidate tables."""
    n = con.execute(f"SELECT count(*) FROM {view} WHERE {date_col} > DATE '{cutoff.isoformat()}'").fetchall()[0][0]
    if n:
        raise AssertionError(f"Leakage: {view} has {n} rows after cutoff {cutoff}")


# --------------------------------------------------------------------------- labels
def labels_sql(fold: Fold) -> str:
    """Ground truth: distinct articles each customer bought in the target window."""
    return f"""
        SELECT customer_idx, article_idx,
               sum(quantity)::INTEGER AS quantity,
               min(t_dat)             AS first_purchase_date
        FROM interactions
        WHERE t_dat BETWEEN DATE '{fold.target_start.isoformat()}' AND DATE '{fold.target_end.isoformat()}'
        GROUP BY 1, 2
    """


def target_customers_sql(fold: Fold, seg: SegmentSpec) -> str:
    """Evaluation population = customers with >= 1 purchase in the target window, with a history
    segment computed from data <= cutoff only."""
    c = f"DATE '{fold.cutoff.isoformat()}'"
    return f"""
        WITH lab AS ({labels_sql(fold)}),
             tgt AS (SELECT customer_idx, count(*) AS n_target_articles, sum(quantity) AS n_target_items
                     FROM lab GROUP BY 1),
             hist AS (SELECT customer_idx, max(t_dat) AS last_purchase, count(DISTINCT t_dat) AS baskets,
                             sum(quantity) AS items
                      FROM interactions WHERE t_dat <= {c} GROUP BY 1)
        SELECT tgt.customer_idx,
               tgt.n_target_articles,
               tgt.n_target_items,
               coalesce(hist.baskets, 0)                   AS hist_baskets,
               coalesce(hist.items, 0)                     AS hist_items,
               {c} - hist.last_purchase                    AS days_since_last_purchase,
               CASE WHEN hist.customer_idx IS NULL                              THEN 'cold_start'
                    WHEN {c} - hist.last_purchase < {seg.active_days}           THEN 'active'
                    WHEN {c} - hist.last_purchase < {seg.recent_days}           THEN 'recent'
                    ELSE 'lapsed' END                       AS history_segment
        FROM tgt LEFT JOIN hist USING (customer_idx)
    """


def _lit(p: Path) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def materialize_fold(
    con: duckdb.DuckDBPyConnection, fold: Fold, seg: SegmentSpec, out_dir: Path, compression: str = "zstd"
) -> dict[str, Any]:
    """Write ``labels.parquet``, ``target_customers.parquet`` and ``fold.json`` for one fold."""
    d = out_dir / fold.name
    d.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY ({labels_sql(fold)}) TO {_lit(d / 'labels.parquet')} (FORMAT parquet, COMPRESSION {compression})"
    )
    con.execute(
        f"COPY ({target_customers_sql(fold, seg)}) TO {_lit(d / 'target_customers.parquet')} "
        f"(FORMAT parquet, COMPRESSION {compression})"
    )
    stats = fold_stats(con, fold, d)
    (d / "fold.json").write_text(json.dumps({**fold.to_dict(), "stats": stats}, indent=2, default=str))
    return stats


def fold_stats(con: duckdb.DuckDBPyConnection, fold: Fold, d: Path) -> dict[str, Any]:
    lab, tc = _lit(d / "labels.parquet"), _lit(d / "target_customers.parquet")
    c = f"DATE '{fold.cutoff.isoformat()}'"
    row = con.execute(
        f"""
        SELECT
          (SELECT count(*) FROM read_parquet({tc}))                                  AS target_customers,
          (SELECT count(*) FROM read_parquet({lab}))                                 AS label_pairs,
          (SELECT count(DISTINCT article_idx) FROM read_parquet({lab}))              AS target_articles,
          (SELECT avg(n_target_articles) FROM read_parquet({tc}))                    AS mean_articles_per_customer,
          (SELECT median(n_target_articles) FROM read_parquet({tc}))                 AS median_articles_per_customer,
          (SELECT avg((n_target_articles > 12)::INT) FROM read_parquet({tc}))        AS share_customers_over_12,
          (SELECT count(*) FROM read_parquet({lab}) l ANTI JOIN
             (SELECT DISTINCT article_idx FROM interactions WHERE t_dat <= {c}) h USING (article_idx))
                                                                                     AS label_pairs_unseen_article,
          (SELECT count(*) FROM read_parquet({lab}) l
             SEMI JOIN (SELECT DISTINCT customer_idx, article_idx FROM interactions WHERE t_dat <= {c}) h
             USING (customer_idx, article_idx))                                      AS label_pairs_repurchase
        """
    ).fetchall()[0]
    keys = [
        "target_customers",
        "label_pairs",
        "target_articles",
        "mean_articles_per_customer",
        "median_articles_per_customer",
        "share_customers_over_12",
        "label_pairs_unseen_article",
        "label_pairs_repurchase",
    ]
    stats = {k: (float(v) if isinstance(v, float) else v) for k, v in zip(keys, row, strict=True)}
    seg = con.execute(
        f"""SELECT history_segment, count(*) AS n, count(*) / sum(count(*)) OVER () AS share
            FROM read_parquet({tc}) GROUP BY 1 ORDER BY 1"""
    ).fetchall()
    stats["segments"] = {s: {"customers": n, "share": round(sh, 6)} for s, n, sh in seg}
    stats["share_label_pairs_unseen_article"] = stats["label_pairs_unseen_article"] / stats["label_pairs"]
    stats["share_label_pairs_repurchase"] = stats["label_pairs_repurchase"] / stats["label_pairs"]
    return stats


def load_fold(splits_dir: Path, name: str) -> Fold:
    d = json.loads((splits_dir / name / "fold.json").read_text())
    return Fold(
        name=d["name"],
        role=d["role"],
        target_week=d["target_week"],
        cutoff=date.fromisoformat(d["cutoff"]),
        target_start=date.fromisoformat(d["target_start"]),
        target_end=date.fromisoformat(d["target_end"]),
    )


def register_fold_eval_views(
    con: duckdb.DuckDBPyConnection,
    splits_dir: Path,
    fold: Fold,
    population: Population | None = None,
    allow_spent: bool = False,
) -> None:
    """Expose ``fold_labels`` / ``fold_targets`` from the materialised fold, plus the cutoff-filtered history views.

    Call only in evaluation code: it makes the target-window labels visible.

    ``population`` ("selection" or "reporting") restricts ``fold_targets`` and ``fold_labels`` to that
    evaluation-protocol population (customer_idx parity; see ``evaluation/protocol.py``), so every metric computed
    from them is conditional on it. Experiments report on "reporting". The spent test week is refused unless
    ``allow_spent`` (historical use only).
    """
    protocol = load_protocol()
    protocol.assert_fold_allowed(fold.name, fold.role, allow_spent)
    register_fold_views(con, fold)
    d = splits_dir / fold.name
    keep = f" WHERE {protocol.sql(population)}" if population else ""
    con.execute(f"CREATE OR REPLACE VIEW fold_labels AS SELECT * FROM read_parquet({_lit(d / 'labels.parquet')}){keep}")
    targets = _lit(d / "target_customers.parquet")
    con.execute(f"CREATE OR REPLACE VIEW fold_targets AS SELECT * FROM read_parquet({targets}){keep}")
