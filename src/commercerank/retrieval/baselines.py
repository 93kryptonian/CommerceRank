"""Popularity baselines as SQL recommenders.

Every baseline reads only ``hist_interactions`` (t_dat <= fold cutoff), ``articles`` and ``fold_targets``
(the customer list; no label information) and writes TEMP TABLE ``recs(customer_idx, article_idx, rank)``.

Families
    global_all   all-time sales in history
    recent       sales in the last ``window_days``
    decay        exponentially time-decayed sales (``half_life`` days)
    category     per-customer product-type mix x type-level recent popularity:
                     score(a | c) = P(type(a) | c) * P(a | type(a)),  filled with decayed global popularity
    repurchase   the customer's own past articles ranked by decayed quantity, filled with decayed popularity

Interaction weight = min(quantity, cap): repeated identical rows are capped so bulk buyers don't dominate.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import duckdb

from commercerank.evaluation.split import Fold

LN2 = math.log(2)
FILL_FACTOR = 2  # fill list = FILL_FACTOR * k, enough to complete any list after de-duplication


@dataclass(frozen=True)
class BaselineSpec:
    family: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        if not self.params:
            return self.family
        return f"{self.family}[" + ",".join(f"{k}={v}" for k, v in self.params.items()) + "]"


def _skey(expr: str) -> str:
    """Tie-stable ordering key for a positive float score.

    Parallel float summation can differ in the last bits for mathematically equal scores, which would make
    ``ORDER BY score, article_idx`` break ties by noise. Rounding ``ln(score)`` makes equal scores (within ~1e-9
    relative) compare equal, so the deterministic ``article_idx`` tie-break applies. Relative, so tiny decayed scores
    (e.g. 1e-30) are still distinguished.
    """
    return f"round(ln({expr}), 9)"


def _weight(fold: Fold, half_life: float | None) -> str:
    if half_life is None:
        return "1.0"
    return f"exp(-{LN2} * (DATE '{fold.cutoff}' - t_dat) / {float(half_life)})"


def _window(fold: Fold, window_days: int | None) -> str:
    return "TRUE" if window_days is None else f"(DATE '{fold.cutoff}' - t_dat) < {int(window_days)}"


def popularity_table(
    con: duckdb.DuckDBPyConnection,
    fold: Fold,
    name: str,
    limit: int,
    window_days: int | None = None,
    half_life: float | None = None,
    cap: int = 10,
) -> None:
    """TEMP TABLE ``name(article_idx, score, rank)``: top-``limit`` articles by (decayed) capped sales."""
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {name} AS
        SELECT article_idx, sum(least(quantity, {cap}) * {_weight(fold, half_life)}) AS score,
               row_number() OVER (ORDER BY {_skey(f"sum(least(quantity, {cap}) * {_weight(fold, half_life)})")} DESC,
                                  article_idx) AS rank
        FROM hist_interactions WHERE {_window(fold, window_days)}
        GROUP BY 1 QUALIFY rank <= {int(limit)}
        """
    )


def _finalize(
    con: duckdb.DuckDBPyConnection,
    fold: Fold,
    cands: str | None,
    fill: str,
    k: int,
    cap: int = 10,
    extra: str | None = None,
) -> None:
    """Personal candidates -> optional per-customer ``extra`` source -> popularity fill -> all-time pad.

    ``extra`` is a table ``(customer_idx, article_idx, rank)`` (e.g. collaborative-filtering recommendations) that is
    ranked after the customer's own items and before the global popularity fill. De-duplicates and keeps the top ``k``.
    The pad guarantees a full list even if a short window holds fewer than ``k`` distinct articles.
    """
    popularity_table(con, fold, "pop_pad", FILL_FACTOR * k, cap=cap)
    parts = []
    if cands is not None:
        parts.append(f"SELECT customer_idx, article_idx, 0 AS prio, {_skey('score')} AS skey FROM {cands}")
    if extra is not None:
        parts.append(f"SELECT customer_idx, article_idx, 1 AS prio, -rank::DOUBLE AS skey FROM {extra}")
    parts.append(
        f"SELECT t.customer_idx, f.article_idx, 2 AS prio, -f.rank::DOUBLE AS skey FROM fold_targets t CROSS JOIN {fill} f"
    )
    parts.append(
        "SELECT t.customer_idx, f.article_idx, 3 AS prio, -f.rank::DOUBLE AS skey FROM fold_targets t CROSS JOIN pop_pad f"
    )
    union = "\n            UNION ALL\n            ".join(parts)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE recs AS
        WITH c AS (
            {union}),
        d AS (SELECT * FROM c QUALIFY row_number() OVER (PARTITION BY customer_idx, article_idx
                                                           ORDER BY prio, skey DESC) = 1)
        SELECT customer_idx, article_idx,
               row_number() OVER (PARTITION BY customer_idx ORDER BY prio, skey DESC, article_idx)::INTEGER AS rank
        FROM d QUALIFY rank <= {int(k)}
        """
    )


# --------------------------------------------------------------------------- families
def global_all(con, fold, k, cap=10):
    popularity_table(con, fold, "pop_fill", FILL_FACTOR * k, cap=cap)
    _finalize(con, fold, None, "pop_fill", k)


def recent(con, fold, k, window_days, cap=10):
    popularity_table(con, fold, "pop_fill", FILL_FACTOR * k, window_days=window_days, cap=cap)
    _finalize(con, fold, None, "pop_fill", k)


def decay(con, fold, k, half_life, window_days=90, cap=10):
    popularity_table(con, fold, "pop_fill", FILL_FACTOR * k, window_days=window_days, half_life=half_life, cap=cap)
    _finalize(con, fold, None, "pop_fill", k)


def category(con, fold, k, profile_days=365, n_types=3, per_type=30, window_days=90, half_life=7.0, cap=10):
    """Customer's product-type mix (last ``profile_days``) x popularity of each article inside its type."""
    popularity_table(con, fold, "pop_fill", FILL_FACTOR * k, window_days=window_days, half_life=half_life, cap=cap)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE type_cands AS
        WITH p AS (SELECT h.article_idx, a.product_type_no AS ptype,
                          sum(least(h.quantity, {cap}) * {_weight(fold, half_life).replace("t_dat", "h.t_dat")}) AS score
                   FROM hist_interactions h JOIN articles a USING (article_idx)
                   WHERE {_window(fold, window_days).replace("t_dat", "h.t_dat")}
                   GROUP BY 1, 2)
        SELECT ptype, article_idx, score / sum(score) OVER (PARTITION BY ptype) AS p_article
        FROM p QUALIFY row_number() OVER (PARTITION BY ptype ORDER BY {_skey("score")} DESC, article_idx) <= {int(per_type)}
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE cust_types AS
        WITH q AS (SELECT h.customer_idx, a.product_type_no AS ptype, sum(least(h.quantity, {cap})) AS qty
                   FROM hist_interactions h JOIN articles a USING (article_idx)
                   WHERE h.customer_idx IN (SELECT customer_idx FROM fold_targets)
                     AND {_window(fold, profile_days).replace("t_dat", "h.t_dat")}
                   GROUP BY 1, 2),
             s AS (SELECT customer_idx, ptype, qty / sum(qty) OVER (PARTITION BY customer_idx) AS share FROM q)
        SELECT * FROM s QUALIFY row_number() OVER (PARTITION BY customer_idx ORDER BY share DESC, ptype) <= {int(n_types)}
        """
    )
    con.execute(
        """CREATE OR REPLACE TEMP TABLE cands AS
           SELECT c.customer_idx, t.article_idx, c.share * t.p_article AS score
           FROM cust_types c JOIN type_cands t USING (ptype)"""
    )
    _finalize(con, fold, "cands", "pop_fill", k)


def repurchase_candidates(con, fold, half_life=60.0, lookback_days=365, cap=10):
    """TEMP TABLE ``cands(customer_idx, article_idx, score)``: the target customers' own past articles."""
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE cands AS
        SELECT customer_idx, article_idx, sum(least(quantity, {cap}) * {_weight(fold, half_life)}) AS score
        FROM hist_interactions
        WHERE customer_idx IN (SELECT customer_idx FROM fold_targets) AND {_window(fold, lookback_days)}
        GROUP BY 1, 2
        """
    )


def repurchase(con, fold, k, half_life=60.0, lookback_days=365, fill_window=90, fill_half_life=7.0, cap=10):
    """The customer's own past articles (decayed quantity), then decayed popularity."""
    popularity_table(con, fold, "pop_fill", FILL_FACTOR * k, window_days=fill_window, half_life=fill_half_life, cap=cap)
    repurchase_candidates(con, fold, half_life, lookback_days, cap)
    _finalize(con, fold, "cands", "pop_fill", k)


def hybrid_with_extra(
    con, fold, k, extra, half_life=3.0, lookback_days=365, fill_window=90, fill_half_life=7.0, cap=10
):
    """Own past articles -> ``extra`` (per-customer table) -> decayed popularity. Used to preview retrieval sources."""
    popularity_table(con, fold, "pop_fill", FILL_FACTOR * k, window_days=fill_window, half_life=fill_half_life, cap=cap)
    repurchase_candidates(con, fold, half_life, lookback_days, cap)
    _finalize(con, fold, "cands", "pop_fill", k, extra=extra)


FAMILIES = {
    "global_all": global_all,
    "recent": recent,
    "decay": decay,
    "category": category,
    "repurchase": repurchase,
}


def build_recs(con: duckdb.DuckDBPyConnection, fold: Fold, spec: BaselineSpec, k: int = 12) -> None:
    """Create TEMP TABLE ``recs`` for ``spec`` on ``fold`` (needs fold views registered)."""
    FAMILIES[spec.family](con, fold, k, **spec.params)


def expand_grid(family: str, grid: dict[str, list[Any]]) -> list[BaselineSpec]:
    """Cartesian product of parameter lists -> specs. An empty grid yields one parameter-less spec."""
    if not grid:
        return [BaselineSpec(family)]
    keys = list(grid)
    return [BaselineSpec(family, dict(zip(keys, vals, strict=True))) for vals in itertools.product(*grid.values())]
