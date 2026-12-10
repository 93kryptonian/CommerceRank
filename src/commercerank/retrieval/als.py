"""Implicit-feedback ALS (collaborative filtering) as a retrieval source.

Interaction matrix R (customers x articles) is built from ``hist_interactions`` (``t_dat <= cutoff``) only. Row and
column indices are the dense ``customer_idx`` / ``article_idx`` of the processed layer (full dimensions, so rows of
customers without history are simply empty).

Weighting of a (customer, article) pair, with ``decay = 2^(-age / half_life)`` (1 without a half-life):
    binary   max(decay)                      "bought at all" (recency-aware if decayed)
    capped   sum(min(quantity, cap) * decay)
    log      ln(1 + capped)
    bm25     capped, then BM25 (down-weights popular articles by idf and heavy buyers by length normalisation)
Confidence is ``alpha * weight`` (applied inside ``implicit``).

Recommendation: ``implicit`` scores all (or a restricted set of) articles for each customer; the "already liked"
filter always uses the customer's *full* history, even if training used a shorter window. Customers without any
history are skipped (their factors are zero, so every score would tie).

The CPU ``implicit`` wheel on Apple Silicon is single-threaded, so experiments are parallelised across processes.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

LN2 = math.log(2)
WEIGHTINGS = ("binary", "capped", "log", "bm25")


@dataclass(frozen=True)
class ALSConfig:
    factors: int = 64
    regularization: float = 0.01
    iterations: int = 12
    alpha: float = 1.0
    weighting: str = "capped"
    history_days: int | None = None  # train only on purchases in the last N days (None = all history)
    half_life_days: float | None = None  # exponential decay of purchase weight (None = none)
    quantity_cap: int = 10
    seed: int = 0

    def __post_init__(self) -> None:
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}")

    @property
    def name(self) -> str:
        parts = [
            f"f{self.factors}",
            f"reg{self.regularization:g}",
            f"it{self.iterations}",
            f"a{self.alpha:g}",
            self.weighting,
        ]
        if self.history_days:
            parts.append(f"h{self.history_days}")
        if self.half_life_days:
            parts.append(f"hl{self.half_life_days:g}")
        return "-".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecVariant:
    """How to turn a fitted model into a candidate list."""

    n: int = 200
    active_days: int | None = 28  # only recommend articles sold in the last N days before the cutoff (None = all)
    filter_liked: bool = True  # drop articles the customer already bought before the cutoff

    @property
    def name(self) -> str:
        return f"n{self.n}_act{self.active_days}_{'new' if self.filter_liked else 'any'}"


# --------------------------------------------------------------------------- matrices
def pair_weights_sql(cutoff: date, cfg: ALSConfig) -> str:
    c = f"DATE '{cutoff.isoformat()}'"
    age = f"({c} - t_dat)"
    decay = f"exp(-{LN2} * {age} / {float(cfg.half_life_days)})" if cfg.half_life_days else "1.0"
    capped = f"sum(least(quantity, {int(cfg.quantity_cap)}) * {decay})"
    agg = {
        "binary": f"max({decay})",
        "capped": capped,
        "log": f"ln(1 + {capped})",
        "bm25": capped,
    }[cfg.weighting]
    where = f"WHERE {age} < {int(cfg.history_days)}" if cfg.history_days else ""
    return f"SELECT customer_idx, article_idx, ({agg})::FLOAT AS w FROM hist_interactions {where} GROUP BY 1, 2"


def build_matrix(con, cutoff: date, cfg: ALSConfig, shape: tuple[int, int]) -> sp.csr_matrix:
    """Weighted training matrix (customers x articles). Needs ``hist_interactions`` for ``cutoff``."""
    tbl = con.sql(pair_weights_sql(cutoff, cfg)).to_arrow_table()
    mat = sp.csr_matrix(
        (tbl["w"].to_numpy(), (tbl["customer_idx"].to_numpy(), tbl["article_idx"].to_numpy())),
        shape=shape,
        dtype=np.float32,
    )
    if cfg.weighting == "bm25":
        from implicit.nearest_neighbours import bm25_weight

        mat = sp.csr_matrix(bm25_weight(mat, K1=100, B=0.8), dtype=np.float32)
    return mat


def build_liked(con, shape: tuple[int, int]) -> sp.csr_matrix:
    """Binary matrix of the customer's full history (used only to filter already-bought articles)."""
    tbl = con.sql("SELECT DISTINCT customer_idx, article_idx FROM hist_interactions").to_arrow_table()
    n = tbl.num_rows
    return sp.csr_matrix(
        (np.ones(n, dtype=np.float32), (tbl["customer_idx"].to_numpy(), tbl["article_idx"].to_numpy())), shape=shape
    )


def active_articles(con, cutoff: date, days: int) -> np.ndarray:
    tbl = con.sql(
        f"SELECT DISTINCT article_idx FROM hist_interactions WHERE (DATE '{cutoff.isoformat()}' - t_dat) < {int(days)}"
    ).to_arrow_table()
    return np.sort(tbl["article_idx"].to_numpy().astype(np.int32))


# --------------------------------------------------------------------------- model
def fit_als(matrix: sp.csr_matrix, cfg: ALSConfig):
    from implicit.als import AlternatingLeastSquares

    model = AlternatingLeastSquares(
        factors=cfg.factors,
        regularization=cfg.regularization,
        alpha=cfg.alpha,
        iterations=cfg.iterations,
        random_state=cfg.seed,
        num_threads=1,  # the ARM64 wheel has no OpenMP; explicit and deterministic
        calculate_training_loss=False,
    )
    model.fit(matrix, show_progress=False)
    return model


def recommend(
    model,
    liked: sp.csr_matrix,
    users: np.ndarray,
    n: int,
    items: np.ndarray | None = None,
    filter_liked: bool = True,
    batch: int = 20_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-``n`` articles per user. Returns (users_kept, article_ids [U, n], scores [U, n]).

    Users without any history are dropped. Slots that could not be filled carry article id -1.
    """
    has_history = np.diff(liked.indptr)[users] > 0
    users = np.asarray(users)[has_history].astype(np.int32)
    ids_out, sc_out = [], []
    for s in range(0, len(users), batch):
        u = users[s : s + batch]
        ids, sc = model.recommend(u, liked[u], N=n, filter_already_liked_items=filter_liked, items=items)
        ids_out.append(ids)
        sc_out.append(sc)
    if not ids_out:
        return users, np.empty((0, n), dtype=np.int32), np.empty((0, n), dtype=np.float32)
    return users, np.vstack(ids_out), np.vstack(sc_out)


def recs_table(con, name: str, users: np.ndarray, ids: np.ndarray, scores: np.ndarray) -> None:
    """Register ``name(customer_idx, article_idx, rank, score)`` as a TEMP TABLE (invalid slots dropped)."""
    import pyarrow as pa

    n = ids.shape[1]
    cust = np.repeat(users, n)
    rank = np.tile(np.arange(1, n + 1, dtype=np.int32), len(users))
    art, sc = ids.reshape(-1), scores.reshape(-1)
    ok = (art >= 0) & np.isfinite(sc)
    table = pa.table(
        {
            "customer_idx": cust[ok].astype(np.int32),
            "article_idx": art[ok].astype(np.int32),
            "rank": rank[ok],
            "score": sc[ok],
        }
    )
    con.register("_recs_arrow", table)
    con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT * FROM _recs_arrow")
    con.unregister("_recs_arrow")


# --------------------------------------------------------------------------- evaluation
def _lit(p: Path) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def metrics_at(con, recs: str, ks: tuple[int, ...]) -> dict[int, dict[str, float]]:
    """Mean AP/recall/NDCG at each K over the current ``fold_targets`` population (needs fold views)."""
    from commercerank.evaluation.metrics import per_customer_metrics

    out: dict[int, dict[str, float]] = {}
    for k in ks:
        con.execute(f"CREATE OR REPLACE TEMP VIEW _recs_k AS SELECT * FROM {recs} WHERE rank <= {k}")
        per_customer_metrics(con, "_recs_k", k)
        n, ap, rec, nd = con.execute("SELECT count(*), avg(ap), avg(recall), avg(ndcg) FROM cust_metrics").fetchall()[0]
        out[k] = {"n_customers": n, "map": ap, "recall": rec, "ndcg": nd}
    return out


def use_new_item_labels(con, splits_dir: Path, fold) -> None:
    """Switch ``fold_labels`` / ``fold_targets`` to label pairs the customer had NOT bought before the cutoff.

    Population = customers with at least one such pair; ``n_target_articles`` counts only those pairs. Restore the
    standard views with ``register_fold_eval_views``.
    """
    d = splits_dir / fold.name
    con.execute(
        f"""CREATE OR REPLACE VIEW fold_labels AS
            SELECT l.* FROM read_parquet({_lit(d / "labels.parquet")}) l
            ANTI JOIN (SELECT DISTINCT customer_idx, article_idx FROM hist_interactions) h
            USING (customer_idx, article_idx)"""
    )
    con.execute(
        f"""CREATE OR REPLACE VIEW fold_targets AS
            SELECT t.customer_idx, c.n AS n_target_articles, t.history_segment
            FROM read_parquet({_lit(d / "target_customers.parquet")}) t
            JOIN (SELECT customer_idx, count(*) AS n FROM fold_labels GROUP BY 1) c USING (customer_idx)"""
    )


def run_experiment(
    cfg_dict: dict[str, Any],
    fold_name: str,
    variants: list[dict[str, Any]],
    ks: tuple[int, ...] = (12, 50, 100, 200),
    threads: int = 2,
) -> dict[str, Any]:
    """Fit ALS for one fold and evaluate every recommendation variant (standard and new-item labels).

    Top-level and picklable so it can run in a worker process. Needs the processed data and built folds on disk.
    """
    from commercerank.config import get_settings
    from commercerank.data.db import connect
    from commercerank.data.ingest import register_processed_views
    from commercerank.evaluation.split import load_fold, register_fold_eval_views

    cfg = ALSConfig(**cfg_dict)
    s = get_settings()
    splits = s.paths.features_dir / "splits"
    fold = load_fold(splits, fold_name)
    con = connect()
    con.execute(f"SET threads = {int(threads)}")
    register_processed_views(con, s)
    register_fold_eval_views(con, splits, fold)

    n_users = con.execute("SELECT count(*) FROM customers").fetchall()[0][0]
    n_items = con.execute("SELECT count(*) FROM articles").fetchall()[0][0]
    t0 = time.time()
    matrix = build_matrix(con, fold.cutoff, cfg, (n_users, n_items))
    liked = build_liked(con, (n_users, n_items))
    build_s = time.time() - t0
    t0 = time.time()
    model = fit_als(matrix, cfg)
    fit_s = time.time() - t0

    targets = np.array(
        [r[0] for r in con.execute("SELECT customer_idx FROM fold_targets ORDER BY 1").fetchall()], dtype=np.int32
    )
    result: dict[str, Any] = {
        "config": cfg.to_dict(),
        "name": cfg.name,
        "fold": fold_name,
        "nnz": int(matrix.nnz),
        "build_s": round(build_s, 1),
        "fit_s": round(fit_s, 1),
        "variants": {},
    }
    for v in variants:
        var = RecVariant(**v)
        t0 = time.time()
        items = active_articles(con, fold.cutoff, var.active_days) if var.active_days else None
        users, ids, scores = recommend(model, liked, targets, var.n, items=items, filter_liked=var.filter_liked)
        recs_table(con, "als_recs", users, ids, scores)
        rec_s = time.time() - t0
        kk = tuple(k for k in ks if k <= var.n)
        register_fold_eval_views(con, splits, fold)
        std = metrics_at(con, "als_recs", kk)
        use_new_item_labels(con, splits, fold)
        new = metrics_at(con, "als_recs", kk)
        register_fold_eval_views(con, splits, fold)
        result["variants"][var.name] = {
            "variant": v,
            "rec_s": round(rec_s, 1),
            "users_with_recs": int(len(users)),
            "std": {str(k): m for k, m in std.items()},
            "new": {str(k): m for k, m in new.items()},
        }
    return result
