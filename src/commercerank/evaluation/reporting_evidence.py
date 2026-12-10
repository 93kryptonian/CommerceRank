"""P0-5 evidence preparation: reporting-population snapshots (baseline MAP, stale-slot share) from stored artifacts.

The legacy gate reads ``best_baseline_map_12`` and ``stale_slot_share`` from a *report snapshot*. The historical
snapshots describe the whole validation week (72,019 customers), so they cannot be paired with the P0-1 evidence
(36,065 reporting customers). This module rebuilds the same numbers for the reporting population only, with the
project's own metric code (``evaluation.compare``), from artifacts that already exist. It never fits or runs a model.

Baselines (the non-model methods of ``scripts/evaluate_ranking.py``) and where their top-12 lists come from:

    popularity   ``src_popularity``: one list for everybody                -> ``pop_rank`` of the candidate rows
    repurchase   own past articles (decayed quantity, half-life 3 d), then decayed popularity (``build_recs``)
                                                                           -> ``rep_rank`` then ``pop_rank``
    ALS          ``src_als`` recommendations, then popularity (the report's own SQL)
                                                                           -> ``als_rank`` then ``pop_rank``
    hybrid       the fused candidate list in fusion order                  -> ``final_rank``

The candidate file stores each source's rank next to the fused list, and the fusion quotas (repurchase 50, ALS 25,
popularity 100) are larger than 12, so the top 12 of every source is guaranteed to be inside the stored pool.
``rank_structure`` checks that guarantee on the data instead of assuming it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

K = 12
FILL_DEPTH = 2 * K  # the legacy popularity fill list has FILL_FACTOR * k = 24 entries
RANK_COLUMNS = ("final_rank", "rep_rank", "als_rank", "pop_rank")
BASELINES = ("popularity", "repurchase", "ALS", "hybrid")


def _top_k_by(df: pl.DataFrame, order: list[str], k: int) -> pl.DataFrame:
    """Keep the first ``k`` rows per customer in the given order; rank = 1-based position."""
    return (
        df.sort(["customer_idx", *order])
        .with_columns((pl.int_range(pl.len()).over("customer_idx") + 1).cast(pl.Int32).alias("rank"))
        .filter(pl.col("rank") <= k)
        .select("customer_idx", "article_idx", "rank")
    )


def _own_then_popularity(cand: pl.DataFrame, own_col: str, k: int) -> pl.DataFrame:
    """The legacy ``_finalize`` order: personal list first, then popularity not already listed, de-duplicated."""
    own = cand.filter(pl.col(own_col).is_not_null()).select(
        "customer_idx", "article_idx", pl.lit(0).alias("prio"), pl.col(own_col).cast(pl.Int64).alias("r")
    )
    pop = cand.filter(pl.col("pop_rank").is_not_null()).select(
        "customer_idx", "article_idx", pl.lit(1).alias("prio"), pl.col("pop_rank").cast(pl.Int64).alias("r")
    )
    both = pl.concat([own, pop]).sort(["customer_idx", "article_idx", "prio", "r"])
    deduped = both.unique(subset=["customer_idx", "article_idx"], keep="first", maintain_order=True)
    return _top_k_by(deduped, ["prio", "r", "article_idx"], k)


def baseline_lists(cand: pl.DataFrame, k: int = K) -> dict[str, pl.DataFrame]:
    """Top-``k`` ranked lists ``(customer_idx, article_idx, rank)`` of the four baselines from stored candidate rows."""
    missing = [c for c in ("customer_idx", "article_idx", *RANK_COLUMNS) if c not in cand.columns]
    if missing:
        raise ValueError(f"candidate rows lack columns {missing}")
    pop = cand.filter(pl.col("pop_rank").is_not_null())
    return {
        "popularity": _top_k_by(pop.with_columns(pl.col("pop_rank").cast(pl.Int64)), ["pop_rank", "article_idx"], k),
        "repurchase": _own_then_popularity(cand, "rep_rank", k),
        "ALS": _own_then_popularity(cand, "als_rank", k),
        "hybrid": _top_k_by(
            cand.filter(pl.col("final_rank").is_not_null()).with_columns(pl.col("final_rank").cast(pl.Int64)),
            ["final_rank", "article_idx"],
            k,
        ),
    }


def _prefix_defects(cand: pl.DataFrame, col: str, depth: int, expected: pl.DataFrame) -> dict[str, int]:
    """Customers whose ``col`` is not a gap-free prefix 1..min(depth, max) of unique ranks (a possible cut-off)."""
    g = (
        cand.filter(pl.col(col).is_not_null())
        .group_by("customer_idx")
        .agg(
            pl.len().alias("n"),
            pl.col(col).n_unique().alias("n_unique"),
            (pl.col(col) <= depth).sum().alias("n_in_depth"),
            pl.col(col).max().alias("max_rank"),
        )
    )
    j = expected.join(g, on="customer_idx", how="left").with_columns(pl.col("n").fill_null(0))
    dup = int((j["n"] != j["n_unique"].fill_null(0)).sum())
    gaps = int(
        (j["n_in_depth"].fill_null(0) != pl.Series(np.minimum(depth, j["max_rank"].fill_null(0).to_numpy()))).sum()
    )
    return {"customers_with_the_source": int((j["n"] > 0).sum()), "duplicate_ranks": dup, "prefix_gaps": gaps}


def rank_structure(cand: pl.DataFrame, k: int = K) -> dict[str, Any]:
    """Evidence that the stored ranks reproduce the baseline lists. ``ok`` is True only if every check is clean."""
    ids = cand.select("customer_idx").unique().sort("customer_idx")
    n_cust = ids.height
    out: dict[str, Any] = {"customers": n_cust, "rows": cand.height}
    out["duplicate_keys"] = int(cand.height - cand.select("customer_idx", "article_idx").unique().height)
    # popularity: the same list for everyone and a gap-free prefix of at least FILL_DEPTH ranks
    pop = cand.filter(pl.col("pop_rank").is_not_null()).select("pop_rank", "article_idx", "customer_idx")
    per_rank = (
        pop.filter(pl.col("pop_rank") <= FILL_DEPTH)
        .group_by("pop_rank")
        .agg(pl.col("article_idx").n_unique().alias("articles"), pl.col("customer_idx").n_unique().alias("customers"))
    )
    out["popularity_ranks_present"] = per_rank.height
    out["popularity_articles_per_rank_max"] = int(per_rank["articles"].to_numpy().max()) if per_rank.height else 0
    out["popularity_customers_per_rank_min"] = int(per_rank["customers"].to_numpy().min()) if per_rank.height else 0
    out["popularity_prefix_defects"] = _prefix_defects(cand, "pop_rank", FILL_DEPTH, ids)
    out["repurchase_prefix_defects"] = _prefix_defects(cand, "rep_rank", k, ids)
    out["als_prefix_defects"] = _prefix_defects(cand, "als_rank", k, ids)
    fin = (
        cand.filter(pl.col("final_rank") <= k)
        .group_by("customer_idx")
        .agg(pl.len().alias("n"), pl.col("final_rank").n_unique().alias("u"))
    )
    out["hybrid_customers_with_full_top_k"] = int(((fin["n"] == k) & (fin["u"] == k)).sum())
    out["ok"] = bool(
        out["duplicate_keys"] == 0
        and out["popularity_ranks_present"] == FILL_DEPTH
        and out["popularity_articles_per_rank_max"] == 1
        and out["popularity_customers_per_rank_min"] == n_cust
        and all(
            d["duplicate_ranks"] == 0 and d["prefix_gaps"] == 0
            for d in (out["popularity_prefix_defects"], out["repurchase_prefix_defects"], out["als_prefix_defects"])
        )
        and out["hybrid_customers_with_full_top_k"] == n_cust
    )
    return out


def lists_equal(a: pl.DataFrame, b: pl.DataFrame) -> bool:
    """Two ranked-list tables hold exactly the same (customer, rank, article) rows."""
    cols = ["customer_idx", "rank", "article_idx"]
    x, y = a.select(cols).sort(cols), b.select(cols).sort(cols)
    return x.height == y.height and bool(x.equals(y))


def seed_mean(per_seed: list[float]) -> float:
    return float(np.mean(per_seed))


def make_snapshot(
    *,
    variant: str,
    fold: str,
    n_customers: int,
    ap_by_seed: list[np.ndarray],
    segments: np.ndarray,
    recall200_by_seed: list[float],
    coverage_by_seed: list[float],
    stale_by_seed: list[float],
    lists_complete: float,
    best_baseline_map_12: float,
    ci: tuple[float, float],
) -> dict[str, Any]:
    """Gate snapshot (``mlops.gate.snapshot`` fields) of one variant, seed-averaged like the paired evidence."""
    ap = np.mean(np.vstack(ap_by_seed), axis=0)  # per-customer AP averaged over seeds (what the paired gate compares)
    segs = {str(g): float(ap[segments == g].mean()) for g in sorted(set(segments.tolist()))}
    return {
        "model": "LambdaMART",
        "variant": variant,
        "fold": fold,
        "map_12": float(ap.mean()),
        "map_12_ci": [ci[0], ci[1]],
        "recall_200": seed_mean(recall200_by_seed),
        "lists_complete": float(lists_complete),
        "catalog_coverage": seed_mean(coverage_by_seed),
        "stale_slot_share": seed_mean(stale_by_seed),
        "segments": segs,
        "best_baseline_map_12": float(best_baseline_map_12),
        "n_customers": int(n_customers),
    }
