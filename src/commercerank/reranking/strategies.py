"""Re-ranking strategies for the top-K list of each customer.

Input (one row per candidate) needs: customer_idx, article_idx, relevance_score, propensity, unit_margin, promotion_flag,
inventory_status, product_code, product_type_no (and optionally label, business_priority, which are carried through).

Strategies
    relevance             order by the ranker's relevance score (no constraints)
    propensity            order by calibrated purchase propensity (no constraints)
    value                 order by expected commercial value = propensity x unit margin (no constraints)
    constrained_relevance relevance order, but under the constraints below (isolates the effect of the constraints)
    balanced              blended score under the constraints:  p * (1 + margin_weight * (unit_margin / reference_margin - 1))
                          margin_weight 0 = propensity order, 1 = expected-value order

Constraints (``balanced`` and ``constrained_relevance``), applied greedily in score order over the customer's top ``pool`` candidates
by relevance (the relevance threshold, which protects relevance):
    out-of-stock articles are never shown; at most ``max_low_stock`` low-stock articles; at most ``max_per_product_code`` colour
    variants of one product; at most ``max_per_product_type`` articles of one product type; at most ``max_promoted`` promoted articles.
If the constraints leave fewer than ``k`` articles, the remaining slots are filled by score from the rest of the pool honouring only
the hard inventory rule (out of stock), and the customer is counted in ``relaxed`` so the number can be reported.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import polars as pl

STRATEGIES = ("relevance", "propensity", "value", "constrained_relevance", "balanced")


@dataclass(frozen=True)
class RerankConfig:
    k: int = 12
    pool: int = 60  # relevance threshold: only the top-`pool` candidates by relevance are eligible
    margin_weight: float = 0.5
    reference_margin: float = 0.017  # typical unit margin used to scale the blend (synthetic units)
    exclude_out_of_stock: bool = True
    max_low_stock: int = 3
    max_per_product_code: int = 2
    max_per_product_type: int = 4
    max_promoted: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def blended_score(p: np.ndarray, unit_margin: np.ndarray, margin_weight: float, reference_margin: float) -> np.ndarray:
    """p * (1 + w * (margin / reference - 1)), floored at 0. w=0: propensity, w=1: expected value (up to a constant)."""
    return p * np.maximum(1.0 + margin_weight * (unit_margin / reference_margin - 1.0), 0.0)


def _select(order: np.ndarray, d: dict[str, np.ndarray], cfg: RerankConfig) -> tuple[list[int], bool]:
    """Greedy selection of up to ``cfg.k`` row indices following ``order`` under the constraints; returns (rows, relaxed)."""
    chosen: list[int] = []
    codes: dict[Any, int] = {}
    types: dict[Any, int] = {}
    low = promoted = 0
    for i in order:
        if len(chosen) == cfg.k:
            break
        if d["oos"][i] and cfg.exclude_out_of_stock:
            continue
        if d["low"][i] and low >= cfg.max_low_stock:
            continue
        if d["promo"][i] and promoted >= cfg.max_promoted:
            continue
        if (
            codes.get(d["code"][i], 0) >= cfg.max_per_product_code
            or types.get(d["type"][i], 0) >= cfg.max_per_product_type
        ):
            continue
        chosen.append(int(i))
        codes[d["code"][i]] = codes.get(d["code"][i], 0) + 1
        types[d["type"][i]] = types.get(d["type"][i], 0) + 1
        low += int(d["low"][i])
        promoted += int(d["promo"][i])
    relaxed = False
    if len(chosen) < cfg.k:  # relax the soft constraints, keep the hard inventory rule
        relaxed = True
        taken = set(chosen)
        for i in order:
            if len(chosen) == cfg.k:
                break
            if int(i) in taken or (d["oos"][i] and cfg.exclude_out_of_stock):
                continue
            chosen.append(int(i))
    return chosen, relaxed


def rerank(df: pl.DataFrame, strategy: str, cfg: RerankConfig | None = None) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Top-``k`` rows per customer for ``strategy`` with a 1-based ``rank`` column; also returns small diagnostics."""
    cfg = cfg or RerankConfig()
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; known: {STRATEGIES}")
    ev = (pl.col("propensity") * pl.col("unit_margin")).alias("commercial_value")
    df = df.with_columns(ev)
    if strategy in ("relevance", "propensity", "value"):
        col = {"relevance": "relevance_score", "propensity": "propensity", "value": "commercial_value"}[strategy]
        top = (
            df.sort(["customer_idx", col, "relevance_score", "article_idx"], descending=[False, True, True, False])
            .with_columns((pl.int_range(pl.len()).over("customer_idx") + 1).alias("rank"))
            .filter(pl.col("rank") <= cfg.k)
        )
        return top, {"relaxed_customers": 0, "customers": int(top["customer_idx"].n_unique())}

    w = 0.0 if strategy == "constrained_relevance" else cfg.margin_weight
    parts: list[pl.DataFrame] = []
    relaxed_n = 0
    n = 0
    pool = (
        df.sort(["customer_idx", "relevance_score", "article_idx"], descending=[False, True, False])
        .with_columns((pl.int_range(pl.len()).over("customer_idx") + 1).alias("_relrank"))
        .filter(pl.col("_relrank") <= cfg.pool)
    )
    for g in pool.partition_by("customer_idx", maintain_order=True):
        n += 1
        d = {
            "oos": (g["inventory_status"] == "out_of_stock").to_numpy(),
            "low": (g["inventory_status"] == "low_stock").to_numpy(),
            "promo": g["promotion_flag"].to_numpy(),
            "code": g["product_code"].to_numpy(),
            "type": g["product_type_no"].to_numpy(),
        }
        if strategy == "constrained_relevance":
            order = np.arange(g.height)  # already in relevance order
        else:
            score = blended_score(
                g["propensity"].to_numpy().astype(np.float64),
                g["unit_margin"].to_numpy().astype(np.float64),
                w,
                cfg.reference_margin,
            )
            # score descending; ties by relevance order (the frame is relevance sorted, so a stable sort keeps it)
            order = np.argsort(-score, kind="stable")
        rows, relaxed = _select(order, d, cfg)
        relaxed_n += int(relaxed)
        parts.append(g[rows].with_columns(pl.Series("rank", np.arange(1, len(rows) + 1), dtype=pl.Int64)))
    top = pl.concat(parts) if parts else df.head(0).with_columns(pl.lit(0).alias("rank"))
    return top.drop("_relrank"), {"relaxed_customers": relaxed_n, "customers": n}


def violations(top: pl.DataFrame, cfg: RerankConfig, relaxed_ok: bool = False) -> dict[str, int]:
    """Number of lists breaking each constraint (all zero for the constrained strategies unless the relaxation was needed)."""
    g = top.group_by("customer_idx")
    stats = g.agg(
        pl.col("inventory_status").eq("out_of_stock").sum().alias("oos"),
        pl.col("inventory_status").eq("low_stock").sum().alias("low"),
        pl.col("promotion_flag").cast(pl.Int64).sum().alias("promo"),
        pl.len().alias("n"),
        pl.col("product_code").n_unique().alias("codes"),
    )
    max_code = (
        top.group_by("customer_idx", "product_code").len().group_by("customer_idx").agg(pl.col("len").max().alias("m"))
    )
    max_type = (
        top.group_by("customer_idx", "product_type_no")
        .len()
        .group_by("customer_idx")
        .agg(pl.col("len").max().alias("m"))
    )
    return {
        "out_of_stock": int((stats["oos"] > 0).sum()) if cfg.exclude_out_of_stock else 0,
        "low_stock": int((stats["low"] > cfg.max_low_stock).sum()),
        "promoted": int((stats["promo"] > cfg.max_promoted).sum()),
        "product_code": int((max_code["m"] > cfg.max_per_product_code).sum()),
        "product_type": int((max_type["m"] > cfg.max_per_product_type).sum()),
        "short_lists": int((stats["n"] < cfg.k).sum()),
    }
