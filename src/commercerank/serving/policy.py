"""Request-time policy: re-rank a customer's precomputed pool (a few dozen rows, pure numpy).

Defaults follow the Day 18 recommendation (tested configurations only): order by ``p * (1 + w * (margin / reference - 1))`` with
``w = 0.5`` and never show an out-of-stock article. Optional caps (low stock, colours per product, articles per type, promoted) are off
unless requested because their cost was measured (docs/technical-overview.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from commercerank.reranking.strategies import RerankConfig, _select, blended_score
from commercerank.serving.store import Store

NO_LIMIT = 10_000


@dataclass(frozen=True)
class Policy:
    strategy: str = "balanced"  # "relevance" (ranker order) or "balanced" (margin-weighted)
    margin_weight: float = 0.5
    exclude_out_of_stock: bool = True
    max_per_product_type: int = NO_LIMIT
    max_promoted: int = NO_LIMIT
    max_low_stock: int = NO_LIMIT
    max_per_product_code: int = NO_LIMIT


def select_rows(
    pool: dict[str, np.ndarray], top_k: int, policy: Policy, reference_margin: float, base: str = "propensity"
) -> tuple[list[int], np.ndarray, bool]:
    """Chosen row indices (in display order), the policy score of every pool row, and whether constraints had to be relaxed.

    ``base`` is the column the balanced strategy scales by the margin term: the calibrated propensity, or, for an illustrative
    demo store, its rule score (which is not a probability).
    """
    n = len(pool["relevance_score"])
    if policy.strategy == "relevance":
        score = pool["relevance_score"].astype(np.float64)
    else:
        score = blended_score(
            pool[base].astype(np.float64), pool["unit_margin"], policy.margin_weight, reference_margin
        )
    # pool rows are stored in relevance order, so a stable sort keeps relevance as the tie-break
    order = np.argsort(-score, kind="stable") if n else np.arange(0)
    cfg = RerankConfig(
        k=top_k, exclude_out_of_stock=policy.exclude_out_of_stock, max_low_stock=policy.max_low_stock,
        max_per_product_code=policy.max_per_product_code, max_per_product_type=policy.max_per_product_type, max_promoted=policy.max_promoted,
    )  # fmt: skip
    d = {
        "oos": pool["status"] == 2,
        "low": pool["status"] == 1,
        "promo": pool["promo"],
        "code": pool["code"],
        "type": pool["type"],
    }
    rows, relaxed = _select(order, d, cfg)
    return rows, score, relaxed


def recommend(store: Store, customer_key: str, top_k: int, policy: Policy) -> dict[str, Any]:
    """Personalised list for a known store key, or the popularity fallback (``personalized: false``).

    ``ranker_rank`` is the article's position in the ranker order (pool rows are stored in relevance order), so a client can
    show how the business policy moved it. For an illustrative store (synthetic demo personas) it is the position in the
    persona rule's order, ``propensity`` is None, and ``source`` is ``illustrative_persona``.
    """
    ref = float(store.meta["reference_margin"])
    if store.has_customer(customer_key):
        pool = store.customer_pool(customer_key)
        illustrative = store.illustrative
        rows, score, relaxed = select_rows(
            pool, top_k, policy, ref, "relevance_score" if illustrative else "propensity"
        )
        if rows:
            items = []
            for rank, i in enumerate(rows, 1):
                rec = store.products[store.article_ids[int(pool["article_idx"][i])]]
                items.append({
                    "rank": rank, "ranker_rank": int(i) + 1, "article_id": rec["article_id"], "name": rec["prod_name"], "product_type": rec["product_type_name"],
                    "product_group": rec.get("product_group_name"), "colour": rec["colour_group_name"],
                    "relevance_score": round(float(pool["relevance_score"][i]), 5), "propensity": None if illustrative else round(float(pool["propensity"][i]), 5), "business_score": round(float(score[i]), 6),
                    "inventory_status": ("in_stock", "low_stock", "out_of_stock")[int(pool["status"][i])], "on_promotion": bool(pool["promo"][i]),
                })  # fmt: skip
            return {
                "personalized": True,
                "source": "illustrative_persona" if illustrative else "personalized",
                "relaxed_constraints": bool(relaxed),
                "items": items,
            }
    items = [
        {"rank": r + 1, **{k: v for k, v in f.items() if k != "rank"}} for r, f in enumerate(store.fallback[:top_k])
    ]
    return {"personalized": False, "source": "popularity_fallback", "relaxed_constraints": False, "items": items}
