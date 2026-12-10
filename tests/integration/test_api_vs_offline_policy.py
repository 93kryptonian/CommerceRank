"""The service must serve exactly what was evaluated: API (numpy) vs the offline re-ranking strategy (polars), on the real store.

Customer ids are never printed; assertion messages only carry counts.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from commercerank.config import get_settings
from commercerank.reranking.strategies import RerankConfig, rerank
from commercerank.serving.app import create_app
from commercerank.serving.store import load_store

s = get_settings()
STORE = s.paths.artifacts_dir / "serving_hmac_none"  # HMAC-keyed store (P0-8); the API maps raw ids to keys
pytestmark = [pytest.mark.data]
LOOSE = {
    "max_low_stock": 10_000,
    "max_per_product_code": 10_000,
    "max_per_product_type": 10_000,
    "max_promoted": 10_000,
}


@pytest.fixture(scope="module")
def client(real_hmac_store):
    store, ident, _ = real_hmac_store
    with TestClient(create_app(store, identity=ident)) as c:
        yield c


@pytest.fixture(scope="module")
def pool(real_hmac_store) -> pl.DataFrame:
    return pl.read_parquet(real_hmac_store[0] / "pool.parquet")


@pytest.fixture(scope="module")
def key_of(real_hmac_store) -> dict[str, str]:
    return real_hmac_store[2]


@pytest.fixture(scope="module")
def sample(key_of) -> list[str]:
    return list(key_of)[:300]  # raw ids (memory only); the store is keyed by key_of[id]


@pytest.fixture(scope="module")
def products() -> dict[str, dict]:
    return {r["article_id"]: r for r in pl.read_parquet(STORE / "products.parquet").to_dicts()}


def offline(
    pool: pl.DataFrame, sample: list[str], strategy: str, cfg: RerankConfig, key_of: dict[str, str]
) -> dict[str, list[int]]:
    """Top-12 article_idx per customer from the evaluated polars strategy, on the same stored pools (keyed by raw id)."""
    raw_of = {key_of[c]: c for c in sample}
    codes = {k: i for i, k in enumerate(raw_of)}
    frame = (
        pool.filter(pl.col("customer_key").is_in(list(raw_of)))
        .with_columns(
            pl.col("customer_key").alias("customer_id"),
            pl.col("customer_key").replace_strict(codes, return_dtype=pl.Int64).alias("customer_idx"),
            pl.col("product_code_idx").alias("product_code"),
        )
        .select(
            "customer_idx",
            "customer_id",
            "article_idx",
            "relevance_score",
            "propensity",
            "unit_margin",
            "promotion_flag",
            "inventory_status",
            "product_code",
            "product_type_no",
        )
    )
    top, _ = rerank(frame, strategy, cfg)
    return {raw_of[k]: g.sort("rank")["article_idx"].to_list() for (k,), g in top.group_by("customer_id")}


def api_lists(client, sample: list[str], query: str) -> dict[str, list[str]]:
    return {
        cid: [r["article_id"] for r in client.get(f"/recommendations/{cid}?{query}").json()["recommendations"]]
        for cid in sample
    }


def test_default_policy_matches_the_evaluated_strategy_for_every_sampled_customer(
    client, pool, sample, products, key_of
):
    ref = load_store(STORE).meta["reference_margin"]
    assert len(sample) == 300
    expected = offline(
        pool, sample, "balanced", RerankConfig(k=12, pool=60, margin_weight=0.5, reference_margin=ref, **LOOSE), key_of
    )
    got = api_lists(client, sample, "top_k=12")
    idx_of = {a: r["article_idx"] for a, r in products.items()}
    mismatches = sum(1 for cid in sample if [idx_of[a] for a in got[cid]] != expected[cid])
    assert mismatches == 0, f"{mismatches} of {len(sample)} lists differ between the API and the offline strategy"


def test_relevance_strategy_matches_the_ranker_order(client, pool, sample, products, key_of):
    expected = offline(pool, sample, "constrained_relevance", RerankConfig(k=12, pool=60, **LOOSE), key_of)
    got = api_lists(client, sample, "top_k=12&strategy=relevance")
    idx_of = {a: r["article_idx"] for a, r in products.items()}
    assert sum(1 for cid in sample if [idx_of[a] for a in got[cid]] != expected[cid]) == 0


def test_caps_requested_through_the_api_match_the_offline_constraints(client, pool, sample, products, key_of):
    ref = load_store(STORE).meta["reference_margin"]
    cfg = RerankConfig(
        k=12,
        pool=60,
        margin_weight=0.5,
        reference_margin=ref,
        max_low_stock=10_000,
        max_per_product_code=10_000,
        max_per_product_type=4,
        max_promoted=3,
    )
    expected = offline(pool, sample, "balanced", cfg, key_of)
    got = api_lists(client, sample, "top_k=12&max_per_product_type=4&max_promoted=3")
    idx_of = {a: r["article_idx"] for a, r in products.items()}
    assert sum(1 for cid in sample if [idx_of[a] for a in got[cid]] != expected[cid]) == 0


def test_top_k_lists_are_prefixes_of_longer_lists(client, sample):
    for cid in sample[:80]:
        lists = {
            k: [r["article_id"] for r in client.get(f"/recommendations/{cid}?top_k={k}").json()["recommendations"]]
            for k in (1, 3, 6, 12, 30)
        }
        for k in (1, 3, 6, 12):
            assert lists[k] == lists[30][:k]


def test_margin_weight_trades_relevance_for_margin_monotonically(client, sample, products):
    """Higher margin weight must raise the mean unit margin and lower the summed propensity of the shown lists (the Day 18 trade-off)."""
    margin, propensity = [], []
    for w in (0.0, 0.5, 1.0):
        m, p = [], []
        for cid in sample[:150]:
            recs = client.get(f"/recommendations/{cid}?top_k=12&margin_weight={w}").json()["recommendations"]
            m += [products[r["article_id"]]["unit_margin"] for r in recs]
            p.append(sum(r["propensity"] for r in recs))
        margin.append(np.mean(m))
        propensity.append(np.mean(p))
    assert margin[0] < margin[1] < margin[2] and propensity[0] > propensity[1] > propensity[2]


def test_default_lists_never_contain_an_out_of_stock_article_and_relevance_lists_can(
    client, pool, sample, products, key_of
):
    default = api_lists(client, sample, "top_k=12")
    assert all(products[a]["inventory_status"] != "out_of_stock" for lst in default.values() for a in lst)
    raw = api_lists(client, sample, "top_k=12&strategy=relevance&exclude_out_of_stock=false")
    assert any(
        products[a]["inventory_status"] == "out_of_stock" for lst in raw.values() for a in lst
    )  # the filter is doing real work
