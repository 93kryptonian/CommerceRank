"""The API on the real materialised store (skipped when it has not been built). Customer ids are never printed."""

from __future__ import annotations

import time

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from commercerank.config import get_settings
from commercerank.serving.app import create_app

s = get_settings()
pytestmark = [pytest.mark.data]  # runs on the HMAC-keyed store (P0-8); skipped without COMMERCERANK_ID_KEY


@pytest.fixture(scope="module")
def client(real_hmac_store):
    store, ident, _ = real_hmac_store
    with TestClient(create_app(store, identity=ident)) as c:
        yield c


@pytest.fixture(scope="module")
def sample_ids(real_hmac_store) -> list[str]:
    return list(real_hmac_store[2])  # raw ids, memory only


def test_store_holds_no_raw_customer_id(real_hmac_store):
    """P0-8: every store key is an HMAC key and none equals a real customer id."""
    store = real_hmac_store[0]
    keys = pl.read_parquet(store / "pool.parquet", columns=["customer_key"])["customer_key"].unique()
    raw = pl.read_parquet(s.processed_customers, columns=["customer_id"])["customer_id"]
    assert keys.str.contains(r"^hk_[0-9a-f]{64}$").all()
    assert keys.str.slice(3).is_in(raw.implode()).sum() == 0 and keys.is_in(raw.implode()).sum() == 0
    assert "customer_id" not in pl.read_parquet_schema(store / "pool.parquet")


def test_health_and_catalogue_sizes(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["customers_with_personalised_lists"] > 30_000 and h["products"] > 100_000


def test_personalised_lists_are_valid_for_a_sample_of_customers(client, sample_ids):
    for cid in sample_ids[:60]:
        body = client.get(f"/recommendations/{cid}").json()
        recs = body["recommendations"]
        assert body["personalized"] and len(recs) == 12 and len({r["article_id"] for r in recs}) == 12
        assert [r["rank"] for r in recs] == list(range(1, 13)) and all(
            r["inventory_status"] != "out_of_stock" for r in recs
        )
        assert all(0 <= r["propensity"] <= 1 for r in recs)
        scores = [r["business_score"] for r in recs]
        assert (
            scores == sorted(scores, reverse=True) or body["relaxed_constraints"]
        )  # policy order (constraints are off by default)


def test_latency_target_p95_under_200_ms(client, sample_ids):
    lat = []
    for cid in (sample_ids * 3)[:600]:
        t0 = time.perf_counter()
        r = client.get(f"/recommendations/{cid}")
        lat.append((time.perf_counter() - t0) * 1000)
        assert r.status_code == 200
    assert (
        np.percentile(lat, 95) < 200
    )  # in-process (TestClient): excludes the network, includes routing, policy and serialisation
    m = client.get("/metrics").json()
    assert m["error_rate"] == 0 and m["empty_recommendation_rate"] == 0 and m["fallback_rate"] < 0.01


def test_batch_of_100_and_unknown_customer(client, sample_ids):
    r = client.post("/recommendations/batch", json={"customer_ids": sample_ids[:100], "top_k": 12})
    assert (
        r.status_code == 200 and len(r.json()["results"]) == 100 and all(x["personalized"] for x in r.json()["results"])
    )
    unknown = client.get(f"/recommendations/{'0' * 64}").json()
    assert not unknown["personalized"] and len(unknown["recommendations"]) == 12
    assert all(
        x["inventory_status"] is None for x in unknown["recommendations"]
    )  # fallback items carry no per-customer scores


def test_every_recommended_article_exists_in_the_product_endpoint(client, sample_ids):
    arts = {
        r["article_id"]
        for cid in sample_ids[:20]
        for r in client.get(f"/recommendations/{cid}").json()["recommendations"]
    }
    for a in list(arts)[:40]:
        assert client.get(f"/products/{a}").status_code == 200
