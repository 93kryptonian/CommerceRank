"""Demo mode, API key, readiness and the keyed identity (P0-7 / P0-8 / Batch 3). Synthetic data and test-only secrets."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient
from test_api import COLS, IDENT, POOL_A, article_id, store_dir  # noqa: F401

from commercerank.serving.app import create_app
from commercerank.serving.identity import SCHEME_DEMO, IdentityKey
from commercerank.serving.store import file_digest, load_store

API_KEY = "test-api-key-" + "x" * 24
HDR = {"X-API-Key": API_KEY}


def write_demo_store(
    directory: Path, with_manifest: bool = True, illustrative: bool = False, propensity: bool = True
) -> Path:
    if illustrative:  # synthetic-persona store: rule score in [0, 1], no propensity unless a test injects one
        rows = [
            ("demo-01", rank, r[0], r[1] / 10, r[2] if propensity else None, *r[3:]) for rank, r in enumerate(POOL_A, 1)
        ]
    else:
        rows = [("demo-01", rank, *r) for rank, r in enumerate(POOL_A, 1)]
    pl.DataFrame(rows, schema=["customer_key", *COLS], orient="row", schema_overrides={"propensity": pl.Float64}).write_parquet(
        directory / "pool.parquet"
    )  # fmt: skip
    prod = [
        {"article_idx": i, "article_id": article_id(i), "prod_name": f"Item {i}", "product_type_name": "T", "product_group_name": "G", "department_name": "D",
         "colour_group_name": "Black", "list_price": 0.03, "unit_margin": 0.02, "estimated_margin_rate": 0.5, "promotion_flag": False, "inventory_status": "in_stock",
         "business_priority": 2}
        for i in range(1, 10)
    ]  # fmt: skip
    pl.DataFrame(prod).write_parquet(directory / "products.parquet")
    pl.DataFrame({"rank": [1], "article_id": [article_id(9)], "name": ["Item 9"], "product_type": ["T"], "colour": ["Black"]}).write_parquet(
        directory / "fallback.parquet"
    )  # fmt: skip
    meta = {
        "model_version": "demo-t",
        "snapshot": "s",
        "reference_margin": 0.02,
        "key_scheme": SCHEME_DEMO,
        "demo_ids": ["demo-01", "demo-new"],
    }
    if illustrative:
        meta["recommendation_kind"] = "illustrative"
    if with_manifest:
        meta["files"] = {p.name: file_digest(p) for p in sorted(directory.glob("*.parquet"))}
    (directory / "meta.json").write_text(json.dumps(meta))
    return directory


@pytest.fixture
def demo(tmp_path):
    with TestClient(create_app(write_demo_store(tmp_path), mode="demo", api_key=API_KEY)) as c:
        yield c


def test_demo_mode_needs_an_api_key_on_every_route_except_health(demo):
    assert demo.get("/health").json() == {"status": "ok"}  # liveness reveals nothing else
    assert demo.get("/recommendations/demo-01").status_code == 401
    assert demo.get("/recommendations/demo-01", headers={"X-API-Key": "wrong" * 8}).status_code == 401
    assert demo.get("/ready").status_code == 401
    r = demo.get("/recommendations/demo-01", headers=HDR)
    assert r.status_code == 200 and r.json()["personalized"] and r.json()["customer_ref"] == "demo-01"


@pytest.mark.parametrize("value", ["demo-99", "a" * 64, "0" * 64, "x", "DEMO-01", "demo-01%20"])
def test_demo_mode_refuses_any_other_id_with_the_same_404(demo, value):
    r = demo.get(f"/recommendations/{value}", headers=HDR)
    assert r.status_code == 404 and r.json() == {"detail": "unknown customer"}  # no membership signal


def test_demo_new_customer_persona_gets_the_labelled_fallback(demo):
    body = demo.get("/recommendations/demo-new", headers=HDR).json()
    assert body["personalized"] is False and body["source"] == "popularity_fallback"


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json", "/metrics", "/metrics/prometheus", "/alerts"])
def test_demo_mode_has_no_docs_metrics_or_alert_routes(demo, path):
    assert demo.get(path, headers=HDR).status_code == 404
    assert demo.post("/recommendations/batch", headers=HDR, json={"customer_ids": ["demo-01"]}).status_code in (
        404,
        405,
    )


def test_ready_reports_a_verified_manifest(demo):
    r = demo.get("/ready", headers=HDR)
    assert r.status_code == 200 and r.json()["status"] == "ready" and r.json()["manifest_verified"] is True


def test_ready_is_503_without_a_manifest(tmp_path):
    with TestClient(create_app(write_demo_store(tmp_path, with_manifest=False), mode="demo", api_key=API_KEY)) as c:
        assert c.get("/ready", headers=HDR).status_code == 503


def test_a_tampered_store_file_is_refused_at_load(tmp_path):
    d = write_demo_store(tmp_path)
    (d / "fallback.parquet").write_bytes((d / "fallback.parquet").read_bytes() + b"x")
    with pytest.raises(ValueError, match="does not match the hash"):
        load_store(d)


def test_demo_mode_refuses_an_hmac_store_and_full_mode_refuses_a_demo_store(store_dir, tmp_path):  # noqa: F811
    with (
        pytest.raises(ValueError, match="demo mode serves only"),
        TestClient(create_app(store_dir, mode="demo", api_key=API_KEY)),
    ):
        pass
    with (
        pytest.raises(ValueError, match="full mode serves only"),
        TestClient(create_app(write_demo_store(tmp_path), identity=IDENT)),
    ):
        pass


def test_demo_mode_without_api_key_does_not_start(tmp_path, monkeypatch):
    monkeypatch.delenv("COMMERCERANK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="COMMERCERANK_API_KEY"):
        create_app(write_demo_store(tmp_path), mode="demo")


def test_full_mode_with_api_key_protects_routes_and_keeps_health_open(store_dir):  # noqa: F811
    with TestClient(create_app(store_dir, identity=IDENT, api_key=API_KEY)) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/metrics").status_code == 401 and c.get("/metrics", headers=HDR).status_code == 200


def test_response_never_echoes_the_customer_id_or_store_key(store_dir):  # noqa: F811
    cust = "a" * 64
    with TestClient(create_app(store_dir, identity=IDENT)) as c:
        text = c.get(f"/recommendations/{cust}").text
    assert cust not in text and IDENT.store_key(cust) not in text and IDENT.log_ref(cust) in text


def test_identity_key_is_domain_separated_and_never_printed():
    k = IdentityKey("s" * 40)
    cid = "a" * 64
    assert k.store_key(cid).startswith("hk_") and len(k.store_key(cid)) == 67
    assert k.log_ref(cid) not in k.store_key(cid)  # a log line cannot be joined to a store row without the secret
    assert "s" * 10 not in repr(k) and "s" * 10 not in str(k)
    assert IdentityKey("t" * 40).store_key(cid) != k.store_key(cid)
    with pytest.raises(ValueError):
        IdentityKey("short")


def test_ranker_rank_shows_how_the_policy_moved_each_item(store_dir):  # noqa: F811
    with TestClient(create_app(store_dir, identity=IDENT)) as c:
        recs = c.get(f"/recommendations/{'a' * 64}?top_k=3").json()["recommendations"]
    assert [r["ranker_rank"] for r in recs] == [2, 5, 7]  # article ids 2, 5, 7 sit at ranker positions 2, 5, 7


def test_illustrative_persona_store_returns_no_propensity_and_says_so(tmp_path):
    d = write_demo_store(tmp_path, illustrative=True, propensity=False)
    with TestClient(create_app(d, mode="demo", api_key=API_KEY)) as c:
        body = c.get("/recommendations/demo-01", headers=HDR).json()
        assert body["recommendation_kind"] == "illustrative" and body["source"] == "illustrative_persona"
        recs = body["recommendations"]
        assert recs and all(r["propensity"] is None and 0 <= r["relevance_score"] <= 1 for r in recs)
        assert c.get("/ready", headers=HDR).json()["recommendation_kind"] == "illustrative"
        assert c.get("/recommendations/demo-new", headers=HDR).json()["source"] == "popularity_fallback"


def test_illustrative_store_with_propensities_is_refused(tmp_path):
    with pytest.raises(ValueError, match="must not carry propensities"):
        load_store(write_demo_store(tmp_path, illustrative=True, propensity=True))


def test_an_hmac_customer_store_cannot_be_declared_illustrative(store_dir):  # noqa: F811
    meta = json.loads((store_dir / "meta.json").read_text())
    (store_dir / "meta.json").write_text(json.dumps({**meta, "recommendation_kind": "illustrative"}))
    with pytest.raises(ValueError, match="opaque demo ids"):
        load_store(store_dir)


def test_model_store_responses_say_model(store_dir):  # noqa: F811
    with TestClient(create_app(store_dir, identity=IDENT)) as c:
        assert c.get(f"/recommendations/{'a' * 64}").json()["recommendation_kind"] == "model"


@pytest.mark.parametrize(
    "path",
    ["/ready", "/recommendations/demo-01", "/recommendations/demo-99", "/products/0000000001", "/docs", "/openapi.json", "/metrics", "/alerts",
     "/nothing-here", "/recommendations/" + "a" * 64],
)  # fmt: skip
def test_public_free_tier_api_answers_401_everywhere_except_health(demo, path):
    """The Free-tier API is publicly reachable: without the key nothing but /health answers, and an unknown path is not told apart."""
    r = demo.get(path)
    assert r.status_code == 401 and r.json() == {"detail": "unauthorized"}
    assert demo.get(path, headers={"X-API-Key": "wrong-key-" + "w" * 24}).status_code == 401


def test_public_health_reveals_nothing_and_no_application_data_is_public(demo):
    r = demo.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    assert demo.post("/recommendations/batch", json={"customer_ids": ["demo-01"]}).status_code == 401
    assert demo.post("/recommendations/batch", headers=HDR, json={"customer_ids": ["demo-01"]}).status_code in (
        404,
        405,
    )
    assert demo.get("/products/0000000001", headers=HDR).status_code in (
        200,
        404,
    )  # synthetic catalogue fields only, with the key
