from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from commercerank.serving import app as app_module
from commercerank.serving.app import create_app
from commercerank.serving.identity import SCHEME_HMAC, IdentityKey

# Synthetic identifiers and a test-only secret: no real customer data or real key in the test suite.
IDENT = IdentityKey("unit-test-secret-" + "0" * 32)
CUST_A, CUST_B, CUST_C = "a" * 64, "b" * 64, "c" * 64
UNKNOWN = "d" * 64
# article, relevance, propensity, unit margin, promoted, inventory, product code idx, type
POOL_A = [
    (1, 9.0, 0.100, 0.010, False, "in_stock", 1, 1),
    (2, 8.0, 0.090, 0.030, False, "in_stock", 1, 1),
    (3, 7.0, 0.080, 0.020, True, "in_stock", 2, 1),
    (4, 6.0, 0.070, 0.050, False, "out_of_stock", 3, 2),
    (5, 5.0, 0.060, 0.040, False, "low_stock", 4, 2),
    (6, 4.0, 0.050, 0.010, True, "in_stock", 5, 2),
    (7, 3.0, 0.041, 0.060, True, "in_stock", 6, 3),
    (8, 2.0, 0.030, 0.020, False, "in_stock", 7, 3),
]
POOL_B = [
    (1, 9.0, 0.1, 0.01, False, "out_of_stock", 1, 1),
    (2, 8.0, 0.09, 0.03, False, "out_of_stock", 2, 1),
]  # nothing can be shown
COLS = [
    "relevance_rank",
    "article_idx",
    "relevance_score",
    "propensity",
    "unit_margin",
    "promotion_flag",
    "inventory_status",
    "product_code_idx",
    "product_type_no",
]


def article_id(i: int) -> str:
    return f"{i:010d}"


@pytest.fixture
def store_dir(tmp_path: Path) -> Path:
    rows = []
    for cust, pool in ((CUST_A, POOL_A), (CUST_B, POOL_B), (CUST_C, POOL_A[:5])):
        for rank, r in enumerate(pool, 1):
            rows.append((IDENT.store_key(cust), rank, *r))
    pl.DataFrame(rows, schema=["customer_key", *COLS], orient="row").sort(
        "customer_key", "relevance_rank"
    ).write_parquet(tmp_path / "pool.parquet")
    prod = [
        {"article_idx": i, "article_id": article_id(i), "prod_name": f"Item {i}", "product_type_name": f"Type {i % 3}", "product_group_name": "Group", "department_name": "Dept", "colour_group_name": "Black",
         "list_price": 0.03, "unit_margin": 0.02, "estimated_margin_rate": 0.5, "promotion_flag": False, "inventory_status": "in_stock", "business_priority": 2}
        for i in range(1, 10)
    ]  # fmt: skip
    pl.DataFrame(prod).write_parquet(tmp_path / "products.parquet")
    pl.DataFrame(
        {
            "rank": [1, 2, 3],
            "article_id": [article_id(9), article_id(8), article_id(7)],
            "name": ["Item 9", "Item 8", "Item 7"],
            "product_type": ["T", "T", "T"],
            "colour": ["Black"] * 3,
        }
    ).write_parquet(tmp_path / "fallback.parquet")
    (tmp_path / "meta.json").write_text(
        json.dumps(
            {
                "model_version": "test-v1",
                "snapshot": "unit test",
                "reference_margin": 0.02,
                "key_scheme": SCHEME_HMAC,
                "key_id": IDENT.key_id,
            }
        )
    )
    return tmp_path


@pytest.fixture
def client(store_dir: Path):
    with TestClient(create_app(store_dir, identity=IDENT)) as c:
        yield c


def ids(resp) -> list[str]:
    return [r["article_id"] for r in resp.json()["recommendations"]]


def test_health_reports_version_and_counts(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["model_version"] == "test-v1"
    assert r.json()["customers_with_personalised_lists"] == 3 and r.json()["products"] == 9


def test_known_customer_default_policy_hand_computed(client):
    r = client.get(f"/recommendations/{CUST_A}?top_k=3")
    body = r.json()
    assert (
        r.status_code == 200
        and body["personalized"]
        and body["source"] == "personalized"
        and body["synthetic_business_fields"] is True
    )
    # weight 0.5, reference margin 0.02: score = p*(1+0.5*(m/0.02-1)): a2 0.1125, a5 0.09, a7 0.082, a3 0.08, a1 0.075; a4 would score 0.1225 but is out of stock
    assert ids(r) == [article_id(2), article_id(5), article_id(7)]
    assert [x["rank"] for x in body["recommendations"]] == [1, 2, 3]
    assert (
        body["policy"]["strategy"] == "balanced"
        and body["policy"]["margin_weight"] == 0.5
        and body["policy"]["max_promoted"] is None
    )
    assert article_id(4) not in ids(client.get(f"/recommendations/{CUST_A}?top_k=8"))  # never an out-of-stock article


def test_strategies_and_margin_weight(client):
    assert ids(client.get(f"/recommendations/{CUST_A}?top_k=3&strategy=relevance")) == [
        article_id(1),
        article_id(2),
        article_id(3),
    ]
    assert ids(client.get(f"/recommendations/{CUST_A}?top_k=3&margin_weight=0")) == [
        article_id(1),
        article_id(2),
        article_id(3),
    ]  # propensity order
    assert ids(client.get(f"/recommendations/{CUST_A}?top_k=3&margin_weight=1")) == [
        article_id(2),
        article_id(7),
        article_id(5),
    ]  # expected-value order
    cap = client.get(f"/recommendations/{CUST_A}?top_k=3&margin_weight=1&max_promoted=0")
    assert article_id(7) not in ids(cap) and article_id(3) not in ids(cap)  # promoted articles excluded by the cap
    assert client.get(f"/recommendations/{CUST_A}?exclude_out_of_stock=false&strategy=relevance&top_k=4").json()[
        "recommendations"
    ][3]["article_id"] == article_id(4)


def test_top_k_lists_are_consistent_prefixes(client):
    small, large = (
        ids(client.get(f"/recommendations/{CUST_A}?top_k=3")),
        ids(client.get(f"/recommendations/{CUST_A}?top_k=6")),
    )
    assert large[:3] == small and len(set(large)) == len(large) == 6


def test_unknown_customer_gets_the_popularity_fallback(client):
    r = client.get(f"/recommendations/{UNKNOWN}?top_k=2")
    body = r.json()
    assert r.status_code == 200 and not body["personalized"] and body["source"] == "popularity_fallback"
    assert ids(r) == [article_id(9), article_id(8)] and body["recommendations"][0]["propensity"] is None


def test_empty_candidate_set_falls_back_instead_of_returning_nothing(client):
    r = client.get(f"/recommendations/{CUST_B}")  # every candidate is out of stock
    assert r.status_code == 200 and not r.json()["personalized"] and len(r.json()["recommendations"]) == 3


def test_short_pool_returns_fewer_items_without_error(client):
    r = client.get(f"/recommendations/{CUST_C}?top_k=20")  # five candidates, one of them (article 4) out of stock
    assert (
        r.status_code == 200
        and len(r.json()["recommendations"]) == 4
        and len(set(ids(r))) == 4
        and article_id(4) not in ids(r)
    )


@pytest.mark.parametrize(
    "path",
    [
        "/recommendations/short",
        f"/recommendations/{'g' * 64}",
        f"/recommendations/{'A' * 64}",
        f"/recommendations/{CUST_A}?top_k=0",
        f"/recommendations/{CUST_A}?top_k=51",
        f"/recommendations/{CUST_A}?margin_weight=1.5",
        f"/recommendations/{CUST_A}?strategy=magic",
        "/products/123",
        "/products/abcdefghij",
    ],
)
def test_invalid_input_is_rejected_with_422(client, path):
    assert client.get(path).status_code == 422


def test_batch_keeps_order_and_mixes_known_and_unknown(client):
    r = client.post("/recommendations/batch", json={"customer_ids": [CUST_A, UNKNOWN, CUST_C], "top_k": 2})
    body = r.json()
    refs = [IDENT.log_ref(c) for c in (CUST_A, UNKNOWN, CUST_C)]
    assert (
        r.status_code == 200 and [x["customer_ref"] for x in body["results"]] == refs
    )  # request order, keyed refs only
    assert [x["personalized"] for x in body["results"]] == [True, False, True] and all(
        len(x["recommendations"]) == 2 for x in body["results"]
    )
    assert (
        body["results"][0]["recommendations"]
        == client.get(f"/recommendations/{CUST_A}?top_k=2").json()["recommendations"]
    )  # same as the single call


@pytest.mark.parametrize(
    "payload",
    [
        {"customer_ids": []},
        {"customer_ids": ["x" * 64]},
        {"customer_ids": [CUST_A] * 101},
        {"customer_ids": [CUST_A], "top_k": 99},
        {},
    ],
)
def test_batch_validation(client, payload):
    assert client.post("/recommendations/batch", json=payload).status_code == 422


def test_product_endpoint_returns_synthetic_flagged_business_fields(client):
    r = client.get(f"/products/{article_id(3)}")
    body = r.json()
    assert r.status_code == 200 and body["name"] == "Item 3" and body["synthetic_business_fields"]["synthetic"] is True
    assert client.get(f"/products/{article_id(99)}").status_code == 404  # well-formed but unknown


def test_metrics_count_requests_and_never_contain_customer_ids(client, capsys):
    for _ in range(3):
        client.get(f"/recommendations/{CUST_A}")
    client.get(f"/recommendations/{UNKNOWN}")
    client.get("/recommendations/bad")
    m = client.get("/metrics").json()
    assert (
        m["request_count"] >= 5
        and m["recommendation_requests"] == 4
        and m["fallback_rate"] == pytest.approx(0.25)
        and m["empty_recommendation_rate"] == 0.0
    )
    assert (
        m["requests_by_status"]["200"] >= 4
        and m["requests_by_status"]["422"] == 1
        and m["latency_ms"]["p95"] >= m["latency_ms"]["p50"] > 0
    )
    assert "GET /recommendations/{customer_id}" in m["requests_by_endpoint"]  # route template, not the raw path
    text = json.dumps(m) + capsys.readouterr().out
    for cid in (CUST_A, UNKNOWN):
        assert cid not in text and IDENT.store_key(cid) not in text  # neither ids nor store keys reach metrics or logs
    assert IDENT.log_ref(CUST_A) in text and len(IDENT.log_ref(CUST_A)) == 12  # only the keyed log reference


def test_unexpected_failures_return_500_and_are_counted(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(app_module, "recommend", boom)
    r = client.get(f"/recommendations/{CUST_A}")
    assert r.status_code == 500 and "secret" not in r.text
    m = client.get("/metrics").json()
    assert m["error_count"] == 1 and m["error_rate"] > 0
    monkeypatch.undo()
    assert client.get(f"/recommendations/{CUST_A}").status_code == 200  # the service keeps working


def test_responses_are_deterministic(client):
    a = client.get(f"/recommendations/{CUST_A}?top_k=5").json()
    b = client.get(f"/recommendations/{CUST_A}?top_k=5").json()
    assert a == b


def test_alerts_and_prometheus_endpoints(client):
    assert client.get("/alerts").json() == {"status": "ok", "alerts": []}
    for _ in range(25):
        client.get("/recommendations/" + "9" * 64)  # unknown customers -> popularity fallback
    body = client.get("/alerts").json()
    assert body["status"] == "alerting"
    assert [a["alert"] for a in body["alerts"]] == ["high_fallback_rate"]
    text = client.get("/metrics/prometheus")
    assert text.headers["content-type"].startswith("text/plain")
    assert "commercerank_fallback_rate 1.0" in text.text
    assert "9" * 16 not in text.text and "9" * 16 not in str(body)  # no customer identifiers in monitoring output
