"""The real demo bundle (deploy_demo/): traceable extracts, synthetic personas only (D-C), and a working demo-mode API.

Skipped when the bundle has not been built (scripts/build_demo_bundle.py). Identifiers are never printed.
"""

from __future__ import annotations

import hashlib
import json
import re

import polars as pl
import pytest
import yaml
from fastapi.testclient import TestClient

from commercerank.config import CONFIG_DIR, PROJECT_ROOT, get_settings
from commercerank.serving.app import create_app
from commercerank.serving.identity import DEMO_ID_RE, SCHEME_DEMO

s = get_settings()
BUNDLE = PROJECT_ROOT / "deploy_demo"
HEX64 = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not (BUNDLE / "store" / "meta.json").exists(), reason="demo bundle not built"),
]


def test_every_extract_names_a_source_whose_hash_still_matches():
    idx = json.loads((BUNDLE / "analytics" / "index.json").read_text())
    for name in idx["extracts"]:
        ex = json.loads((BUNDLE / "analytics" / f"{name}.json").read_text())
        path = PROJECT_ROOT / ex["source"]["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ex["source"]["sha256"], name
    assert json.loads((BUNDLE / "analytics" / "business.json").read_text())["synthetic"] is True


def test_the_store_holds_opaque_demo_ids_and_no_real_identifier():
    meta = json.loads((BUNDLE / "store" / "meta.json").read_text())
    assert meta["key_scheme"] == SCHEME_DEMO and meta["demo"] is True and len(meta["demo_ids"]) == 9
    pool = pl.read_parquet(BUNDLE / "store" / "pool.parquet")
    assert pool["customer_key"].map_elements(lambda k: bool(DEMO_ID_RE.match(k)), return_dtype=pl.Boolean).all()
    raw = set(pl.read_parquet(s.processed_customers, columns=["customer_id"])["customer_id"].to_list())
    texts = [p.read_text() for p in BUNDLE.rglob("*.json")]
    for f in (BUNDLE / "store").glob("*.parquet"):
        df = pl.read_parquet(f)
        texts += [" ".join(map(str, df[c].to_list())) for c in df.columns if df[c].dtype == pl.String]
    found = {t for text in texts for t in HEX64.findall(text)}
    assert not (found & raw), "a real customer id appears in the demo bundle"


def test_personas_are_synthetic_illustrative_and_carry_no_propensity():
    meta = json.loads((BUNDLE / "store" / "meta.json").read_text())
    cfg = yaml.safe_load((CONFIG_DIR / "demo_personas.yaml").read_text())
    assert meta["recommendation_kind"] == "illustrative" and meta["synthetic_personas"] is True
    assert meta["rule"]["model_prediction"] is False and meta["demo_ids"] == [
        *cfg["personas"],
        cfg["new_visitor"]["id"],
    ]
    assert "provenance" not in meta and "customer_idx" not in json.dumps(meta)  # no link to any customer or score file
    pool = pl.read_parquet(BUNDLE / "store" / "pool.parquet")
    assert pool["propensity"].is_null().all() and pool["relevance_score"].is_between(0, 1).all()
    assert set(pool["customer_key"].unique().to_list()) == set(cfg["personas"])
    assert not list(BUNDLE.rglob("*mapping*"))


def test_persona_articles_meet_the_aggregate_buyer_threshold():
    cfg = yaml.safe_load((CONFIG_DIR / "demo_personas.yaml").read_text())
    fold = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())["validation_fold"]
    pf = pl.read_parquet(
        s.paths.features_dir / "product_features" / fold / "product_features.parquet",
        columns=["article_idx", "buyers_28d"],
    )
    pool = pl.read_parquet(BUNDLE / "store" / "pool.parquet").join(pf, on="article_idx", how="left")
    assert pool["buyers_28d"].min() >= cfg["min_buyers_28d"]


def test_demo_mode_api_serves_every_identity():
    key = "bundle-test-key-" + "b" * 24
    meta = json.loads((BUNDLE / "store" / "meta.json").read_text())
    with TestClient(create_app(BUNDLE / "store", mode="demo", api_key=key)) as c:
        h = {"X-API-Key": key}
        for d in meta["demo_ids"]:
            body = c.get(f"/recommendations/{d}", headers=h).json()
            assert len(body["recommendations"]) == 12 and body["personalized"] == (d != "demo-new")
            assert body["recommendation_kind"] == "illustrative"
        assert c.get("/ready", headers=h).json()["manifest_verified"] is True
