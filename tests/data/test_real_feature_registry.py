"""Registry against the saved v1/v2 models and the real ranking files (metadata only: no data rows, no scoring)."""

from __future__ import annotations

import json

import polars as pl
import pytest

from commercerank.config import get_settings
from commercerank.ranking.registry import feature_hash, load_registry

s = get_settings()
V1 = s.paths.artifacts_dir / "ranker" / "lgbm_v1" / "meta.json"
V2 = s.paths.artifacts_dir / "ranker" / "lgbm_v2" / "meta.json"
FILE = s.paths.features_dir / "ranking" / "w01_validation" / "eval_sample.parquet"
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not (V1.exists() and V2.exists() and FILE.exists()), reason="not built"),
]


def test_variants_reproduce_the_saved_v1_and_v2_feature_lists_exactly_including_order():
    reg = load_registry()
    v1 = json.loads(V1.read_text())["features"]
    v2 = json.loads(V2.read_text())["features"]
    assert reg.variant_features("v1-full") == v1 and len(v1) == 128
    assert reg.variant_features("none") == v2 and len(v2) == 122
    assert feature_hash(reg.variant_features("none")) == feature_hash(v2)


def test_registry_equals_the_columns_of_the_real_ranking_file():
    reg = load_registry()
    cols = [c for c in pl.read_parquet_schema(FILE) if c not in ("customer_idx", "article_idx", "label", "label_qty")]
    assert set(cols) == set(reg.classes()) and len(cols) == 128
