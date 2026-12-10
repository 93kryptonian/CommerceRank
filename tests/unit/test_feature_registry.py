"""Feature registry (P0-1): classification, variants, declaration guards. No data and no model training."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from commercerank.config import CONFIG_DIR, PROJECT_ROOT
from commercerank.ranking.dataset import STATIC_COLS, feature_names
from commercerank.ranking.registry import (
    REGISTRY_PATH,
    Registry,
    RegistryError,
    assert_point_in_time,
    feature_hash,
    load_registry,
)

SNAP = ["s_age", "s_age_missing", "s_club", "s_news", "s_fn", "s_active"]


@pytest.fixture(scope="module")
def reg() -> Registry:
    return load_registry()


def raw() -> dict:
    return yaml.safe_load(REGISTRY_PATH.read_text())


def test_registry_covers_every_v1_feature_exactly(reg):
    names = feature_names(include_static=True)
    assert len(names) == 128
    reg.check_covers(names)  # both directions: nothing unclassified, nothing stale
    assert set(reg.classes()) == set(names)


def test_every_feature_has_exactly_one_class_and_the_six_snapshot_columns_are_snapshot(reg):
    classes = reg.classes()
    assert set(classes.values()) == {"point_in_time", "snapshot"}
    assert [f for f, c in classes.items() if c == "snapshot"] == SNAP == list(STATIC_COLS)
    assert sum(c == "point_in_time" for c in classes.values()) == 122


def test_a_feature_listed_twice_or_with_another_class_is_rejected():
    d = raw()
    d["features"].append({"name": "final_rank", "class": "snapshot", "group": "snapshot"})  # a second group
    with pytest.raises(ValidationError, match="more than once"):
        Registry(**d)
    d = raw()
    d["features"][0]["class"] = "mostly_point_in_time"
    with pytest.raises(ValidationError):
        Registry(**d)
    d = raw()
    next(f for f in d["features"] if f["name"] == "s_fn")["class"] = "point_in_time"  # snapshot column mislabelled
    with pytest.raises(ValidationError, match="STATIC_COLS"):
        Registry(**d)


def test_new_feature_requires_an_explicit_classification(reg):
    base = [*feature_names(include_static=True), "c_new_feature_not_in_registry"]
    with pytest.raises(RegistryError, match="without a classification"):
        reg.check_covers(base)
    with pytest.raises(RegistryError, match="without a classification"):
        reg.variant_features("none", base=base)


def test_a_stale_registry_entry_is_detected(reg):
    with pytest.raises(RegistryError, match="not model features"):
        reg.check_covers(feature_names(include_static=True)[:-3])


def test_variant_counts_and_exact_lists(reg):
    base = feature_names(include_static=True)
    expected = {
        "v1-full": base,
        "age-only": [f for f in base if f not in ("s_club", "s_news", "s_fn", "s_active")],
        "no-age": [f for f in base if f not in ("s_age", "s_age_missing")],
        "none": [f for f in base if f not in SNAP],
    }
    for v, feats in expected.items():
        assert reg.variant_features(v) == feats
    assert {v: len(f) for v, f in expected.items()} == {"v1-full": 128, "age-only": 124, "no-age": 126, "none": 122}
    assert [f for f in reg.variant_features("age-only") if f.startswith("s_")] == ["s_age", "s_age_missing"]
    assert [f for f in reg.variant_features("no-age") if f.startswith("s_")] == ["s_club", "s_news", "s_fn", "s_active"]


def test_feature_order_is_deterministic_and_none_equals_the_v2_definition(reg):
    for v in ("v1-full", "age-only", "no-age", "none"):
        assert reg.variant_features(v) == reg.variant_features(v)
        assert feature_hash(reg.variant_features(v)) == feature_hash(list(reg.variant_features(v)))
    assert reg.variant_features("none") == feature_names(include_static=False)  # how v2 is built (variant.py)
    assert feature_hash(["a", "b"]) != feature_hash(["b", "a"])  # order matters: LightGBM columns are positional


def test_a_point_in_time_declaration_cannot_include_a_snapshot_feature(reg):
    none = reg.variant_features("none")
    with pytest.raises(RegistryError, match="declared point_in_time"):
        reg.assert_declaration("none", [*none, "s_age"])
    with pytest.raises(RegistryError, match="unclassified"):
        reg.assert_declaration("none", [*none, "brand_new_feature"])
    d = raw()
    d["variants"]["none"]["snapshot_features"] = ["s_age"]  # the config itself cannot declare it
    with pytest.raises(ValidationError, match="declared point_in_time"):
        Registry(**d)
    with pytest.raises(RegistryError, match="not point_in_time"):
        assert_point_in_time(reg.variant_features("age-only"), reg)
    assert_point_in_time(none, reg)


def test_a_with_snapshot_variant_cannot_carry_an_undeclared_snapshot_feature(reg):
    with pytest.raises(RegistryError, match="does not declare"):
        reg.assert_declaration("age-only", [*reg.variant_features("age-only"), "s_club"])


def test_unknown_variants_and_wrong_counts_are_rejected(reg):
    with pytest.raises(RegistryError, match="unknown variant"):
        reg.variant_features("v3")
    d = raw()
    d["variants"]["none"]["expected_count"] = 121
    with pytest.raises(RegistryError, match="expected 121"):
        Registry(**d).variant_features("none")
    d = raw()
    d["variants"]["extra"] = d["variants"]["none"]
    with pytest.raises(ValidationError, match="variants must be exactly"):
        Registry(**d)


def test_no_feature_generation_or_retrieval_code_reads_the_snapshot_table():
    """Source scan for indirect use: only ranking/dataset.py joins ``customers``; no c_*, p_*, pair or retrieval code.

    This checks declared provenance in code; it is not a proof of temporal validity.
    """
    pat = re.compile(
        r"\b(from|join)\s+customers\b|club_member_status|fashion_news_frequency|fn_subscribed|is_active|age_missing",
        re.I,
    )
    src = PROJECT_ROOT / "src" / "commercerank"
    offenders, allowed = [], 0
    count_only = re.compile(r"count\(\*\) FROM customers", re.I)
    for d in ("features", "retrieval"):
        for p in sorted((src / d).glob("*.py")):
            text = p.read_text()
            # two harmless reads only count customers (als.py, hybrid.py); no attribute column is touched
            allowed += len(count_only.findall(text))
            offenders += [f"{p.relative_to(PROJECT_ROOT)}:{m.group(0)}" for m in pat.finditer(count_only.sub("", text))]
    assert offenders == [] and allowed == 2
    ds = (src / "ranking" / "dataset.py").read_text()
    assert re.findall(r"AS (s_\w+)", ds) == SNAP  # the only snapshot columns assemble_fold creates


def test_registry_file_is_the_one_in_configs():
    assert REGISTRY_PATH == CONFIG_DIR / "feature_registry.yaml" and Path(REGISTRY_PATH).exists()
