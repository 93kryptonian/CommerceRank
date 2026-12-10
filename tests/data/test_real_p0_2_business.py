"""P0-2 result artifact: schema, synthetic flag, population and harness checks (results only; no scoring)."""

from __future__ import annotations

import json

import pytest

from commercerank.config import get_settings
from commercerank.ranking import attribution as at

D = get_settings().paths.artifacts_dir / "experiments" / "p0_2_business_evaluation" / "results" / "business_evaluation"
pytestmark = [pytest.mark.data, pytest.mark.skipif(not (D / "DONE.json").exists(), reason="P0-2 not run")]
SCENARIOS = ["base", "low_margin", "high_margin", "tight_inventory", "loose_inventory", "heavy_promotion"]


@pytest.fixture(scope="module")
def doc():
    return json.loads((D / "results.json").read_text())


def test_artifact_is_complete_hash_valid_and_flagged_synthetic():
    assert at.artifact_status(D) == "complete"
    done = at.read_done(D)
    assert done["synthetic_commercial_inputs"] is True
    assert done["population"] == "reporting" and done["customers"] == 36065 and done["candidate"] == "none"
    assert done["not_accessed"].startswith("w00_test")


def test_candidate_population_and_p05_status_are_recorded_unchanged(doc):
    assert doc["candidate"]["variant"] == "none" and doc["candidate"]["features"] == 122
    assert doc["customers"] == 36065 and doc["population"] == "reporting"
    assert doc["p05_gate"].startswith("INCONCLUSIVE")


def test_every_scenario_and_configuration_has_both_reference_deltas(doc):
    assert list(doc["scenarios"]) == SCENARIOS
    for sc in SCENARIOS:
        res = doc["scenarios"][sc]
        assert "relevance only" in res and "relevance + availability" in res
        assert res["relevance only"]["out_of_stock_share"] >= res["relevance + availability"]["out_of_stock_share"] == 0
        for name, r in res.items():
            if name != "relevance only":
                assert {"map", "hits", "margin"} <= set(r["delta_vs_relevance_only"])
            if name not in ("relevance only", "relevance + availability"):
                assert {"map", "hits", "margin"} <= set(r["delta_vs_fair_baseline"])


def test_weight_sweep_is_complete_in_the_base_scenario(doc):
    assert len(doc["sweep_weights"]) == 21
    for w in doc["sweep_weights"]:
        assert doc["sweep_names"][str(w)] in doc["scenarios"]["base"]


def test_harness_reproduces_the_stored_report_and_is_deterministic(doc):
    c = doc["checks"]
    assert c["deterministic_rerun_identical"] is True and c["labels_equal_eval_full"] is True
    assert c["none_features_equal_v2_and_propensity_v2"] is True and c["row_keys_equal_across_inputs"] is True
    assert all(v["max_abs_difference"] < 5e-8 for v in c["reproduces_stored_v2_report"].values())
