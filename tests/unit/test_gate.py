"""Evaluation gate: each rule blocks a violating challenger; the committed champion passes itself."""

import copy
import json
from pathlib import Path

import pytest
import yaml

from commercerank.mlops.gate import evaluate_gate

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "configs" / "gate.yaml").read_text())
CHAMP = {
    "model": "M", "fold": "w01_validation", "map_12": 0.0356, "map_12_ci": [0.0346, 0.0366], "recall_200": 0.2009,
    "lists_complete": 1.0, "catalog_coverage": 0.475, "stale_slot_share": 0.0,
    "segments": {"active": 0.058, "cold_start": 0.009}, "best_baseline_map_12": 0.0244, "n_customers": 100,
}  # fmt: skip


def failed(challenger) -> set[str]:
    return {c["rule"] for c in evaluate_gate(challenger, CHAMP, CFG)["checks"] if not c["passed"]}


def variant(**changes):
    c = copy.deepcopy(CHAMP)
    c.update(changes)
    return c


def test_identical_challenger_passes():
    r = evaluate_gate(CHAMP, CHAMP, CFG)
    assert r["passed"] and all(c["passed"] for c in r["checks"])


def test_committed_champion_passes_itself():
    champ = json.loads((ROOT / "configs" / "champion.json").read_text())
    assert evaluate_gate(champ, champ, CFG)["passed"]


def test_small_noise_within_tolerance_still_passes():
    assert failed(variant(map_12=0.0356 - 0.0004, map_12_ci=[0.0340, 0.0360])) == set()


@pytest.mark.parametrize(
    ("changes", "rule"),
    [
        ({"fold": "w00_test"}, "evaluated on an allowed fold"),
        ({"lists_complete": 0.99}, "all lists complete"),
        ({"map_12": 0.0340, "map_12_ci": [0.0330, 0.0370]}, "MAP@12 not worse than champion"),
        ({"map_12_ci": [0.0300, 0.0350]}, "MAP@12 interval reaches champion"),
        ({"best_baseline_map_12": 0.0400}, "beats the best baseline"),
        ({"recall_200": 0.18}, "Recall@200 guard"),
        ({"catalog_coverage": 0.10}, "catalogue coverage floor"),
        ({"stale_slot_share": 0.05}, "stale-article share cap"),
        ({"segments": {"active": 0.058, "cold_start": 0.005}}, "no segment regression"),
        ({"segments": {"active": 0.058}}, "no segment regression"),
    ],
)
def test_each_rule_blocks_its_violation(changes, rule):
    assert rule in failed(variant(**changes))


def test_test_fold_is_rejected_even_when_the_numbers_are_perfect():
    c = variant(fold="w00_test", map_12=0.5, map_12_ci=[0.49, 0.51])
    r = evaluate_gate(c, CHAMP, CFG)
    assert not r["passed"] and "evaluated on an allowed fold" in failed(c)


def test_a_clearly_better_challenger_passes():
    assert (
        failed(variant(map_12=0.040, map_12_ci=[0.039, 0.041], segments={"active": 0.06, "cold_start": 0.01})) == set()
    )
