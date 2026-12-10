"""P0-2: the comparison baseline includes availability; the weight sweep is well formed (synthetic frame, no data)."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from commercerank.reranking.strategies import rerank

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "run_p0_2_business_evaluation", ROOT / "scripts" / "run_p0_2_business_evaluation.py"
)
script = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(script)  # type: ignore[union-attr]

# article, relevance, propensity, unit margin, promoted, inventory, product code, product type
ROWS = [
    (1, 9, 0.100, 0.010, False, "in_stock", "P1", 1),
    (2, 8, 0.090, 0.030, False, "in_stock", "P2", 1),
    (3, 7, 0.080, 0.020, False, "in_stock", "P3", 1),
    (4, 6, 0.070, 0.050, False, "out_of_stock", "P4", 2),
    (5, 5, 0.060, 0.040, False, "low_stock", "P5", 2),
    (6, 4, 0.050, 0.010, False, "in_stock", "P6", 2),
    (7, 3, 0.041, 0.060, False, "in_stock", "P7", 3),
    (8, 2, 0.030, 0.020, False, "in_stock", "P8", 3),
]
COLS = ["article_idx", "relevance_score", "propensity", "unit_margin", "promotion_flag", "inventory_status",
        "product_code", "product_type_no"]  # fmt: skip


def frame() -> pl.DataFrame:
    return pl.DataFrame(ROWS, schema=COLS, orient="row").with_columns(
        pl.lit(0).alias("customer_idx"), pl.lit(0).cast(pl.Int8).alias("label")
    )


def shown(top: pl.DataFrame) -> list[int]:
    return top.sort("rank")["article_idx"].to_list()


def test_fair_baseline_is_relevance_order_with_the_availability_rule_only():
    cfgs = script.configurations(0.017)
    strategy, cfg = cfgs[script.FAIR]
    assert strategy == "constrained_relevance" and cfg.exclude_out_of_stock
    # no soft constraint is active: caps are loose, so only availability (and the relevance pool) acts
    assert min(cfg.max_low_stock, cfg.max_per_product_code, cfg.max_per_product_type, cfg.max_promoted) >= 99
    raw_strategy, raw_cfg = cfgs[script.RAW]
    assert raw_strategy == "relevance"  # the old headline baseline: no availability rule


def test_raw_relevance_shows_out_of_stock_articles_but_the_fair_baseline_does_not():
    cfgs = script.configurations(0.017)
    raw = rerank(frame(), "relevance", replace(cfgs[script.RAW][1], k=5))[0]
    fair = rerank(frame(), *[cfgs[script.FAIR][0]], replace(cfgs[script.FAIR][1], k=5))[0]
    assert 4 in shown(raw) and 4 not in shown(fair)
    assert shown(fair) == [1, 2, 3, 5, 6]  # relevance order, minus the out-of-stock article


def test_weight_zero_is_propensity_order_and_weight_one_is_expected_value_order_under_availability():
    avail = script.configurations(0.017)[script.FAIR][1]
    top0 = rerank(frame(), "balanced", replace(avail, k=3, margin_weight=0.0))[0]
    top1 = rerank(frame(), "balanced", replace(avail, k=3, margin_weight=1.0))[0]
    assert shown(top0) == [1, 2, 3]  # highest propensity among available articles
    assert shown(top1) == [2, 7, 5]  # highest propensity x margin among available articles


def test_sweep_is_0_to_1_in_steps_of_005_with_unique_names_and_named_weights_reused():
    assert script.SWEEP[0] == 0.0 and script.SWEEP[-1] == 1.0 and len(script.SWEEP) == 21
    names = [script.sweep_name(w) for w in script.SWEEP]
    assert len(set(names)) == 21
    existing = script.configurations(0.017)
    for w in script.NAMED:
        assert script.sweep_name(w) in existing  # already in the historical configuration set, not recomputed
    assert all(script.sweep_name(w) not in existing for w in script.SWEEP if w not in script.NAMED)


def test_reference_margin_is_the_mean_unit_margin_of_the_top_candidates():
    df = frame()
    assert script.reference_margin(df) == pytest.approx(round(float(df["unit_margin"].mean()), 5))
