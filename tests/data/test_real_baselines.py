"""Pins the baseline pipeline on the real validation fold (skipped when data/splits are absent)."""

from __future__ import annotations

import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.metrics import evaluate
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.retrieval.baselines import BaselineSpec, build_recs

s = get_settings()
SPLITS = s.paths.features_dir / "splits"
pytestmark = [pytest.mark.data, pytest.mark.skipif(not SPLITS.exists(), reason="splits not built")]


@pytest.fixture(scope="module")
def scores():
    con = connect()
    register_processed_views(con, s)
    fold = load_fold(SPLITS, "w01_validation")
    register_fold_eval_views(con, SPLITS, fold)
    out = {}
    for name, spec in {
        "global_all": BaselineSpec("global_all"),
        "decay": BaselineSpec("decay", {"half_life": 7}),
        "repurchase": BaselineSpec("repurchase", {"half_life": 3}),
    }.items():
        build_recs(con, fold, spec, 12)
        out[name] = evaluate(con, fold.cutoff.isoformat())
    return out


def test_expected_ordering_and_magnitudes(scores):
    # Recent popularity beats all-time popularity; repurchase beats both by a wide margin.
    assert scores["global_all"]["map"] < scores["decay"]["map"] < scores["repurchase"]["map"]
    assert scores["repurchase"]["map"] > 2 * scores["decay"]["map"]
    # Pin magnitudes (observed: 0.0034 / 0.0066 / 0.0245) with generous tolerance for pipeline regressions.
    assert 0.002 < scores["global_all"]["map"] < 0.006
    assert 0.004 < scores["decay"]["map"] < 0.010
    assert 0.015 < scores["repurchase"]["map"] < 0.035


def test_scores_are_not_suspiciously_high(scores):
    """A leak would push MAP@12 of simple baselines far above ~3%."""
    assert all(v["map"] < 0.05 for v in scores.values())


def test_full_lists_and_coverage_bounds(scores):
    for v in scores.values():
        assert v["customers_with_recs"] == 1.0
        assert 0.0 <= v["catalog_coverage"] <= 1.0
        assert 0.0 <= v["stale_slot_share"] <= 1.0


def _rec_fingerprint(threads: int, spec: BaselineSpec, fold_name: str) -> tuple[int, str]:
    con = connect()
    con.execute(f"SET threads = {threads}")
    register_processed_views(con, s)
    fold = load_fold(SPLITS, fold_name)
    register_fold_eval_views(con, SPLITS, fold)
    build_recs(con, fold, spec, 12)
    n, h = con.execute("SELECT count(*), sum(hash(customer_idx, article_idx, rank)::HUGEINT) FROM recs").fetchall()[0]
    return n, str(h)


@pytest.mark.parametrize(
    "spec",
    [
        BaselineSpec("repurchase", {"half_life": 3}),
        BaselineSpec("repurchase", {"half_life": 7}),
        BaselineSpec("category", {"half_life": 2, "profile_days": 365, "n_types": 3}),
        BaselineSpec("decay", {"half_life": 7}),
    ],
    ids=lambda sp: sp.name,
)
@pytest.mark.parametrize("fold_name", ["w05_train", "w03_train"])
def test_recommendations_do_not_depend_on_thread_count(spec, fold_name):
    """Ties between mathematically equal scores must break by article_idx, never by float summation noise."""
    assert _rec_fingerprint(1, spec, fold_name) == _rec_fingerprint(8, spec, fold_name)
