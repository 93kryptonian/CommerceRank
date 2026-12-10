"""Leakage checks on the materialised real folds (skipped when absent)."""

from __future__ import annotations

import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold, load_split_config, make_folds, resolve_reference_date

s = get_settings()
SPLITS = s.paths.features_dir / "splits"
pytestmark = [pytest.mark.data, pytest.mark.skipif(not SPLITS.exists(), reason="splits not built")]


@pytest.fixture(scope="module")
def con():
    c = connect()
    register_processed_views(c, s)
    return c


def test_materialised_folds_match_config(con):
    cfg = load_split_config()
    expected = {f.name: f for f in make_folds(resolve_reference_date(con, cfg), cfg)}
    found = {p.name: load_fold(SPLITS, p.name) for p in SPLITS.iterdir() if p.is_dir()}
    assert found == expected


# The spent test week (w00_test) is never read again (operating agreement), so its labels are not re-checked here.
@pytest.mark.parametrize(
    "name", sorted(p.name for p in SPLITS.iterdir() if p.is_dir() and p.name != "w00_test") if SPLITS.exists() else []
)
def test_fold_labels_and_population(con, name):
    f = load_fold(SPLITS, name)
    d = SPLITS / name
    lab, tc = f"read_parquet('{d / 'labels.parquet'}')", f"read_parquet('{d / 'target_customers.parquet'}')"
    lo, hi = con.execute(f"SELECT min(first_purchase_date), max(first_purchase_date) FROM {lab}").fetchall()[0]
    assert f.target_start <= lo and hi <= f.target_end
    # population == distinct label customers, and cold-start iff no history before cutoff
    assert con.execute(
        f"SELECT (SELECT count(DISTINCT customer_idx) FROM {lab}) = (SELECT count(*) FROM {tc})"
    ).fetchall()[0][0]
    bad = con.execute(
        f"SELECT count(*) FROM {tc} WHERE (history_segment = 'cold_start') <> (hist_baskets = 0)"
    ).fetchall()[0][0]
    assert bad == 0


def test_leakage_canary_full_data_beats_history_only(con):
    """A popularity ranker given the target week must score higher than one limited to history.

    If this ever stops holding, either the canary or the fold views stopped doing their job. Runs on a training fold:
    the fold-view mechanism is the same for every fold, and the spent test week (w00_test) must not be read again.
    """
    from commercerank.evaluation.split import register_fold_views

    f = load_fold(SPLITS, "w02_train")
    register_fold_views(con, f, with_labels=True)

    def hit_rate(src: str) -> float:
        return con.execute(
            f"""WITH top AS (SELECT article_idx FROM {src}
                            WHERE t_dat > (SELECT max(t_dat) FROM {src}) - 7
                            GROUP BY 1 ORDER BY sum(quantity) DESC, article_idx LIMIT 12)
                SELECT avg((article_idx IN (SELECT article_idx FROM top))::INT) FROM fold_labels"""
        ).fetchall()[0][0]

    # "leaky" sees the fold's target week (data up to target_end, nothing later): its last 7 days ARE the target week
    leaky_src = f"(SELECT * FROM interactions WHERE t_dat <= DATE '{f.target_end.isoformat()}') AS upto_target"
    clean, leaky = hit_rate("hist_interactions"), hit_rate(leaky_src)
    assert leaky > clean * 1.05
