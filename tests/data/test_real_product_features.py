"""Product features on the real dataset (skipped when features/splits are absent)."""

from __future__ import annotations

import json

import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.features.customer import load_feature_config
from commercerank.features.product import (
    build_product_features,
    feature_columns,
    signal_table,
    validate_product_features,
)
from commercerank.retrieval.baselines import BaselineSpec, build_recs

s = get_settings()
CFG = load_feature_config()
SPLITS = s.paths.features_dir / "splits"
FEATS = s.paths.features_dir / "product_features"
VAL = "w01_validation"
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not (FEATS / VAL / "product_features.parquet").exists(), reason="product features not built"),
]


@pytest.fixture(scope="module")
def con():
    c = connect()
    register_processed_views(c, s)
    return c


def test_every_fold_has_features_with_catalogue_columns_and_meta():
    for name in sorted(p.name for p in SPLITS.iterdir() if p.is_dir()):
        meta = json.loads((FEATS / name / "meta.json").read_text())
        assert meta["feature_version"] == CFG.product_feature_version
        assert meta["columns"] == feature_columns(CFG.product)
        assert meta["cutoff"] == load_fold(SPLITS, name).cutoff.isoformat()


def test_contract_holds_on_validation_fold(con):
    fold = load_fold(SPLITS, VAL)
    checks = validate_product_features(con, CFG.product, FEATS / VAL / "product_features.parquet", fold.cutoff)
    assert [k for k, ok in checks.items() if not ok] == []


def test_coverage_matches_independent_unseen_article_share(con):
    """Label pairs on articles without features must equal Sprint 1's 'unseen article' share (computed separately)."""
    sg = signal_table(con, FEATS / VAL / "product_features.parquet", SPLITS / VAL / "labels.parquet")
    unseen = json.loads((SPLITS / VAL / "fold.json").read_text())["stats"]["share_label_pairs_unseen_article"]
    assert sg["label_pairs_on_articles_with_features"] == pytest.approx(1 - unseen, abs=1e-9)


def test_decayed_popularity_feature_reproduces_the_baseline_ranking(con):
    """The feature and the Sprint 1 decay baseline are two implementations of the same score."""
    fold = load_fold(SPLITS, VAL)
    register_fold_eval_views(con, SPLITS, fold)
    build_recs(con, fold, BaselineSpec("decay", {"half_life": 7}), 12)
    baseline = {
        r[0]
        for r in con.execute(
            "SELECT article_idx FROM recs WHERE customer_idx = (SELECT min(customer_idx) FROM recs)"
        ).fetchall()
    }
    feat = FEATS / VAL / "product_features.parquet"
    top = {
        r[0]
        for r in con.execute(
            f"SELECT article_idx FROM read_parquet('{feat}') ORDER BY pop_decay_hl7 DESC, article_idx LIMIT 12"
        ).fetchall()
    }
    assert top == baseline


def test_features_do_not_depend_on_data_after_the_cutoff(tmp_path):
    """Replace every post-cutoff row with extreme values; the features must come out identical."""
    fold = load_fold(SPLITS, "w55_train")
    cut = f"DATE '{fold.cutoff.isoformat()}'"
    base = connect()
    register_processed_views(base, s)
    build_product_features(base, fold.cutoff, CFG.product, tmp_path / "a.parquet")

    tampered = connect()
    register_processed_views(tampered, s)
    ix = f"read_parquet('{s.processed_interactions_dir}/**/*.parquet', hive_partitioning = true)"
    tx = f"read_parquet('{s.processed_transactions_dir}/**/*.parquet', hive_partitioning = true)"
    tampered.execute(
        f"""CREATE OR REPLACE VIEW interactions AS
            SELECT * REPLACE (CASE WHEN t_dat > {cut} THEN quantity * 100 ELSE quantity END AS quantity,
                              CASE WHEN t_dat > {cut} THEN revenue * 50 ELSE revenue END AS revenue,
                              CASE WHEN t_dat > {cut} THEN customer_idx + 7 ELSE customer_idx END AS customer_idx)
            FROM {ix}"""
    )
    tampered.execute(
        f"""CREATE OR REPLACE VIEW transactions AS
            SELECT * REPLACE (CASE WHEN t_dat > {cut} THEN price * 50 ELSE price END AS price) FROM {tx}"""
    )
    build_product_features(tampered, fold.cutoff, CFG.product, tmp_path / "b.parquet")
    a, b = (f"read_parquet('{tmp_path / n}')" for n in ("a.parquet", "b.parquet"))
    diff = base.execute(
        f"""SELECT count(*) FROM ((SELECT * FROM {a} EXCEPT SELECT * FROM {b})
                               UNION ALL (SELECT * FROM {b} EXCEPT SELECT * FROM {a}))"""
    ).fetchall()[0][0]
    assert diff == 0


def test_recent_sales_and_freshness_carry_signal(con):
    sg = signal_table(con, FEATS / VAL / "product_features.parquet", SPLITS / VAL / "labels.parquet")
    sales = [b["mean_next_buyers"] for b in sg["buckets"]["sales_7d"]]
    fresh = [b["share_selling"] for b in sg["buckets"]["days_since_first_sale"]]
    assert sales == sorted(sales)  # more sales last week -> more buyers next week
    assert fresh == sorted(fresh, reverse=True)  # newer articles are likelier to keep selling
    assert sg["buckets"]["sales_7d"][-1]["share_selling"] > 0.95
