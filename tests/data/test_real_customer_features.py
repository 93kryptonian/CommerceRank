"""Customer features on the real dataset (skipped when features/splits are absent)."""

from __future__ import annotations

import json

import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold
from commercerank.features.customer import (
    build_customer_features,
    feature_columns,
    load_feature_config,
    signal_table,
    validate_customer_features,
)

s = get_settings()
CFG = load_feature_config()
SPLITS = s.paths.features_dir / "splits"
FEATS = s.paths.features_dir / "customer_features"
VAL = "w01_validation"
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not (FEATS / VAL / "customer_features.parquet").exists(), reason="features not built"),
]


@pytest.fixture(scope="module")
def con():
    c = connect()
    register_processed_views(c, s)
    return c


def test_every_fold_has_features_with_catalogue_columns_and_meta():
    folds = sorted(p.name for p in SPLITS.iterdir() if p.is_dir())
    for name in folds:
        meta = json.loads((FEATS / name / "meta.json").read_text())
        assert meta["feature_version"] == CFG.feature_version
        assert meta["columns"] == feature_columns(CFG.customer)
        assert meta["cutoff"] == load_fold(SPLITS, name).cutoff.isoformat()


def test_contract_holds_on_validation_fold(con):
    fold = load_fold(SPLITS, VAL)
    checks = validate_customer_features(con, CFG.customer, FEATS / VAL / "customer_features.parquet", fold.cutoff)
    assert [k for k, ok in checks.items() if not ok] == []


def test_vocabulary_covers_the_catalogue(con):
    ig = {r[0] for r in con.execute("SELECT DISTINCT index_group_name FROM articles").fetchall()}
    assert ig <= set(CFG.customer.index_groups.values())
    other = con.execute(
        f"""SELECT sum(quantity) FILTER (WHERE a.product_group_name NOT IN
                   ({", ".join(repr(v) for v in CFG.customer.product_groups.values())})) / sum(quantity)
            FROM interactions i JOIN articles a USING (article_idx)"""
    ).fetchall()[0][0]
    assert other < 0.01  # the explicit product groups explain >99% of purchases


def test_features_do_not_depend_on_data_after_the_cutoff(tmp_path):
    """Replace every post-cutoff row with extreme values; the features must come out byte-identical."""
    name = "w55_train"  # smallest history -> fastest
    fold = load_fold(SPLITS, name)
    cut = f"DATE '{fold.cutoff.isoformat()}'"

    base = connect()
    register_processed_views(base, s)
    build_customer_features(base, fold.cutoff, CFG.customer, tmp_path / "a.parquet")

    tampered = connect()
    register_processed_views(tampered, s)  # registers `articles` (static) and the untouched views
    ix = f"read_parquet('{s.processed_interactions_dir}/**/*.parquet', hive_partitioning = true)"
    tx = f"read_parquet('{s.processed_transactions_dir}/**/*.parquet', hive_partitioning = true)"
    tampered.execute(
        f"""CREATE OR REPLACE VIEW interactions AS
            SELECT * REPLACE (CASE WHEN t_dat > {cut} THEN quantity * 100 ELSE quantity END AS quantity,
                              CASE WHEN t_dat > {cut} THEN revenue * 50 ELSE revenue END AS revenue,
                              CASE WHEN t_dat > {cut} THEN 99 ELSE article_idx END AS article_idx)
            FROM {ix}"""
    )
    tampered.execute(
        f"""CREATE OR REPLACE VIEW transactions AS
            SELECT * REPLACE (CASE WHEN t_dat > {cut} THEN price * 50 ELSE price END AS price) FROM {tx}"""
    )
    build_customer_features(tampered, fold.cutoff, CFG.customer, tmp_path / "b.parquet")

    diff = base.execute(
        f"""SELECT count(*) FROM ((SELECT * FROM read_parquet('{tmp_path / "a.parquet"}')
                                   EXCEPT SELECT * FROM read_parquet('{tmp_path / "b.parquet"}'))
                                  UNION ALL
                                  (SELECT * FROM read_parquet('{tmp_path / "b.parquet"}')
                                   EXCEPT SELECT * FROM read_parquet('{tmp_path / "a.parquet"}')))"""
    ).fetchall()[0][0]
    assert diff == 0


def test_recency_and_frequency_carry_signal(con):
    """Next-week purchase rate must fall steeply with days since last purchase and rise with basket count."""
    sg = signal_table(con, FEATS / VAL / "customer_features.parquet", SPLITS / VAL / "labels.parquet")
    rec = [b["buy_rate"] for b in sg["buckets"]["days_since_last"]]
    frq = [b["buy_rate"] for b in sg["buckets"]["n_baskets"]]
    assert rec == sorted(rec, reverse=True) and rec[0] > 3 * sg["base_rate"]
    assert frq == sorted(frq) and frq[-1] > 2 * sg["base_rate"]
    assert 0.01 < sg["base_rate"] < 0.15  # ~5% of customers buy in any given week (EDA)
