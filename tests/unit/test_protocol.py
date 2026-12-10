"""Evaluation protocol (P0-4): customer-index parity populations, early-stopping guard, spent test week."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest
import yaml
from pydantic import ValidationError

from commercerank.config import CONFIG_DIR
from commercerank.evaluation.metrics import evaluate
from commercerank.evaluation.protocol import (
    Protocol,
    ProtocolViolation,
    load_protocol,
    population_digest,
)
from commercerank.evaluation.split import Fold, register_fold_eval_views
from commercerank.ranking.propensity import PropensityParams, train_propensity
from commercerank.ranking.train import RankerParams, load_dataset, train_ranker

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ["f1", "f2"]
SMALL = RankerParams(
    n_estimators=20, learning_rate=0.1, num_leaves=7, min_child_samples=5, n_jobs=1, early_stopping_rounds=5
)


@pytest.fixture(scope="module")
def protocol() -> Protocol:
    return load_protocol()


def raw_config() -> dict:
    return yaml.safe_load((CONFIG_DIR / "evaluation.yaml").read_text())["protocol"]


# ------------------------------------------------------------------------------------------------ configuration
def test_registered_configuration_is_the_approved_one(protocol):
    assert protocol.version == "1.0" and protocol.governance == "retrospective"
    assert protocol.fold == "w01_validation"
    assert (protocol.selection_parity, protocol.reporting_parity) == (0, 1)  # even selects, odd reports
    assert protocol.seeds == [42, 43, 44]
    assert protocol.spent_folds == ["w00_test"]
    assert protocol.rolling_origin.enabled is False  # owner decision C12
    assert protocol.expected.selection.customers + protocol.expected.reporting.customers == 72_019


@pytest.mark.parametrize(
    "change",
    [
        {"reporting_parity": 0},  # both populations even
        {"seeds": [42, 42, 44]},
        {"seeds": []},
        {"spent_folds": []},
        {"governance": "holdout"},  # the split must never be described as an untouched holdout
    ],
)
def test_invalid_configuration_is_rejected(change):
    with pytest.raises(ValidationError):
        Protocol(**{**raw_config(), **change})


# ------------------------------------------------------------------------------------------------ the split
def test_populations_are_disjoint_complete_and_deterministic(protocol):
    idx = np.arange(0, 10_001)
    sel, rep = protocol.mask(idx, "selection"), protocol.mask(idx, "reporting")
    assert not (sel & rep).any()  # no customer in both
    assert (sel | rep).all()  # every customer in one
    assert sel.sum() == 5_001 and rep.sum() == 5_000
    again = load_protocol()
    assert (again.mask(idx, "selection") == sel).all()
    assert [protocol.population_of(i) for i in (0, 1, 2, 3)] == ["selection", "reporting", "selection", "reporting"]


def test_mask_refuses_non_integer_or_negative_indices(protocol):
    with pytest.raises(TypeError):
        protocol.mask(np.array([0.0, 1.0]), "selection")
    with pytest.raises(ValueError):
        protocol.mask(np.array([-1, 2]), "selection")


def test_sql_predicate_agrees_with_the_array_mask_and_rejects_injection(protocol):
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT range AS customer_idx FROM range(1000)")
    for pop in ("selection", "reporting"):
        n_sql = con.execute(f"SELECT count(*) FROM t WHERE {protocol.sql(pop)}").fetchall()[0][0]
        assert n_sql == int(protocol.mask(np.arange(1000), pop).sum()) == 500
    with pytest.raises(ValueError):
        protocol.sql("selection", "customer_idx; DROP TABLE t")


def test_digest_is_order_independent_and_pinned():
    assert population_digest(np.arange(5)) == population_digest(np.array([4, 3, 2, 1, 0, 0]))
    assert (
        population_digest(np.arange(5)) == "281b02b10f5f4997"
    )  # changing the algorithm invalidates registered digests
    assert population_digest(np.arange(5)) != population_digest(np.arange(6))


def test_check_expected_detects_a_changed_customer_index(protocol):
    wrong = np.arange(100)  # not the registered population
    with pytest.raises(ProtocolViolation, match="customer index changed"):
        protocol.check_expected(wrong)


# ------------------------------------------------------------------------------------------------ early stopping
def make_ranking_file(path: Path, n_customers: int = 120, per: int = 10) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for c in range(n_customers):
        sig = rng.normal(size=per)
        lab = (sig + rng.normal(0, 0.5, per) > 0.8).astype(int)
        rows += [(c, a, float(sig[a]), float(rng.normal()), int(lab[a]), int(lab[a])) for a in range(per)]
    pl.DataFrame(
        rows, schema=["customer_idx", "article_idx", *FEATURES, "label", "label_qty"], orient="row"
    ).write_parquet(path)
    return path


def test_load_dataset_population_filter_keeps_whole_customers(tmp_path, protocol):
    f = make_ranking_file(tmp_path / "r.parquet")
    everyone = load_dataset([f], FEATURES)
    sel = load_dataset([f], FEATURES, population="selection")
    rep = load_dataset([f], FEATURES, population="reporting")
    assert sel.population == "selection" and rep.population == "reporting" and everyone.population is None
    assert not set(sel.customer_idx.tolist()) & set(rep.customer_idx.tolist())
    assert len(sel.y) + len(rep.y) == len(everyone.y)
    assert set(sel.customer_idx.tolist()) == set(range(0, 120, 2))  # even customers only
    assert all(g == 10 for g in sel.groups) and len(sel.groups) == 60  # no customer was split


def test_ranker_early_stopping_refuses_the_reporting_population(tmp_path):
    train = load_dataset([make_ranking_file(tmp_path / "t.parquet")], FEATURES)
    reporting = load_dataset([make_ranking_file(tmp_path / "v.parquet")], FEATURES, population="reporting")
    with pytest.raises(ProtocolViolation, match="reporting population"):
        train_ranker(train, reporting, FEATURES, SMALL, log_every=1000)
    unfiltered = load_dataset([make_ranking_file(tmp_path / "u.parquet")], FEATURES)  # contains odd customers
    with pytest.raises(ProtocolViolation):
        train_ranker(train, unfiltered, FEATURES, SMALL, log_every=1000)
    selection = load_dataset([make_ranking_file(tmp_path / "s.parquet")], FEATURES, population="selection")
    assert train_ranker(train, selection, FEATURES, SMALL, log_every=1000).num_trees() > 0


def test_propensity_early_stopping_refuses_the_reporting_population(tmp_path):
    train = load_dataset([make_ranking_file(tmp_path / "t.parquet")], FEATURES)
    unfiltered = load_dataset([make_ranking_file(tmp_path / "u.parquet")], FEATURES)
    small = {"n_estimators": 10, "num_leaves": 7, "min_child_samples": 5, "n_jobs": 1, "early_stopping_rounds": 3}
    with pytest.raises(ProtocolViolation):
        train_propensity(train, unfiltered, FEATURES, PropensityParams(**small), log_every=1000)


def test_message_carries_counts_never_customer_identifiers(tmp_path):
    train = load_dataset([make_ranking_file(tmp_path / "t.parquet")], FEATURES)
    odd = load_dataset([make_ranking_file(tmp_path / "v.parquet")], FEATURES, population="reporting")
    with pytest.raises(ProtocolViolation) as e:
        train_ranker(train, odd, FEATURES, SMALL, log_every=1000)
    assert re.search(r"\d+ rows of the reporting population", str(e.value))


def test_every_early_stopping_script_requests_the_selection_population():
    for name in ("train_ranker.py", "run_ablations.py", "train_propensity.py"):
        assert 'population="selection"' in (ROOT / "scripts" / name).read_text(), name


# --------------------------------------------------------------------------------------- views and the spent week
def tiny_world(tmp_path: Path, fold: Fold) -> duckdb.DuckDBPyConnection:
    d = tmp_path / fold.name
    d.mkdir(parents=True)
    pl.DataFrame(
        {
            "customer_idx": [0, 1, 2, 3],
            "article_idx": [10, 11, 12, 13],
            "quantity": [1] * 4,
            "first_purchase_date": [fold.target_start] * 4,
        }
    ).write_parquet(d / "labels.parquet")
    pl.DataFrame(
        {
            "customer_idx": [0, 1, 2, 3],
            "n_target_articles": [1] * 4,
            "n_target_items": [1] * 4,
            "history_segment": ["active", "active", "cold_start", "recent"],
        }
    ).write_parquet(d / "target_customers.parquet")
    con = duckdb.connect()
    con.execute("CREATE TABLE interactions (t_dat DATE, customer_idx INT, article_idx INT, quantity INT)")
    con.execute("CREATE TABLE transactions (t_dat DATE, customer_idx INT, article_idx INT, price DOUBLE)")
    return con


VAL = Fold("w01_validation", "validation", 1, date(2020, 9, 8), date(2020, 9, 9), date(2020, 9, 15))
TEST = Fold("w00_test", "test", 0, date(2020, 9, 15), date(2020, 9, 16), date(2020, 9, 22))


def test_population_restricts_targets_and_labels_and_default_is_unchanged(tmp_path):
    con = tiny_world(tmp_path, VAL)
    register_fold_eval_views(con, tmp_path, VAL)  # no population: legacy behaviour, everyone
    assert con.execute("SELECT count(*) FROM fold_targets").fetchall()[0][0] == 4
    register_fold_eval_views(con, tmp_path, VAL, population="reporting")
    assert con.execute("SELECT list(customer_idx ORDER BY customer_idx) FROM fold_targets").fetchall()[0][0] == [1, 3]
    assert con.execute("SELECT list(customer_idx ORDER BY customer_idx) FROM fold_labels").fetchall()[0][0] == [1, 3]
    register_fold_eval_views(con, tmp_path, VAL, population="selection")
    assert con.execute("SELECT list(customer_idx ORDER BY customer_idx) FROM fold_targets").fetchall()[0][0] == [0, 2]


def test_metrics_are_computed_over_the_chosen_population_only(tmp_path):
    con = tiny_world(tmp_path, VAL)
    register_fold_eval_views(con, tmp_path, VAL, population="reporting")
    con.execute("CREATE TABLE recs AS SELECT * FROM (VALUES (1, 11, 1), (3, 99, 1)) t(customer_idx, article_idx, rank)")
    out = evaluate(con, "2020-09-08", "recs", k=12)
    assert out["n_customers"] == 2 and out["map"] == pytest.approx(0.5)  # customer 1 hit, customer 3 miss
    con.execute("INSERT INTO recs VALUES (0, 10, 1)")  # a selection customer sneaks into the recommendations
    with pytest.raises(ValueError, match="outside the evaluation population"):
        evaluate(con, "2020-09-08", "recs", k=12)


def test_spent_test_week_is_refused_by_name_and_by_role(tmp_path):
    con = tiny_world(tmp_path, TEST)
    with pytest.raises(ProtocolViolation, match="spent test week"):
        register_fold_eval_views(con, tmp_path, TEST)
    with pytest.raises(ProtocolViolation):
        register_fold_eval_views(con, tmp_path, TEST, population="reporting")
    renamed = Fold("w99_future", "test", 0, TEST.cutoff, TEST.target_start, TEST.target_end)
    with pytest.raises(ProtocolViolation):  # any fold with role "test" is reserved
        register_fold_eval_views(con, tmp_path, renamed)
    register_fold_eval_views(con, tmp_path, TEST, allow_spent=True)  # explicit historical escape hatch only
