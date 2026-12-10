from __future__ import annotations

from datetime import date

import duckdb
import pytest

from commercerank.evaluation.split import (
    Fold,
    FoldSpec,
    SegmentSpec,
    SplitConfig,
    assert_no_future,
    load_split_config,
    make_folds,
    materialize_fold,
    register_fold_views,
    validate_folds,
)

REF = date(2020, 9, 22)


def cfg(*specs: tuple[int, str]) -> SplitConfig:
    return SplitConfig(folds=[FoldSpec(target_week=w, role=r) for w, r in specs])


# --------------------------------------------------------------------------- fold construction
def test_project_config_folds():
    folds = make_folds(REF, load_split_config())
    by_name = {f.name: f for f in folds}
    test = by_name["w00_test"]
    assert (test.cutoff, test.target_start, test.target_end) == (date(2020, 9, 15), date(2020, 9, 16), REF)
    val = by_name["w01_validation"]
    assert (val.cutoff, val.target_start, val.target_end) == (date(2020, 9, 8), date(2020, 9, 9), date(2020, 9, 15))
    assert [f.cutoff for f in folds] == sorted(f.cutoff for f in folds)
    assert all((f.target_end - f.target_start).days == 6 for f in folds)
    assert all(f.target_start.weekday() == 2 for f in folds)  # Wednesday


def test_windows_tile_without_gaps_or_overlap():
    folds = make_folds(REF, cfg((0, "test"), (1, "validation"), (2, "train"), (3, "train")))
    for a, b in zip(folds, folds[1:], strict=False):
        assert (b.target_start - a.target_end).days == 1


@pytest.mark.parametrize(
    "specs",
    [
        ((0, "train"), (1, "validation")),  # train after validation
        ((1, "test"), (0, "validation")),  # validation after test
        ((0, "train"), (2, "test")),  # train after test
    ],
)
def test_role_ordering_enforced(specs):
    with pytest.raises(ValueError, match="must end before"):
        make_folds(REF, cfg(*specs))


def test_overlapping_and_duplicate_folds_rejected():
    f = Fold("a", "train", 1, date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 8))
    g = Fold("b", "train", 1, date(2020, 1, 4), date(2020, 1, 5), date(2020, 1, 11))
    with pytest.raises(ValueError, match="Overlapping"):
        validate_folds([f, g])
    with pytest.raises(ValueError, match="Duplicate"):
        make_folds(REF, cfg((1, "train"), (1, "train")))


# --------------------------------------------------------------------------- views & labels
@pytest.fixture
def con():
    """Synthetic interactions around a fold with cutoff 2020-09-08 (target 09-09..09-15).

    customer 0: active (bought 09-01), re-buys article 0 in target, also buys article 1
    customer 1: lapsed (last bought 2020-03-01), buys article 2 in target
    customer 2: cold start (no history), buys a brand-new article 3 in target
    customer 3: history only, nothing in target -> not in evaluation population
    one purchase after the target window (09-16) must be ignored
    """
    c = duckdb.connect()
    c.execute(
        """
        CREATE TABLE interactions AS SELECT * FROM (VALUES
            (DATE '2020-09-01', 0, 0, 1), (DATE '2020-09-10', 0, 0, 2), (DATE '2020-09-12', 0, 1, 1),
            (DATE '2020-03-01', 1, 5, 1), (DATE '2020-09-15', 1, 2, 1),
            (DATE '2020-09-09', 2, 3, 1),
            (DATE '2020-09-05', 3, 2, 1),
            (DATE '2020-09-16', 3, 4, 1)
        ) t(t_dat, customer_idx, article_idx, quantity)
        """
    )
    c.execute("CREATE TABLE transactions AS SELECT t_dat, customer_idx, article_idx FROM interactions")
    return c


FOLD = Fold("w01_validation", "validation", 1, date(2020, 9, 8), date(2020, 9, 9), date(2020, 9, 15))


def test_history_views_respect_cutoff(con):
    register_fold_views(con, FOLD)
    assert con.execute("SELECT max(t_dat) FROM hist_interactions").fetchall()[0][0] == date(2020, 9, 5)
    assert con.execute("SELECT count(*) FROM hist_transactions").fetchall()[0][0] == 3
    assert_no_future(con, "hist_interactions", FOLD.cutoff)
    with pytest.raises(duckdb.CatalogException):
        con.execute("SELECT * FROM fold_labels")  # labels hidden unless requested


def test_assert_no_future_detects_leakage(con):
    with pytest.raises(AssertionError, match="Leakage"):
        assert_no_future(con, "interactions", FOLD.cutoff)


def test_labels_only_from_target_window(con):
    register_fold_views(con, FOLD, with_labels=True)
    rows = con.execute("SELECT customer_idx, article_idx, quantity FROM fold_labels ORDER BY 1, 2").fetchall()
    assert rows == [(0, 0, 2), (0, 1, 1), (1, 2, 1), (2, 3, 1)]  # 09-16 purchase excluded


def test_materialize_fold_segments_and_stats(con, tmp_path):
    stats = materialize_fold(con, FOLD, SegmentSpec(), tmp_path)
    path = tmp_path / FOLD.name / "target_customers.parquet"
    seg = dict(con.execute(f"SELECT customer_idx, history_segment FROM read_parquet('{path}')").fetchall())
    assert seg == {0: "active", 1: "lapsed", 2: "cold_start"}  # customer 3 has no target purchases
    assert stats["target_customers"] == 3
    assert stats["label_pairs"] == 4
    assert stats["label_pairs_repurchase"] == 1  # customer 0 / article 0
    assert stats["label_pairs_unseen_article"] == 2  # articles 1 and 3 never sold before cutoff
    assert (tmp_path / FOLD.name / "fold.json").exists()
