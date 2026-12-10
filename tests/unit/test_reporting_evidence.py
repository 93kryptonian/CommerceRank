"""Reporting-population evidence (P0-5): baseline lists rebuilt from stored candidate ranks (synthetic data only)."""

from __future__ import annotations

import numpy as np
import polars as pl

from commercerank.evaluation import reporting_evidence as re_

POP = {r: 100 + r for r in range(1, 31)}  # popularity rank -> article, the same list for everybody


def _rows(customer: int, own: list[int], als: list[int], pop_depth: int = 30) -> list[dict]:
    """One customer's candidate pool: popularity ranks 1..pop_depth, own articles, ALS articles."""
    rows: dict[int, dict] = {}

    def row(a: int) -> dict:
        return rows.setdefault(
            a, {"customer_idx": customer, "article_idx": a, "rep_rank": None, "als_rank": None, "pop_rank": None}
        )

    for r in range(1, pop_depth + 1):
        row(POP[r])["pop_rank"] = r
    for r, a in enumerate(own, 1):
        row(a)["rep_rank"] = r
    for r, a in enumerate(als, 1):
        row(a)["als_rank"] = r
    return [{**v, "final_rank": i + 1} for i, v in enumerate(rows.values())]


def _cand(drop_als_rank: int | None = None) -> pl.DataFrame:
    rows = _rows(1, own=[POP[2], 200, 201], als=list(range(300, 315))) + _rows(3, own=[], als=[])
    df = pl.DataFrame(rows, schema_overrides={c: pl.Int64 for c in ("rep_rank", "als_rank", "pop_rank")})
    if drop_als_rank is not None:  # a source whose rank 3 is missing from the stored pool
        df = df.filter(~((pl.col("customer_idx") == 1) & (pl.col("als_rank") == drop_als_rank)))
    return df


def _articles(lists: pl.DataFrame, customer: int) -> list[int]:
    return lists.filter(pl.col("customer_idx") == customer).sort("rank")["article_idx"].to_list()


def test_popularity_is_the_same_top_k_for_everybody():
    lists = re_.baseline_lists(_cand())
    expected = [POP[r] for r in range(1, 13)]
    assert _articles(lists["popularity"], 1) == expected == _articles(lists["popularity"], 3)


def test_repurchase_is_own_articles_then_popularity_without_duplicates():
    lists = re_.baseline_lists(_cand())
    a = _articles(lists["repurchase"], 1)
    # own articles in repurchase rank order (102 is both own and the rank-2 popular article), then the rest of the
    # popularity list in rank order
    assert a[:3] == [POP[2], 200, 201]
    assert a[3:] == [POP[r] for r in (1, 3, 4, 5, 6, 7, 8, 9, 10)]
    assert len(a) == len(set(a)) == 12


def test_customer_without_history_gets_the_popularity_list():
    lists = re_.baseline_lists(_cand())
    expected = [POP[r] for r in range(1, 13)]
    assert _articles(lists["repurchase"], 3) == expected
    assert _articles(lists["ALS"], 3) == expected  # no ALS recommendations: the report's own SQL pads with popularity


def test_als_is_its_own_top_k_then_popularity():
    lists = re_.baseline_lists(_cand())
    assert _articles(lists["ALS"], 1) == list(range(300, 312))


def test_hybrid_is_the_fused_order():
    lists = re_.baseline_lists(_cand())
    top = _cand().filter(pl.col("customer_idx") == 1).sort("final_rank").head(12)["article_idx"].to_list()
    assert _articles(lists["hybrid"], 1) == top


def test_ranks_are_one_to_k_unique_and_complete():
    for lst in re_.baseline_lists(_cand()).values():
        assert lst["rank"].min() == 1 and lst["rank"].max() == 12
        assert lst.group_by("customer_idx").len()["len"].to_list() == [12, 12]
        assert lst.select("customer_idx", "rank").unique().height == lst.height


def test_structure_check_passes_on_a_clean_pool():
    s = re_.rank_structure(_cand())
    assert s["ok"] and s["customers"] == 2 and s["duplicate_keys"] == 0


def test_structure_check_flags_a_gap_in_a_source_prefix():
    s = re_.rank_structure(_cand(drop_als_rank=3))
    assert not s["ok"] and s["als_prefix_defects"]["prefix_gaps"] == 1


def test_structure_check_flags_a_shallow_popularity_prefix():
    df = pl.DataFrame(
        _rows(1, own=[200], als=[300], pop_depth=20),
        schema_overrides={c: pl.Int64 for c in ("rep_rank", "als_rank", "pop_rank")},
    )
    assert not re_.rank_structure(df)["ok"]


def test_missing_columns_are_refused():
    import pytest

    with pytest.raises(ValueError):
        re_.baseline_lists(_cand().drop("als_rank"))


def test_lists_equal_is_order_insensitive_and_strict():
    a = re_.baseline_lists(_cand())["repurchase"]
    assert re_.lists_equal(a, a.reverse())
    assert not re_.lists_equal(a, a.with_columns(pl.col("article_idx") + (pl.col("rank") == 12).cast(pl.Int64)))


def test_snapshot_is_the_seed_average_in_gate_format():
    ap = [np.array([0.0, 0.2, 0.4, 0.2]), np.array([0.2, 0.2, 0.0, 0.2])]
    seg = np.array(["a", "a", "b", "b"])
    snap = re_.make_snapshot(
        variant="none", fold="w01_validation", n_customers=4, ap_by_seed=ap, segments=seg,
        recall200_by_seed=[0.3, 0.5], coverage_by_seed=[0.4, 0.6], stale_by_seed=[0.0, 0.002], lists_complete=1.0,
        best_baseline_map_12=0.1, ci=(0.05, 0.25),
    )  # fmt: skip
    # seed-averaged AP per customer = [0.1, 0.2, 0.2, 0.2]
    assert abs(snap["map_12"] - 0.175) < 1e-12
    assert abs(snap["segments"]["a"] - 0.15) < 1e-12 and abs(snap["segments"]["b"] - 0.2) < 1e-12
    assert abs(snap["recall_200"] - 0.4) < 1e-12 and abs(snap["stale_slot_share"] - 0.001) < 1e-12
    from commercerank.mlops.gate import snapshot

    m = {"map_12": 1, "map_12_ci": [0, 1], "recall_200": 1, "lists_complete": 1, "n_customers": 1}
    report = {
        "fold": "f",
        "summary": {"M": m, "base": {**m, "map_12": 0.5}},
        "exposure": {"M": {"catalog_coverage": 1, "stale_slot_share": 0}},
        "segments": {"M": {"s": {"map_12": 1}}},
    }
    assert set(snapshot(report, "M")) <= set(snap)  # every field the gate reads is present
