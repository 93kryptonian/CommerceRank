from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from commercerank.reranking.strategies import RerankConfig, blended_score, rerank, violations

# article, relevance, propensity, unit margin, promoted, inventory, product code, product type
ROWS = [
    (1, 9, 0.100, 0.010, False, "in_stock", "P1", 1),
    (2, 8, 0.090, 0.030, False, "in_stock", "P1", 1),  # another colour of article 1
    (3, 7, 0.080, 0.020, True, "in_stock", "P2", 1),
    (4, 6, 0.070, 0.050, False, "out_of_stock", "P3", 2),
    (5, 5, 0.060, 0.040, False, "low_stock", "P4", 2),
    (6, 4, 0.050, 0.010, True, "in_stock", "P5", 2),
    (7, 3, 0.041, 0.060, True, "in_stock", "P6", 3),
    (8, 2, 0.030, 0.020, False, "in_stock", "P7", 3),
]
COLS = [
    "article_idx",
    "relevance_score",
    "propensity",
    "unit_margin",
    "promotion_flag",
    "inventory_status",
    "product_code",
    "product_type_no",
]
LOOSE = dict(max_low_stock=99, max_per_product_code=99, max_per_product_type=99, max_promoted=99, pool=99)


def frame(customers: int = 1) -> pl.DataFrame:
    parts = [
        pl.DataFrame(ROWS, schema=COLS, orient="row").with_columns(pl.lit(c).alias("customer_idx"))
        for c in range(customers)
    ]
    return pl.concat(parts).with_columns((pl.col("relevance_score") > 6).cast(pl.Int8).alias("label"))


def articles(top: pl.DataFrame, customer: int = 0) -> list[int]:
    return top.filter(pl.col("customer_idx") == customer).sort("rank")["article_idx"].to_list()


def test_unconstrained_orders():
    cfg = RerankConfig(k=3)
    assert articles(rerank(frame(), "relevance", cfg)[0]) == [1, 2, 3]
    assert articles(rerank(frame(), "propensity", cfg)[0]) == [1, 2, 3]
    # expected value: article 4 (0.0035), 2 (0.0027), 7 (0.00246); the unconstrained value order happily shows an out-of-stock article
    assert articles(rerank(frame(), "value", cfg)[0]) == [4, 2, 7]


def test_constraints_hand_computed():
    cfg = RerankConfig(k=3, pool=99, max_per_product_code=1, max_per_product_type=2, max_promoted=1, max_low_stock=3)
    top, diag = rerank(frame(), "constrained_relevance", cfg)
    # 1 ok; 2 blocked (same product); 3 ok (first promoted); 4 out of stock; 5 ok
    assert articles(top) == [1, 3, 5] and diag["relaxed_customers"] == 0
    bal, _ = rerank(
        frame(), "balanced", RerankConfig(k=3, margin_weight=1.0, reference_margin=0.02, **{**LOOSE, "max_promoted": 1})
    )
    # value order 4 (out of stock, never), 2, 7 (promoted: the only one allowed), 5 ...
    assert articles(bal) == [2, 7, 5]


def test_each_hard_and_soft_rule_on_its_own():
    base = dict(k=4, margin_weight=1.0, reference_margin=0.02, **LOOSE)
    assert 4 not in articles(
        rerank(frame(), "balanced", RerankConfig(**base))[0]
    )  # out of stock is excluded by default
    assert 4 in articles(rerank(frame(), "balanced", RerankConfig(**{**base, "exclude_out_of_stock": False}))[0])
    no_low, _ = rerank(frame(), "balanced", RerankConfig(**{**base, "max_low_stock": 0}))
    assert 5 not in articles(no_low)
    one_per_type, _ = rerank(frame(), "balanced", RerankConfig(**{**base, "k": 3, "max_per_product_type": 1}))
    types = frame().filter(pl.col("article_idx").is_in(articles(one_per_type)))["product_type_no"].to_list()
    assert len(articles(one_per_type)) == 3 and len(set(types)) == 3  # one article per product type
    one_per_code, _ = rerank(frame(), "constrained_relevance", RerankConfig(**{**base, "max_per_product_code": 1}))
    assert not ({1, 2} <= set(articles(one_per_code)))  # two colours of one product never appear together


def test_margin_weight_interpolates_between_propensity_and_value_order():
    loose = dict(k=3, reference_margin=0.02, **LOOSE)
    assert articles(rerank(frame(), "balanced", RerankConfig(margin_weight=0.0, **loose))[0]) == [
        1,
        2,
        3,
    ]  # propensity order (4 is out of stock)
    assert articles(rerank(frame(), "balanced", RerankConfig(margin_weight=1.0, **loose))[0]) == [
        2,
        7,
        5,
    ]  # value order without article 4
    p, m = np.array([0.1, 0.2]), np.array([0.01, 0.04])
    assert np.allclose(blended_score(p, m, 0.0, 0.02), p) and np.allclose(blended_score(p, m, 1.0, 0.02), p * m / 0.02)
    assert (blended_score(p, np.array([0.0, 0.0]), 5.0, 0.02) >= 0).all()  # never negative, even with a huge weight


def test_relevance_threshold_limits_the_pool_and_short_lists_are_counted():
    top, diag = rerank(frame(), "balanced", RerankConfig(k=3, **{**LOOSE, "pool": 2}))
    assert set(articles(top)) <= {1, 2} and len(articles(top)) == 2  # only the two most relevant articles are eligible
    assert diag["relaxed_customers"] == 1 and violations(top, RerankConfig(k=3, **LOOSE))["short_lists"] == 1


def test_relaxation_fills_the_list_but_never_with_out_of_stock_articles():
    cfg = RerankConfig(k=5, pool=99, max_per_product_type=1, max_low_stock=3, max_per_product_code=99, max_promoted=99)
    top, diag = rerank(frame(), "constrained_relevance", cfg)
    got = articles(top)
    assert diag["relaxed_customers"] == 1 and len(got) == 5 and len(set(got)) == 5 and 4 not in got
    assert got[:3] == [1, 5, 7]  # one article per type first, then relaxed fill in relevance order


def test_violations_detects_what_the_constraints_prevent():
    cfg = RerankConfig(k=4, pool=99, max_per_product_code=1, max_per_product_type=2, max_promoted=1, max_low_stock=1)
    plain, _ = rerank(frame(), "relevance", cfg)  # relevance top 4 = articles 1, 2, 3, 4
    assert violations(plain, cfg) == {
        "out_of_stock": 1,
        "low_stock": 0,
        "promoted": 0,
        "product_code": 1,
        "product_type": 1,
        "short_lists": 0,
    }
    constrained, diag = rerank(frame(), "constrained_relevance", cfg)
    assert articles(constrained) == [1, 3, 5, 8] and diag["relaxed_customers"] == 0
    assert sum(violations(constrained, cfg).values()) == 0


def test_multiple_customers_are_independent_and_output_is_well_formed():
    cfg = RerankConfig(k=3, pool=99, max_per_product_code=1)
    top, diag = rerank(frame(customers=5), "balanced", cfg)
    assert diag["customers"] == 5 and top["customer_idx"].n_unique() == 5
    for c in range(5):
        a = articles(top, c)
        assert a == articles(top, 0) and len(a) == len(set(a)) == 3
        assert top.filter(pl.col("customer_idx") == c).sort("rank")["rank"].to_list() == [1, 2, 3]
    assert {"label", "commercial_value"} <= set(top.columns)  # extra columns are carried through


def test_unknown_strategy_is_rejected_and_results_are_deterministic():
    with pytest.raises(ValueError):
        rerank(frame(), "magic")
    a = rerank(frame(3), "balanced", RerankConfig(k=3))[0].sort("customer_idx", "rank")
    b = rerank(frame(3), "balanced", RerankConfig(k=3))[0].sort("customer_idx", "rank")
    assert a.equals(b)
