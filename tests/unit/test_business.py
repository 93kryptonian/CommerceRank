from __future__ import annotations

import copy
import inspect

import duckdb
import numpy as np
import polars as pl
import pytest

from commercerank.business import simulate as sim
from commercerank.business.simulate import BUSINESS_COLUMNS, load_business_config, simulate, summarize, validate

CFG = load_business_config()
GROUPS = ["Accessories", "Shoes", "Garment Upper body", "Garment Lower body"]
INDEX = ["Ladieswear", "Divided", "Menswear", "Sport", "Baby/Children"]


def make(tmp_path, n: int = 8000, seed: int = 0, shuffle: bool = False):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    sales = np.where(rng.random(n) < 0.3, 0, rng.integers(1, 400, n))
    ratio = np.where(
        sales > 0, np.where(rng.random(n) < 0.15, rng.uniform(0.6, 0.85, n), rng.uniform(0.9, 1.05, n)), np.nan
    )
    pf = pl.DataFrame(
        {
            "article_idx": idx,
            "asof_date": ["2020-09-08"] * n,
            "median_price": rng.uniform(0.01, 0.08, n),
            "price_ratio_28d_vs_median": ratio,
            "days_since_first_sale": rng.integers(0, 700, n),
            "sales_28d": sales,
        }
    ).with_columns(pl.col("asof_date").str.to_date())
    if shuffle:
        pf = pf.sample(fraction=1.0, shuffle=True, seed=3)
    path = tmp_path / ("pf_shuffled.parquet" if shuffle else "pf.parquet")
    pf.write_parquet(path)
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE articles(article_idx INT, article_id VARCHAR, product_group_name VARCHAR, index_group_name VARCHAR)"
    )
    con.executemany(
        "INSERT INTO articles VALUES (?, ?, ?, ?)", [(int(i), f"{i:010d}", GROUPS[i % 4], INDEX[i % 5]) for i in idx]
    )
    return con, path


def table(con):
    return con.execute("SELECT * FROM business ORDER BY article_idx").fetchall()


def test_contract_passes_and_every_row_is_marked_synthetic(tmp_path):
    con, path = make(tmp_path)
    for scenario in CFG["scenarios"]:
        simulate(con, path, scenario, CFG)
        assert all(validate(con, CFG).values()), scenario
    assert con.execute("SELECT bool_and(synthetic) FROM business").fetchall()[0][0]
    assert [d[0] for d in con.execute("SELECT * FROM business LIMIT 0").description] == sim.FIELDS


def test_deterministic_and_independent_of_row_order(tmp_path):
    con, path = make(tmp_path)
    simulate(con, path, "base", CFG)
    first = table(con)
    simulate(con, path, "base", CFG)
    assert first == table(con)
    _, shuffled = make(tmp_path, shuffle=True)
    simulate(con, shuffled, "base", CFG)
    assert first == table(con)  # hash-based draws: the same article always gets the same values
    other = copy.deepcopy(CFG)
    other["seed"] = 1
    simulate(con, path, "base", other)
    assert first != table(con)


def test_scenarios_move_margins_inventory_and_promotions_in_the_expected_direction(tmp_path):
    con, path = make(tmp_path)
    stats = {}
    for scenario in ("base", "low_margin", "high_margin", "tight_inventory", "loose_inventory", "heavy_promotion"):
        simulate(con, path, scenario, CFG)
        stats[scenario] = (summarize(con), con.execute("SELECT avg(base_margin_rate) FROM business").fetchall()[0][0])
    base = stats["base"][1]
    assert stats["low_margin"][1] == pytest.approx(base - 0.08, abs=0.012)
    assert stats["high_margin"][1] == pytest.approx(base + 0.06, abs=0.012)
    oos = {k: v[0]["inventory"]["out_of_stock"] for k, v in stats.items()}
    assert oos["tight_inventory"] > 1.8 * oos["base"]  # configured rates: 10% vs 4%
    assert oos["base"] > 1.8 * oos["loose_inventory"]  # 4% vs 1%
    assert stats["heavy_promotion"][0]["promotion_share"] > stats["base"][0]["promotion_share"] + 0.05


def test_observed_discounts_become_promotions_with_the_observed_depth(tmp_path):
    con, path = make(tmp_path)
    cfg = copy.deepcopy(CFG)
    cfg["scenarios"]["base"]["promotion_campaign_share"] = 0.0  # only observed discounts
    simulate(con, path, "base", cfg)
    rows = con.execute(
        """SELECT p.price_ratio_28d_vs_median, b.promotion_flag, b.promo_depth, b.selling_price / b.list_price, b.estimated_margin_rate, b.base_margin_rate
           FROM business b JOIN read_parquet(?) p USING (article_idx) WHERE p.price_ratio_28d_vs_median IS NOT NULL""",
        [str(path)],
    ).fetchall()
    for ratio, flag, depth, price_frac, rate, base_rate in rows:
        if ratio <= 0.85:
            assert flag and depth == pytest.approx(min(0.5, max(0.10, 1 - ratio)), abs=1e-5)
            assert price_frac == pytest.approx(1 - depth, abs=1e-5) and rate < base_rate  # discount lowers the margin
        else:
            assert not flag and depth == 0.0 and price_frac == pytest.approx(1.0, abs=1e-6)
    n_campaign = con.execute("SELECT count(*) FROM business WHERE promotion_flag").fetchall()[0][0]
    assert n_campaign == sum(1 for r in rows if r[0] <= 0.85)  # no simulated campaigns when the share is 0


def test_slow_movers_are_likelier_to_be_out_of_stock_and_margins_follow_product_groups(tmp_path):
    con, path = make(tmp_path, n=20000)
    simulate(con, path, "base", CFG)
    oos_slow = con.execute(
        "SELECT avg((inventory_status = 'out_of_stock')::INT) FROM business b JOIN read_parquet(?) p USING (article_idx) WHERE p.sales_28d = 0",
        [str(path)],
    ).fetchall()[0][0]
    oos_other = con.execute(
        "SELECT avg((inventory_status = 'out_of_stock')::INT) FROM business b JOIN read_parquet(?) p USING (article_idx) WHERE p.sales_28d > 0",
        [str(path)],
    ).fetchall()[0][0]
    assert 2.0 < oos_slow / oos_other < 4.5  # configured multiplier is 3
    m = dict(
        con.execute(
            "SELECT a.product_group_name, avg(b.base_margin_rate) FROM business b JOIN articles a USING (article_idx) GROUP BY 1"
        ).fetchall()
    )
    assert m["Accessories"] > m["Garment Upper body"] > m["Shoes"]


def test_new_articles_get_higher_merchandising_priority(tmp_path):
    con, path = make(tmp_path, n=12000)
    simulate(con, path, "base", CFG)
    new, old = (
        con.execute(
            f"SELECT avg(business_priority) FROM business b JOIN read_parquet(?) p USING (article_idx) WHERE p.days_since_first_sale {cond}",
            [str(path)],
        ).fetchall()[0][0]
        for cond in ("< 28", ">= 28")
    )
    assert new > old + 0.9


def test_unknown_scenario_is_rejected(tmp_path):
    con, path = make(tmp_path, n=50)
    with pytest.raises(KeyError):
        simulate(con, path, "apocalypse", CFG)


# --------------------------------------------------------------------------- the plan's hard constraints
def test_business_fields_can_never_reach_the_relevance_model():
    """Synthetic margin must not be used to train the historical relevance model."""
    from commercerank.ranking.dataset import feature_names

    assert not (BUSINESS_COLUMNS & set(feature_names()))
    assert not any(
        any(b in f for b in ("margin", "unit_cost", "inventory", "promotion_flag", "business_priority"))
        for f in feature_names()
    )


def test_simulation_reads_no_labels_and_no_interaction_history():
    src = inspect.getsource(sim)
    for forbidden in ("fold_labels", "interactions", "hist_", "target_customers"):
        assert forbidden not in src.replace("point-in-time", ""), forbidden
