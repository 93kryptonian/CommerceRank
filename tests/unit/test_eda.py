from __future__ import annotations

import polars as pl
import pytest

from commercerank.analysis import eda as E


@pytest.fixture
def econ(con):
    for t in ("transactions", "customers", "articles"):
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM raw_{t}")
    E.create_weekly_view(con)
    return con


def test_category_share_sums_to_one(econ):
    df = E.category_share(econ, "product_group")
    assert df["tx_share"].sum() == pytest.approx(1.0)
    assert df["revenue_share"].sum() == pytest.approx(1.0)


def test_concentration_summary_uniform_and_skewed():
    uniform = pl.DataFrame({"article_share": [0.25, 0.5, 0.75, 1.0], "tx_share": [0.25, 0.5, 0.75, 1.0]})
    assert E.concentration_summary(uniform)["gini"] == pytest.approx(0.0, abs=0.13)
    skewed = pl.DataFrame({"article_share": [0.25, 0.5, 0.75, 1.0], "tx_share": [0.97, 0.98, 0.99, 1.0]})
    assert E.concentration_summary(skewed)["gini"] > 0.6


def test_weekly_view_week_zero_is_last_seven_days(econ):
    weeks = dict(econ.execute("SELECT t_dat::VARCHAR, min(week) FROM tx_w GROUP BY 1").fetchall())
    assert weeks == {"2020-01-15": 0, "2020-01-02": 1, "2019-12-30": 2}


def test_customer_activity(econ):
    a = E.customer_activity(econ)
    assert a["active_customers"] == 3
    assert a["repeat_buyer_share"] == 0.0  # each fixture customer shops on a single day


def test_target_week_signal_runs(econ):
    sig = E.target_week_signal(econ, 0)
    assert sig["target_customers"] == 1
    assert sig["buyers_with_any_history"] == 0.0


def test_rfm_includes_never_purchased(econ):
    rfm = E.segment_rfm(econ)
    assert rfm["customers"].sum() == 3
    assert "5 never purchased" in rfm["recency_segment"].to_list()


def test_no_customer_ids_in_outputs(econ):
    frames = [E.segment_rfm(econ), E.age_profile(econ), E.basket_count_distribution(econ), E.channel_customer_mix(econ)]
    for f in frames:
        assert "customer_id" not in f.columns
