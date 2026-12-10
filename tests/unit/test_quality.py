from __future__ import annotations

import pytest

from commercerank.data.quality import QualityConfig, Rule, classify, load_quality_config, run_checks, summarize

VIEWS = {t: f"raw_{t}" for t in ("transactions", "customers", "articles")}


def test_config_loads_and_ids_unique():
    cfg = load_quality_config()
    assert len(cfg.rules) >= 20
    assert {"tx_start_date", "tx_end_date"} <= set(cfg.expectations)


def test_rule_requires_exactly_one_of_failing_or_query():
    with pytest.raises(ValueError):
        Rule(id="x", table="articles", dimension="d", description="d")
    with pytest.raises(ValueError):
        Rule(id="x", table="articles", dimension="d", description="d", failing="1", query="SELECT 1, 1")


@pytest.mark.parametrize(
    ("warn", "fail", "severity", "ratio", "expected"),
    [
        (None, 0, "error", 0.0, "pass"),
        (None, 0, "error", 0.1, "fail"),
        (0.01, 0.1, "error", 0.05, "warn"),
        (0.01, 0.1, "error", 0.5, "fail"),
        (0.01, None, "info", 0.5, "warn"),
        (None, None, "info", 0.5, "info"),
        (None, 0, "info", 0.5, "info"),  # info rules never fail
    ],
)
def test_classify(warn, fail, severity, ratio, expected):
    r = Rule(
        id="x",
        table="articles",
        dimension="d",
        description="d",
        failing="0",
        warn_above=warn,
        fail_above=fail,
        severity=severity,
    )
    assert classify(r, ratio) == expected


def test_full_contract_runs_on_fixture(con):
    # Fixture expectations: dates outside the real window, one unknown customer/article,
    # one exact duplicate, one missing age, one missing description.
    cfg = load_quality_config()
    cfg.expectations = {"tx_start_date": "2019-12-30", "tx_end_date": "2020-01-15"}
    results = {r.id: r for r in run_checks(con, cfg, VIEWS)}
    assert len(results) == len(cfg.rules)

    assert results["tx.not_null"].status == "pass"
    assert results["tx.unknown_customer"].status == "fail" and results["tx.unknown_customer"].failing == 1
    assert results["tx.unknown_article"].failing == 1
    assert results["tx.exact_duplicate_rows"].failing == 1
    assert results["tx.exact_duplicate_rows"].status == "warn"  # 25% > 15% drift threshold
    assert results["tx.date_coverage"].failing == 14  # only 3 distinct days in a 17-day window
    assert results["cust.id_unique"].status == "pass"
    assert results["cust.age_missing"].failing == 1
    assert results["art.description_missing"].failing == 1
    assert results["art.id_format"].status == "pass"
    assert results["cust.without_transactions"].status == "info"
    assert summarize(list(results.values()))["total"] == len(cfg.rules)


def test_bindings_drive_table_names(con):
    cfg = QualityConfig(
        expectations={},
        rules=[Rule(id="a", table="articles", dimension="d", description="d", failing="count(*)", fail_above=0)],
    )
    (r,) = run_checks(con, cfg, VIEWS)
    assert (r.failing, r.total, r.status) == (2, 2, "fail")


def test_bind_keeps_regex_quantifiers_and_rejects_unknown():
    from commercerank.data.quality import bind

    assert bind("regexp_full_match(x, '[0-9]{10}') FROM {t}", {"t": "v"}) == "regexp_full_match(x, '[0-9]{10}') FROM v"
    with pytest.raises(KeyError):
        bind("SELECT * FROM {missing}", {})
