"""Build the synthetic business tables -> data/features/business/<asof>/<scenario>.parquet and a report.

As-of points: the validation fold (cutoff 2020-09-08, used for Day 17-18 experiments) and a serving snapshot as of the
last day of data (2020-09-22, used by the API). Product features for the serving snapshot are built here if missing.
All values are SYNTHETIC (configs/business.yaml). The test fold is not used.
"""

from __future__ import annotations

import json
import time
from datetime import date

import yaml

from commercerank.business.simulate import load_business_config, simulate, summarize, validate
from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold
from commercerank.features.customer import load_feature_config
from commercerank.features.product import build_product_features, validate_product_features
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()


def main() -> None:
    s = get_settings()
    cfg = load_business_config()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    fcfg = load_feature_config()
    splits = s.paths.features_dir / "splits"
    con = connect()
    register_processed_views(con, s)

    val = load_fold(splits, plan["validation_fold"])
    last_day = con.execute("SELECT max(t_dat) FROM interactions").fetchall()[0][0]
    assert isinstance(last_day, date)
    points = {val.name: s.paths.features_dir / "product_features" / val.name / "product_features.parquet"}
    snap = s.paths.features_dir / "product_features" / f"serving_{last_day}" / "product_features.parquet"
    if not snap.exists():
        build_product_features(con, last_day, fcfg.product, snap, s.parquet.compression)
        assert all(validate_product_features(con, fcfg.product, snap, last_day).values())
    points[f"serving_{last_day}"] = snap

    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "synthetic": True,
        "seed": cfg["seed"],
        "asof": {},
    }
    for name, pf in points.items():
        report["asof"][name] = {}
        for scenario in cfg["scenarios"]:
            simulate(con, pf, scenario, cfg)
            checks = validate(con, cfg)
            if not all(checks.values()):
                raise SystemExit(f"contract failed for {name}/{scenario}: {[k for k, v in checks.items() if not v]}")
            out = s.paths.features_dir / "business" / name / f"{scenario}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            con.execute(
                f"COPY (SELECT * FROM business ORDER BY article_idx) TO '{out}' (FORMAT parquet, COMPRESSION zstd)"
            )
            report["asof"][name][scenario] = summarize(con, product_features=pf)
            log.info(
                "business",
                asof=name,
                scenario=scenario,
                promo=round(report["asof"][name][scenario]["promotion_share"], 3),
                oos=round(report["asof"][name][scenario]["inventory"]["out_of_stock"], 3),
            )
    (s.paths.reports_dir / "business_simulation_report.json").write_text(json.dumps(round_floats(report), indent=2))
    (s.paths.reports_dir / "business_simulation_report.md").write_text(to_markdown(report, cfg))


def to_markdown(r: dict, cfg: dict) -> str:
    L = [
        "# Business Simulation Report (Sprint 3 · Day 15)",
        "",
        "> **All values are synthetic.** The H&M dataset has no cost, margin, stock or promotion data. These fields exist only to study commercial "
        "re-ranking under explicit assumptions ([`configs/business.yaml`](../configs/business.yaml), [documentation](../docs/technical-overview.md#5-business-aware-re-ranking)). "
        "They are never used to train the relevance model and are derived only from product information available at each as-of date.",
        "",
        f"Seed `{r['seed']}`. Contract checks (9 per table) passed for every as-of point and scenario.",
        "",
    ]
    for asof, scen in r["asof"].items():
        base = scen["base"]
        a = base["active"]
        L += [
            f"## As of `{asof}` · {base['articles']:,} articles, {a['articles']:,} sold in the last 28 days",
            "",
            "Shares are for **recently selling articles** (the universe the re-ranker works on); catalogue-wide shares are in brackets. "
            "Articles with no recent sales are made likelier to be out of stock (x3), so catalogue-wide rates exceed the scenario's nominal rate.",
            "",
            "| Scenario | Mean margin rate | Mean unit margin (scaled) | On promotion | In stock | Low stock | Out of stock | Mean priority |",
            "|---|--:|--:|--:|--:|--:|--:|--:|",
        ]
        for name, x in scen.items():
            inv, ai = x["inventory"], x["active"]["inventory"]
            L.append(
                f"| {name} | {x['mean_margin_rate']:.3f} | {x['mean_unit_margin']:.5f} | {x['active']['promotion_share']:.1%} ({x['promotion_share']:.1%}) "
                f"| {ai['in_stock']:.1%} ({inv['in_stock']:.1%}) | {ai['low_stock']:.1%} ({inv['low_stock']:.1%}) | {ai['out_of_stock']:.1%} ({inv['out_of_stock']:.1%}) | {x['mean_priority']:.2f} |"
            )
        L += [
            "",
            "Base scenario by product group (groups with at least 500 articles):",
            "",
            "| Product group | Articles | Mean margin rate | On promotion |",
            "|---|--:|--:|--:|",
        ]
        for g in base["by_product_group"]:
            L.append(f"| {g['group']} | {g['articles']:,} | {g['mean_margin_rate']:.3f} | {g['promotion_share']:.1%} |")
        L += [
            "",
            "Priority distribution (base): "
            + ", ".join(f"{k}: {v:.1%}" for k, v in base["priority_distribution"].items()),
            "",
        ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
