"""Day 18: ranking strategies across business scenarios, constraint settings and customer segments.

    reports/strategy_comparison.{json,md}   reports/figures/strategy_tradeoff.png

Every configuration is compared with relevance-only in the SAME scenario on the same held-out validation customers, using
realizable hits and margin (purchases of out-of-stock articles discarded; synthetic margin and inventory, see
docs/technical-overview.md) with paired bootstrap intervals. Light compute: stored scores and business tables only.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from rerank_strategies import evaluate, load_frame  # noqa: E402

from commercerank.analysis.plotting import NEUTRAL, SERIES, TEXT_2, apply_style, plt, save  # noqa: E402
from commercerank.business.simulate import load_business_config  # noqa: E402
from commercerank.config import CONFIG_DIR, get_settings  # noqa: E402
from commercerank.data.db import connect  # noqa: E402
from commercerank.data.ingest import register_processed_views  # noqa: E402
from commercerank.evaluation.split import register_fold_eval_views  # noqa: E402
from commercerank.evaluation.stats import paired_bootstrap  # noqa: E402
from commercerank.ranking.variant import reports_dir  # noqa: E402
from commercerank.reranking.strategies import RerankConfig, rerank  # noqa: E402
from commercerank.utils.serialize import round_floats  # noqa: E402

LOOSE = {"max_low_stock": 99, "max_per_product_code": 99, "max_per_product_type": 99, "max_promoted": 99}


def configurations(reference_margin: float) -> dict[str, tuple[str, RerankConfig]]:
    base = RerankConfig(reference_margin=reference_margin)
    avail = replace(base, **LOOSE)  # only the hard out-of-stock rule and the relevance threshold
    out: dict[str, tuple[str, RerankConfig]] = {
        "relevance only": ("relevance", base),
        "relevance + availability": ("constrained_relevance", avail),
    }
    for w in (0.25, 0.5, 0.75, 1.0):
        out[f"margin weight {w} + availability"] = ("balanced", replace(avail, margin_weight=w))
    out["diversity cap only (≤4 per type)"] = ("constrained_relevance", replace(avail, max_per_product_type=4))
    out["promotion cap only (≤3)"] = ("constrained_relevance", replace(avail, max_promoted=3))
    out["balanced (default constraints, w=0.5)"] = ("balanced", base)
    out["balanced (default constraints, w=1.0)"] = ("balanced", replace(base, margin_weight=1.0))
    out["balanced (relaxed: ≤6 per type, ≤5 promoted, w=0.5)"] = (
        "balanced",
        replace(base, max_per_product_type=6, max_promoted=5, max_low_stock=5),
    )
    out["commercial value (no constraints)"] = ("value", base)
    return out


def main() -> None:
    t0 = time.time()
    s = get_settings()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    scenarios = list(load_business_config()["scenarios"])
    con = connect()
    register_processed_views(con, s)
    results: dict = {}
    segments: dict = {}
    fold = None
    for scenario in scenarios:
        df, fold = load_frame(scenario)
        if not results:
            register_fold_eval_views(con, s.paths.features_dir / "splits", fold)
        pool_margin = float(
            df.sort(["customer_idx", "relevance_score"], descending=[False, True])
            .group_by("customer_idx", maintain_order=True)
            .head(60)["unit_margin"]
            .mean()
        )
        cfgs = configurations(round(pool_margin, 5))
        ref_top, _ = rerank(df, "relevance", cfgs["relevance only"][1])
        ref_res, ref_frame = evaluate(con, fold, ref_top, ref_top)
        results[scenario] = {"relevance only": {**ref_res, "delta": {}}}
        frames = {"relevance only": ref_frame}
        for name, (strategy, cfg) in cfgs.items():
            if name == "relevance only":
                continue
            top, diag = rerank(df, strategy, cfg)
            res, frame = evaluate(con, fold, top, ref_top)
            assert np.array_equal(frame["customer_idx"].to_numpy(), ref_frame["customer_idx"].to_numpy())
            delta = {}
            for key, col in (("map", "ap"), ("hits", "hits_av"), ("margin", "margin_av")):
                pb = paired_bootstrap(
                    frame[col].to_numpy().astype(float), ref_frame[col].to_numpy().astype(float), n_boot=400
                )
                delta[key] = {
                    "relative": pb["relative_lift"],
                    "ci_low": pb["ci_low"] / pb["mean_b"],
                    "ci_high": pb["ci_high"] / pb["mean_b"],
                    "significant": pb["significant"],
                }
            res["delta"] = delta
            res["relaxed_share"] = diag["relaxed_customers"] / max(diag["customers"], 1)
            results[scenario][name] = res
            frames[name] = frame
            if scenario == "base" and name in (
                "relevance + availability",
                "margin weight 0.5 + availability",
                "balanced (default constraints, w=0.5)",
                "commercial value (no constraints)",
            ):
                seg = frame.group_by("history_segment").agg(
                    pl.len().alias("n"),
                    pl.col("hits_av").mean().alias("hits"),
                    pl.col("margin_av").mean().alias("margin"),
                    pl.col("ap").mean().alias("ap"),
                )
                segments[name] = {r["history_segment"]: r for r in seg.to_dicts()}
                if "relevance only" not in segments:
                    sr = ref_frame.group_by("history_segment").agg(
                        pl.len().alias("n"),
                        pl.col("hits_av").mean().alias("hits"),
                        pl.col("margin_av").mean().alias("margin"),
                        pl.col("ap").mean().alias("ap"),
                    )
                    segments["relevance only"] = {r["history_segment"]: r for r in sr.to_dicts()}
        print(f"{scenario}: done ({time.time() - t0:.0f}s)", flush=True)

    summary = summarize(results)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fold": fold.name,
        "customers": int(ref_res["customers"]),
        "scenarios": results,
        "summary": summary,
        "segments_base": segments,
        "elapsed_seconds": round(time.time() - t0, 1),
        "validation_fold_config": plan["validation_fold"],
    }
    (reports_dir(s.paths.reports_dir) / "strategy_comparison.json").write_text(
        json.dumps(round_floats(report), indent=2, default=str)
    )
    (reports_dir(s.paths.reports_dir) / "strategy_comparison.md").write_text(to_markdown(report))
    figure(report, reports_dir(s.paths.reports_dir) / "figures")


def summarize(results: dict) -> list[dict]:
    """Per configuration: mean and worst-case change in realizable hits and margin across the scenarios, vs relevance-only."""
    names = [n for n in results["base"] if n != "relevance only"]
    rows = []
    for n in names:
        hits = [results[sc][n]["delta"]["hits"]["relative"] for sc in results]
        margin = [results[sc][n]["delta"]["margin"]["relative"] for sc in results]
        rows.append({
            "config": n, "mean_hits_delta": float(np.mean(hits)), "worst_hits_delta": float(np.min(hits)),
            "mean_margin_delta": float(np.mean(margin)), "worst_margin_delta": float(np.min(margin)), "best_margin_delta": float(np.max(margin)),
            "margin_gain_in_all_scenarios": bool(all(m > 0 for m in margin)),
            "oos_share_base": results["base"][n]["out_of_stock_share"], "distinct_types_base": results["base"][n]["mean_distinct_product_types"],
            "promoted_base": results["base"][n]["promotion_share"],
        })  # fmt: skip
    return rows


def pareto(rows: list[dict]) -> set[str]:
    """Configurations not dominated on (mean hits delta, mean margin delta)."""
    keep = set()
    for a in rows:
        if not any(
            b is not a
            and b["mean_hits_delta"] >= a["mean_hits_delta"]
            and b["mean_margin_delta"] >= a["mean_margin_delta"]
            and (b["mean_hits_delta"] > a["mean_hits_delta"] or b["mean_margin_delta"] > a["mean_margin_delta"])
            for b in rows
        ):
            keep.add(a["config"])
    return keep


def _pct(x: float) -> str:
    return f"{x:+.1%}"


def _cell(d: dict, key: str) -> str:
    q = d[key]
    return f"{_pct(q['relative'])} [{_pct(q['ci_low'])}, {_pct(q['ci_high'])}]{'' if q['significant'] else ' n.s.'}"


def to_markdown(r: dict) -> str:
    rows, front = r["summary"], pareto(r["summary"])
    L = [
        "# Strategy Comparison Across Business Scenarios (Sprint 3 · Day 18)",
        "",
        f"{r['customers']:,} held-out validation customers. **All margins, stock levels and promotions are synthetic** ([assumptions](../docs/technical-overview.md#5-business-aware-re-ranking)); outcomes are *realizable* hits and margin "
        "(real purchases in the target week, discarding purchases of articles the simulation marks out of stock, valued with the synthetic unit margin), conditional on the customer buying that week. "
        "Every change is relative to relevance-only **in the same scenario**; intervals are paired bootstrap 95% CIs. Light compute: stored scores only.",
        "",
        "## Summary across the six scenarios (change vs relevance-only)",
        "",
        "| Configuration | Mean Δ hits | Worst Δ hits | Mean Δ margin | Worst Δ margin | Best Δ margin | Margin up in all scenarios | Distinct types (base) | Promoted (base) | Pareto |",
        "|---|--:|--:|--:|--:|--:|---|--:|--:|---|",
    ]
    for x in sorted(rows, key=lambda x: -x["mean_margin_delta"]):
        L.append(
            f"| {x['config']} | {_pct(x['mean_hits_delta'])} | {_pct(x['worst_hits_delta'])} | {_pct(x['mean_margin_delta'])} | {_pct(x['worst_margin_delta'])} | {_pct(x['best_margin_delta'])} "
            f"| {'yes' if x['margin_gain_in_all_scenarios'] else 'no'} | {x['distinct_types_base']:.1f} | {x['promoted_base']:.1%} | {'●' if x['config'] in front else ''} |"
        )
    L += [
        "",
        "Pareto (●): no other configuration has both a higher mean hit change and a higher mean margin change.",
        "",
    ]
    for scenario, res in r["scenarios"].items():
        base = res["relevance only"]
        L += [
            f"## Scenario `{scenario}`",
            "",
            f"Relevance only: realizable hits {base['realizable_hits_per_list']:.4f}, realizable margin {base['realizable_margin_per_list']:.5f}, out of stock {base['out_of_stock_share']:.1%}, promoted {base['promotion_share']:.1%}.",
            "",
            "| Configuration | Δ MAP@12 | Δ realizable hits [95% CI] | Δ realizable margin [95% CI] | Out of stock | Promoted | Distinct types |",
            "|---|--:|--:|--:|--:|--:|--:|",
        ]
        for name, x in res.items():
            if name == "relevance only":
                continue
            d = x["delta"]
            L.append(
                f"| {name} | {_pct(d['map']['relative'])} | {_cell(d, 'hits')} | {_cell(d, 'margin')} | {x['out_of_stock_share']:.1%} | {x['promotion_share']:.1%} | {x['mean_distinct_product_types']:.1f} |"
            )
        L.append("")
    seg = r["segments_base"]
    if seg:
        segs = sorted({g for v in seg.values() for g in v})
        L += [
            "## By customer history segment (base scenario, realizable margin per list; change vs relevance-only)",
            "",
            "| Configuration | " + " | ".join(f"{g} (n={seg['relevance only'][g]['n']:,})" for g in segs) + " |",
            "|---|" + "--:|" * len(segs),
        ]
        for name, v in seg.items():
            cells = [
                f"{v[g]['margin']:.5f}"
                + (
                    ""
                    if name == "relevance only"
                    else f" ({v[g]['margin'] / seg['relevance only'][g]['margin'] - 1:+.1%})"
                )
                for g in segs
            ]
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["![Trade-off between purchases and margin](figures/strategy_tradeoff.png)", ""]
    return "\n".join(L)


def figure(r: dict, out_dir) -> None:
    apply_style()
    rows, front = r["summary"], pareto(r["summary"])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.axhline(0, color=NEUTRAL, lw=0.8)
    ax.axvline(0, color=NEUTRAL, lw=0.8)
    for x in rows:
        on = x["config"] in front
        ax.scatter(
            x["mean_hits_delta"] * 100,
            x["mean_margin_delta"] * 100,
            s=46 if on else 26,
            color=SERIES[0] if on else NEUTRAL,
            zorder=3,
        )
        ax.annotate(
            x["config"].replace(" (default constraints", "\n(default").replace("margin weight ", "w="),
            (x["mean_hits_delta"] * 100, x["mean_margin_delta"] * 100),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7,
            color=TEXT_2,
        )
    ax.set_xlabel("Change in realizable purchases per list vs relevance-only (%, mean over 6 scenarios)")
    ax.set_ylabel("Change in realizable margin (%)")
    ax.set_title("Purchases vs margin by strategy (change vs relevance-only)")
    save(fig, "strategy_tradeoff", out_dir)
    plt.close(fig)


if __name__ == "__main__":
    main()
