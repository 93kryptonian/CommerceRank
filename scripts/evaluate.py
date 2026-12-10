"""Sprint 1 evaluation report -> reports/sprint1_evaluation.{json,md} + figure.

For the baselines chosen in `run_baselines.py` (parameters selected on train folds):
  * validation fold: metrics with 95% bootstrap CIs over customers, paired comparisons, segment table
  * stability: MAP@12 on each train fold and on validation (ranking consistency across weeks)
  * retrieval ceiling: Recall@K for K in 12/50/100/200 (what candidate generation must beat in Sprint 2)
The test fold is never used.
"""

from __future__ import annotations

import json
import statistics
import time

from commercerank.analysis.plotting import NEUTRAL, SERIES, TEXT_2, apply_style, hbar_axes, plt, save
from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.metrics import evaluate
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.evaluation.stats import bootstrap_mean_ci, paired_bootstrap
from commercerank.retrieval.baselines import BaselineSpec, build_recs
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()
RECALL_KS = (12, 50, 100, 200)
METRICS = ("ap", "recall", "ndcg")
COMPARISONS = [  # (challenger, reference)
    ("repurchase", "decay"),
    ("decay", "global_all"),
    ("recent", "decay"),
    ("category", "decay"),
]


def main() -> None:
    s = get_settings()
    base = json.loads((s.paths.reports_dir / "baselines_report.json").read_text())
    k = base["k"]
    specs = {row["family"]: BaselineSpec(row["family"], row["params"]) for row in base["final"]}
    splits = s.paths.features_dir / "splits"
    fold = load_fold(splits, base["validation_folds"][0])
    assert fold.role == "validation"

    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, splits, fold)
    cutoff = fold.cutoff.isoformat()

    # ---- validation metrics with CIs
    t0 = time.time()
    per_cust, summary = {}, {}
    for fam, spec in specs.items():
        build_recs(con, fold, spec, k)
        summary[fam] = evaluate(con, cutoff, k=k)
        per_cust[fam] = con.sql("SELECT customer_idx, ap, recall, ndcg FROM cust_metrics ORDER BY customer_idx").pl()
    ids = per_cust["decay"]["customer_idx"]
    assert all(df["customer_idx"].equals(ids) for df in per_cust.values()), "customer alignment"

    ci = {
        fam: {m: dict(zip(("mean", "lo", "hi"), bootstrap_mean_ci(df[m].to_numpy()), strict=True)) for m in METRICS}
        for fam, df in per_cust.items()
    }
    paired = {
        f"{a}_vs_{b}": {m: paired_bootstrap(per_cust[a][m].to_numpy(), per_cust[b][m].to_numpy()) for m in METRICS}
        for a, b in COMPARISONS
    }
    log.info("validation + CIs", secs=round(time.time() - t0, 1))

    # ---- stability across folds (from run_baselines.py grid results)
    stab = {}
    for fam, spec in specs.items():
        g = base["grid_results"][spec.name]
        per_fold = {name: r["map"] for name, r in g["train"].items()}
        per_fold[fold.name] = summary[fam]["map"]
        stab[fam] = per_fold
    fold_names = sorted(next(iter(stab.values())))
    rank_orders = {fn: [f for f, _ in sorted(stab.items(), key=lambda kv: -kv[1][fn])] for fn in fold_names}

    # ---- retrieval ceiling
    t1 = time.time()
    ceiling = {}
    for fam in ("global_all", "decay", "repurchase"):
        build_recs(con, fold, specs[fam], max(RECALL_KS))
        ceiling[fam] = {}
        for kk in RECALL_KS:
            con.execute(f"CREATE OR REPLACE TEMP VIEW recs_k AS SELECT * FROM recs WHERE rank <= {kk}")
            r = evaluate(con, cutoff, recs="recs_k", k=kk)
            ceiling[fam][kk] = {"recall": r["recall"], "customers_with_recs": r["customers_with_recs"]}
    log.info("retrieval ceiling", secs=round(time.time() - t1, 1))

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fold": fold.to_dict(),
        "k": k,
        "n_customers": summary["decay"]["n_customers"],
        "specs": {f: sp.name for f, sp in specs.items()},
        "summary": summary,
        "ci95": ci,
        "paired": paired,
        "stability_map": stab,
        "rank_order_by_fold": rank_orders,
        "retrieval_ceiling": ceiling,
    }
    (s.paths.reports_dir / "sprint1_evaluation.json").write_text(
        json.dumps(round_floats(report), indent=2, default=str)
    )
    (s.paths.reports_dir / "sprint1_evaluation.md").write_text(to_markdown(report))
    figure(report, s.paths.reports_dir / "figures")
    for fam in specs:
        c = ci[fam]["ap"]
        log.info("map@12", baseline=fam, mean=round(c["mean"], 5), lo=round(c["lo"], 5), hi=round(c["hi"], 5))


# --------------------------------------------------------------------------- outputs
def figure(r: dict, out_dir) -> None:
    apply_style()
    order = sorted(r["ci95"], key=lambda f: r["ci95"][f]["ap"]["mean"])
    labels = {
        "repurchase": "Repurchase (own history)",
        "decay": "Decayed popularity (7d)",
        "recent": "Recent popularity (7d)",
        "category": "Category-weighted",
        "global_all": "All-time popularity",
    }
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, f in enumerate(order):
        c = r["ci95"][f]["ap"]
        ax.hlines(i, c["lo"], c["hi"], color=SERIES[0], lw=2)
        ax.vlines([c["lo"], c["hi"]], i - 0.12, i + 0.12, color=SERIES[0], lw=2)  # end caps keep tiny CIs visible
        ax.scatter(c["mean"], i, s=22, color=SERIES[0], zorder=3)
        ax.text(c["hi"] + 0.0006, i, f"{c['mean']:.4f}", va="center", fontsize=9, color=TEXT_2)
    ax.set_yticks(range(len(order)), [labels[f] for f in order])
    hbar_axes(ax)
    ax.axvline(0, color=NEUTRAL, lw=0.8)
    ax.set_xlim(0, r["ci95"]["repurchase"]["ap"]["hi"] * 1.18)
    ax.set_xlabel(f"MAP@{r['k']} with 95% bootstrap CI (validation week, {r['n_customers']:,} customers)")
    ax.set_title("Personal history beats every popularity list; recency doubles popularity")
    ax.text(
        1,
        -0.16,
        "Intervals are narrow: ±0.0003 for popularity lists, ±0.0009 for repurchase.",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color=TEXT_2,
    )
    save(fig, "sprint1_baselines_map", out_dir)
    plt.close(fig)


def fmt_ci(c: dict) -> str:
    return f"{c['mean']:.4f} [{c['lo']:.4f}, {c['hi']:.4f}]"


def to_markdown(r: dict) -> str:
    k, f = r["k"], r["fold"]
    L = [
        "# Sprint 1 Evaluation Report",
        "",
        f"Validation fold `{f['name']}` · cutoff {f['cutoff']} · target {f['target_start']} → {f['target_end']} · "
        f"{r['n_customers']:,} customers. Baseline parameters were chosen on train folds. **Test fold untouched.**",
        "95% intervals are percentile bootstraps over customers (1,000 resamples).",
        "",
        f"## Metrics @ {k} with 95% CI",
        "",
        f"| Baseline | MAP@{k} | Recall@{k} | NDCG@{k} | Active-catalog coverage | Stale slots |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for fam in sorted(r["ci95"], key=lambda x: -r["ci95"][x]["ap"]["mean"]):
        c, s = r["ci95"][fam], r["summary"][fam]
        L.append(
            f"| {fam} | {fmt_ci(c['ap'])} | {fmt_ci(c['recall'])} | {fmt_ci(c['ndcg'])} | {s['catalog_coverage']:.2%} | {s['stale_slot_share']:.1%} |"
        )
    L += [
        "",
        "## Paired comparisons (MAP@12, same customers)",
        "",
        "| Challenger vs reference | Δ MAP | 95% CI of Δ | Relative lift | Significant? |",
        "|---|--:|--:|--:|---|",
    ]
    for name, d in r["paired"].items():
        p = d["ap"]
        a, b = name.split("_vs_")
        L.append(
            f"| {a} vs {b} | {p['mean_diff']:+.4f} | [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}] | {p['relative_lift']:+.0%} "
            f"| {'**yes**' if p['significant'] else 'no (within noise)'} |"
        )
    segs = sorted({s for fam in r["summary"] for s in r["summary"][fam]["segments"]})
    L += [
        "",
        f"## MAP@{k} by history segment",
        "",
        "| Baseline | " + " | ".join(f"{s} (n={r['summary']['decay']['segments'][s]['n']:,})" for s in segs) + " |",
        "|---|" + "--:|" * len(segs),
    ]
    for fam in sorted(r["summary"], key=lambda x: -r["summary"][x]["map"]):
        L.append(f"| {fam} | " + " | ".join(f"{r['summary'][fam]['segments'][s]['map']:.4f}" for s in segs) + " |")
    folds = sorted(next(iter(r["stability_map"].values())))
    L += [
        "",
        f"## Stability: MAP@{k} per week",
        "",
        "| Baseline | " + " | ".join(folds) + " | mean ± sd |",
        "|---|" + "--:|" * (len(folds) + 1),
    ]
    for fam in sorted(r["stability_map"], key=lambda x: -statistics.mean(r["stability_map"][x].values())):
        v = r["stability_map"][fam]
        vals = [v[fn] for fn in folds]
        L.append(
            f"| {fam} | "
            + " | ".join(f"{x:.4f}" for x in vals)
            + f" | {statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f} |"
        )
    same = len({tuple(o[:1]) + tuple(o[-1:]) for o in r["rank_order_by_fold"].values()}) == 1
    L += ["", f"Best and worst baseline are the same in every week: **{'yes' if same else 'no'}**.", ""]
    L += [
        f"## Retrieval ceiling — Recall@K (validation, {r['n_customers']:,} customers)",
        "",
        "What Sprint 2 candidate generation must beat. Recall@200 of a *hybrid* must exceed these.",
        "",
        "| Source | "
        + " | ".join(f"Recall@{kk}" for kk in map(int, next(iter(r["retrieval_ceiling"].values()))))
        + " |",
        "|---|" + "--:|" * len(next(iter(r["retrieval_ceiling"].values()))),
    ]
    for fam, d in r["retrieval_ceiling"].items():
        L.append(f"| {fam} | " + " | ".join(f"{d[kk]['recall']:.4f}" for kk in d) + " |")
    L += ["", "![MAP@12 with 95% CI](figures/sprint1_baselines_map.png)", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
