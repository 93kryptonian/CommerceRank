"""Day 14: ranking evaluation on the validation fold -> reports/ranking_evaluation.{json,md} + figure.

Compares, on the same customers and the same SQL metrics:
    popularity   decayed global popularity (Sprint 1)           repurchase   Sprint 1 baseline (own articles, then popularity)
    ALS          ALS recommendations, padded with popularity     hybrid       fused candidate list in fusion order
    LambdaMART   the same candidate set re-ranked by the model
Needs the artifacts of Days 10-13. The test fold is never touched.
"""

from __future__ import annotations

import json
import time

import polars as pl
import yaml

from commercerank.analysis.plotting import NEUTRAL, SERIES, TEXT_2, apply_style, plt, save
from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.compare import (
    KS,
    exposure,
    paired,
    per_customer,
    ranks_from_scores,
    register_ranked,
    summarize,
)
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.ranking.train import load_model, predict_parquet
from commercerank.ranking.variant import RANKER_DIR
from commercerank.retrieval.als import ALSConfig
from commercerank.retrieval.baselines import BaselineSpec, build_recs
from commercerank.retrieval.content import ContentConfig, load_item_features
from commercerank.retrieval.hybrid import build_sources
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()
N = 200
ORDER = ["popularity", "repurchase", "ALS", "hybrid", "LambdaMART"]
QUESTION = {
    "popularity": "How good is the baseline?",
    "repurchase": "How much does a customer's own history give?",
    "ALS": "Does collaborative behaviour help?",
    "hybrid": "Does retrieval improve candidate recall?",
    "LambdaMART": "Does ranking improve ordering?",
}


def render_only() -> None:
    """Re-render the Markdown and figure from the saved JSON, merging in ranker_ablations.json (no recomputation)."""
    s = get_settings()
    report = json.loads((s.paths.reports_dir / "ranking_evaluation.json").read_text())
    ab = s.paths.reports_dir / "ranker_ablations.json"
    report["ablations"] = json.loads(ab.read_text()) if ab.exists() else None
    (s.paths.reports_dir / "ranking_evaluation.json").write_text(
        json.dumps(round_floats(report), indent=2, default=str)
    )
    (s.paths.reports_dir / "ranking_evaluation.md").write_text(to_markdown(report))
    figure(report, s.paths.reports_dir / "figures")


def main() -> None:
    import sys

    if "--render-only" in sys.argv:
        return render_only()
    t0 = time.time()
    s = get_settings()
    rcfg = yaml.safe_load((CONFIG_DIR / "retrieval.yaml").read_text())
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    splits = s.paths.features_dir / "splits"
    fold = load_fold(splits, plan["validation_fold"])
    assert fold.role == "validation"
    model, meta = load_model(s.paths.artifacts_dir / "ranker" / RANKER_DIR)
    features = meta["features"]
    full = s.paths.features_dir / "ranking" / fold.name / "eval_full.parquet"

    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, splits, fold)
    feat = load_item_features(con, with_text=True, text_dim=64, cache_dir=s.paths.artifacts_dir / "content")
    built = build_sources(
        con,
        fold,
        ALSConfig(**{k: v for k, v in rcfg["als"].items() if k in ALSConfig.__dataclass_fields__}),
        ContentConfig(**rcfg["content"]),
        feat,
        n=N,
    )
    log.info("sources rebuilt", **built["timings"])

    lists: dict[str, pl.DataFrame] = {}
    lists["popularity"] = con.sql("SELECT customer_idx, article_idx, rank FROM src_popularity").pl()
    build_recs(con, fold, BaselineSpec("repurchase", {"half_life": 3}), N)
    lists["repurchase"] = con.sql("SELECT customer_idx, article_idx, rank FROM recs").pl()
    lists["ALS"] = con.sql(
        f"""WITH u AS (SELECT customer_idx, article_idx, 0 AS prio, rank AS r FROM src_als
                       UNION ALL SELECT customer_idx, article_idx, 1, rank FROM src_popularity),
                 d AS (SELECT * FROM u QUALIFY row_number() OVER (PARTITION BY customer_idx, article_idx ORDER BY prio, r) = 1)
            SELECT customer_idx, article_idx, row_number() OVER (PARTITION BY customer_idx ORDER BY prio, r, article_idx)::INTEGER AS rank
            FROM d QUALIFY rank <= {N}"""
    ).pl()
    cand = pl.read_parquet(full, columns=["customer_idx", "article_idx", "final_rank"])
    lists["hybrid"] = cand.rename({"final_rank": "rank"})
    scores = predict_parquet(model, full, features)
    lists["LambdaMART"] = ranks_from_scores(scores, N)

    frames: dict[str, dict[int, pl.DataFrame]] = {}
    summary: dict[str, dict] = {}
    expo: dict[str, dict] = {}
    for name in ORDER:
        register_ranked(con, f"r_{name}", lists[name])
        frames[name] = {k: per_customer(con, f"r_{name}", k) for k in KS}
        summary[name] = summarize(frames[name])
        expo[name] = exposure(con, f"r_{name}", fold.cutoff, 12)
        summary[name]["lists_complete"] = float(lists[name].group_by("customer_idx").len()["len"].min() >= min(N, 12))
        log.info(
            "evaluated",
            model=name,
            map12=round(summary[name]["map_12"], 5),
            ndcg12=round(summary[name]["ndcg_12"], 5),
            r200=round(summary[name]["recall_200"], 4),
        )

    comps = [
        ("LambdaMART", "hybrid"),
        ("LambdaMART", "repurchase"),
        ("LambdaMART", "popularity"),
        ("hybrid", "popularity"),
        ("hybrid", "repurchase"),
        ("ALS", "popularity"),
    ]
    paired_res = {f"{a}_vs_{b}": {m: paired(frames[a][12], frames[b][12], m) for m in ("ap", "ndcg")} for a, b in comps}

    segs = {}
    for name in ORDER:
        df = (
            frames[name][12]
            .group_by("history_segment")
            .agg(
                pl.len().alias("n"),
                pl.col("ap").mean().alias("map"),
                pl.col("ndcg").mean().alias("ndcg"),
                pl.col("recall").mean().alias("recall"),
            )
            .sort("history_segment")
        )
        segs[name] = {
            r["history_segment"]: {"n": r["n"], "map_12": r["map"], "ndcg_12": r["ndcg"], "recall_12": r["recall"]}
            for r in df.to_dicts()
        }

    # a few top-12 lists with catalogue names for the report (customers shown anonymously; no identifiers kept)
    sample = _sample_lists(con, lists["LambdaMART"], fold)

    ablations = None
    ab = s.paths.reports_dir / "ranker_ablations.json"
    if ab.exists():
        ablations = json.loads(ab.read_text())

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fold": fold.name,
        "n_customers": summary["hybrid"]["n_customers"],
        "summary": summary,
        "exposure": expo,
        "paired_map_ndcg_12": paired_res,
        "segments": segs,
        "sample_top12": sample,
        "ablations": ablations,
        "model": {"best_iteration": meta["best_iteration"], "features": len(features)},
        "elapsed_minutes": round((time.time() - t0) / 60, 1),
    }
    (s.paths.reports_dir / "ranking_evaluation.json").write_text(
        json.dumps(round_floats(report), indent=2, default=str)
    )
    (s.paths.reports_dir / "ranking_evaluation.md").write_text(to_markdown(report))
    figure(report, s.paths.reports_dir / "figures")
    log.info("report written", minutes=report["elapsed_minutes"])


def _sample_lists(con, ranked: pl.DataFrame, fold, n_customers: int = 3) -> list[dict]:
    ids = (
        ranked["customer_idx"]
        .unique(maintain_order=True)
        .to_list()[:: max(1, len(ranked["customer_idx"].unique()) // n_customers)][:n_customers]
    )
    out = []
    for i, cid in enumerate(ids):
        rows = ranked.filter((pl.col("customer_idx") == cid) & (pl.col("rank") <= 12)).sort("rank")
        names = con.execute(
            f"SELECT article_idx, prod_name, product_type_name, colour_group_name FROM articles WHERE article_idx IN ({', '.join(str(a) for a in rows['article_idx'].to_list())})"
        ).fetchall()
        by = {a: (n, t, c) for a, n, t, c in names}
        hits = {
            a for (a,) in con.execute(f"SELECT article_idx FROM fold_labels WHERE customer_idx = {int(cid)}").fetchall()
        }
        out.append(
            {
                "customer": f"customer {chr(65 + i)}",
                "top12": [
                    {
                        "rank": int(r),
                        "article": by[a][0],
                        "type": by[a][1],
                        "colour": by[a][2],
                        "bought_next_week": a in hits,
                    }
                    for r, a in zip(rows["rank"].to_list(), rows["article_idx"].to_list(), strict=True)
                ],
            }
        )
    return out


def figure(r: dict, out_dir) -> None:
    apply_style()
    sm = r["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    order = sorted(ORDER, key=lambda n: sm[n]["map_12"])
    for i, n in enumerate(order):
        lo, hi = sm[n]["map_12_ci"]
        ax.hlines(i, lo, hi, color=SERIES[0], lw=2)
        ax.vlines([lo, hi], i - 0.12, i + 0.12, color=SERIES[0], lw=2)
        ax.scatter(sm[n]["map_12"], i, s=24, color=SERIES[0], zorder=3)
        ax.text(
            hi + max(x["map_12_ci"][1] for x in sm.values()) * 0.03,
            i,
            f"{sm[n]['map_12']:.4f}",
            va="center",
            fontsize=9,
            color=TEXT_2,
        )
    ax.set_yticks(range(len(order)), order)
    ax.grid(False)
    ax.grid(True, axis="x", color="#e6e6e6")
    ax.set_xlim(0, max(x["map_12_ci"][1] for x in sm.values()) * 1.2)
    ax.set_xlabel("MAP@12 with 95% bootstrap CI (validation week)")
    ax.set_title("Top-12 ranking quality")
    ax = axes[1]
    ks = [12, 100, 200]
    for i, n in enumerate(["popularity", "ALS", "hybrid", "LambdaMART"]):
        ax.plot(ks, [sm[n][f"recall_{k}"] for k in ks], marker="o", ms=4, color=SERIES[i], label=n)
    ax.plot(
        ks, [sm["repurchase"][f"recall_{k}"] for k in ks], marker="o", ms=4, color=NEUTRAL, ls="--", label="repurchase"
    )
    ax.set_xticks(ks)
    ax.set_xlabel("List length K")
    ax.set_ylabel("Recall@K")
    ax.set_title("Recall as the list grows")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "ranking_evaluation", out_dir)
    plt.close(fig)


def to_markdown(r: dict) -> str:
    sm, ex = r["summary"], r["exposure"]
    L = [
        "# Ranking Evaluation (Sprint 2 · Day 14)",
        "",
        f"Validation fold `{r['fold']}` · {r['n_customers']:,} customers · every model ranks the same customers; list length 200 · test fold untouched. "
        "MAP / NDCG with 95% bootstrap CIs over customers.",
        "",
        "| Model | Question | MAP@12 | NDCG@12 | Precision@12 | Recall@12 | Recall@100 | Recall@200 |",
        "|---|---|--:|--:|--:|--:|--:|--:|",
    ]
    for n in ORDER:
        m = sm[n]
        L.append(
            f"| **{n}** | {QUESTION[n]} | {m['map_12']:.4f} [{m['map_12_ci'][0]:.4f}, {m['map_12_ci'][1]:.4f}] | {m['ndcg_12']:.4f} [{m['ndcg_12_ci'][0]:.4f}, {m['ndcg_12_ci'][1]:.4f}] "
            f"| {m['precision_12']:.4f} | {m['recall_12']:.4f} | {m['recall_100']:.4f} | **{m['recall_200']:.4f}** |"
        )
    L += [
        "",
        "Recall@200 of `hybrid` and `LambdaMART` is identical by construction: the ranker re-orders the same 200 candidates, so it can change Recall@12/@100 and the top of the list, never the set.",
        "",
        "## Paired comparisons (same customers)",
        "",
        "| Comparison | Δ MAP@12 [95% CI] | Δ NDCG@12 [95% CI] | Significant? |",
        "|---|--:|--:|---|",
    ]
    for name, d in r["paired_map_ndcg_12"].items():
        a, b = name.split("_vs_")
        ap, nd = d["ap"], d["ndcg"]
        L.append(
            f"| {a} vs {b} | {ap['mean_diff']:+.4f} [{ap['ci_low']:+.4f}, {ap['ci_high']:+.4f}] ({ap['relative_lift']:+.0%}) | {nd['mean_diff']:+.4f} [{nd['ci_low']:+.4f}, {nd['ci_high']:+.4f}] ({nd['relative_lift']:+.0%}) | {'**yes**' if ap['significant'] and nd['significant'] else 'no'} |"
        )
    L += [
        "",
        "## Exposure of the top-12 lists",
        "",
        "| Model | Distinct articles | Active-catalogue coverage | Stale slots | Top-100 articles' share of slots | Most-recommended article's share |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for n in ORDER:
        e = ex[n]
        L.append(
            f"| {n} | {e['distinct_recommended']:,} | {e['catalog_coverage']:.1%} | {e['stale_slot_share']:.1%} | {e['top100_slot_share']:.1%} | {e['top1_slot_share']:.2%} |"
        )
    segs = sorted({g for v in r["segments"].values() for g in v})
    L += [
        "",
        "## MAP@12 by customer history segment",
        "",
        "| Model | " + " | ".join(f"{g} (n={r['segments']['hybrid'][g]['n']:,})" for g in segs) + " |",
        "|---|" + "--:|" * len(segs),
    ]
    for n in ORDER:
        L.append(f"| {n} | " + " | ".join(f"{r['segments'][n][g]['map_12']:.4f}" for g in segs) + " |")
    if r.get("ablations"):
        L += [
            "",
            "## Ranker ablations (fast protocol, validation MAP@12)",
            "",
            r["ablations"].get("note", ""),
            "",
            "| Variant | MAP@12 | NDCG@12 | Δ MAP vs base [95% CI] | Significant? |",
            "|---|--:|--:|--:|---|",
        ]
        for v in r["ablations"]["variants"]:
            L.append(
                f"| {v['name']} | {v['map_12']:.4f} | {v['ndcg_12']:.4f} | {v['delta_map']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] | {'**yes**' if v['significant'] else 'no'} |"
            )
    L += ["", "## Sample top-12 lists (3 validation customers, anonymised)", ""]
    for c in r["sample_top12"]:
        L += [f"**{c['customer']}**", "", "| # | Article | Type | Colour | Bought next week |", "|--:|---|---|---|---|"]
        for x in c["top12"]:
            L.append(
                f"| {x['rank']} | {x['article']} | {x['type']} | {x['colour']} | {'✅' if x['bought_next_week'] else ''} |"
            )
        L.append("")
    L += ["![Ranking evaluation](figures/ranking_evaluation.png)", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
