"""Train the LightGBM LambdaMART ranker and evaluate it on the full validation candidate lists.

    artifacts/ranker/lgbm_v1/{model.txt,meta.json}   reports/ranker_report.{json,md}
Needs scripts/build_ranking_data.py. The test fold is never loaded.
"""

from __future__ import annotations

import json
import time

import polars as pl
import yaml

from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.features.customer import load_feature_config
from commercerank.ranking.dataset import feature_names
from commercerank.ranking.train import (
    RankerParams,
    feature_importance,
    load_dataset,
    predict_parquet,
    ranked_metrics,
    save_model,
    train_ranker,
)
from commercerank.ranking.variant import INCLUDE_STATIC, RANKER_DIR, reports_dir
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()


def main() -> None:
    s = get_settings()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    params = RankerParams(**plan["params"])
    fcfg = load_feature_config()
    features = feature_names(fcfg, include_static=plan["include_static_attributes"] and INCLUDE_STATIC)
    root = s.paths.features_dir / "ranking"
    splits = s.paths.features_dir / "splits"
    val_fold = load_fold(splits, plan["validation_fold"])
    assert val_fold.role == "validation"
    train_files = sorted(root.glob("*_train/train.parquet"))
    if not train_files:
        raise SystemExit("no training files; run scripts/build_ranking_data.py first")

    t0 = time.time()
    train = load_dataset(train_files, features, params.label)
    valid = load_dataset(
        [root / val_fold.name / "eval_sample.parquet"], features, params.label, population="selection"
    )  # P0-4
    log.info(
        "data loaded",
        train_rows=len(train.y),
        train_groups=len(train.groups),
        positives=int(train.y.sum()),
        valid_rows=len(valid.y),
        features=len(features),
        secs=round(time.time() - t0, 1),
    )

    t0 = time.time()
    model = train_ranker(train, valid, features, params)
    fit_s = time.time() - t0
    log.info("trained", best_iteration=model.best_iteration, secs=round(fit_s, 1))
    meta = {
        "model_version": RANKER_DIR,
        "feature_version": fcfg.feature_version,
        "product_feature_version": fcfg.product_feature_version,
        "features": features,
        "params": params.to_dict(),
        "train_folds": [p.parent.name for p in train_files],
        "validation_fold": val_fold.name,
        "best_iteration": model.best_iteration,
        "sampling": plan["train"],
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    save_model(model, s.paths.artifacts_dir / "ranker" / RANKER_DIR, meta)

    # ---- evaluation on ALL validation customers, full candidate lists
    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, splits, val_fold)
    full = root / val_fold.name / "eval_full.parquet"
    scores = predict_parquet(model, full, features)
    ks = (12, 100, 200)
    out: dict = {"model": ranked_metrics(con, scores, ks)}
    out["model_by_segment"] = {
        g: {"customers": n, "map_12": ap, "ndcg_12": nd} for g, n, ap, nd in _segments(con, scores)
    }
    base = pl.read_parquet(
        full, columns=["customer_idx", "article_idx", "final_rank", "als_affinity", "rep_score", "pop_rank"]
    )
    orders = {
        "fusion order (final_rank)": base.select(
            "customer_idx", "article_idx", (-pl.col("final_rank")).cast(pl.Float32).alias("score")
        )
    }
    out["baselines"] = {name: ranked_metrics(con, df, (12,)) for name, df in orders.items()}
    imp = feature_importance(model)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fold": val_fold.name,
        "n_features": len(features),
        "best_iteration": model.best_iteration,
        "fit_seconds": round(fit_s, 1),
        "train_rows": int(len(train.y)),
        "train_groups": len(train.groups),
        "train_positives": int(train.y.sum()),
        "params": params.to_dict(),
        "metrics": out,
        "importance": imp[:40],
        "feature_groups": _group_importance(imp),
    }
    (reports_dir(s.paths.reports_dir) / "ranker_report.json").write_text(
        json.dumps(round_floats(report), indent=2, default=str)
    )
    (reports_dir(s.paths.reports_dir) / "ranker_report.md").write_text(to_markdown(report))
    m = out["model"][12]
    log.info(
        "validation",
        map12=round(m["map"], 5),
        ndcg12=round(m["ndcg"], 5),
        recall12=round(m["recall"], 5),
        customers=m["n_customers"],
    )


def _segments(con, scores):
    ranked_metrics(con, scores, (12,))
    return con.execute(
        "SELECT history_segment, count(*), avg(ap), avg(ndcg) FROM cust_metrics GROUP BY 1 ORDER BY 1"
    ).fetchall()


def _group_importance(imp: list[dict]) -> dict[str, float]:
    groups: dict[str, float] = {}
    for r in imp:
        f = r["feature"]
        g = (
            "customer (c_)"
            if f.startswith("c_")
            else "product (p_)"
            if f.startswith("p_")
            else "static attributes (s_)"
            if f.startswith("s_")
            else (
                "candidate provenance"
                if f in {"final_rank", "rrf_score", "src_mask", "n_sources", "als_affinity"}
                or f.split("_")[0] in {"rep", "als", "content", "pop"}
                else "customer x article pairs"
            )
        )
        groups[g] = groups.get(g, 0.0) + r["gain_share"]
    return dict(sorted(groups.items(), key=lambda kv: -kv[1]))


def _k(d: dict, k: int) -> dict:
    """Metrics at K whether the dict has int keys (in memory) or str keys (reloaded from JSON)."""
    return d[k] if k in d else d[str(k)]


def to_markdown(r: dict) -> str:
    m = r["metrics"]["model"]
    k12 = _k(m, 12)
    L = [
        "# LambdaMART Ranker Report (validation)",
        "",
        f"Fold `{r['fold']}` · {k12['n_customers']:,} customers scored on their full candidate lists. "
        f"Trained on {r['train_rows']:,} rows / {r['train_groups']:,} groups ({r['train_positives']:,} positives), {r['n_features']} features, best iteration {r['best_iteration']}, fit {r['fit_seconds']} s. Test fold untouched.",
        "",
        "| Ordering | MAP@12 | NDCG@12 | Recall@12 |",
        "|---|--:|--:|--:|",
    ]
    L.append(f"| **LambdaMART** | **{k12['map']:.4f}** | {k12['ndcg']:.4f} | {k12['recall']:.4f} |")
    for name, v in r["metrics"]["baselines"].items():
        v12 = _k(v, 12)
        L.append(f"| {name} | {v12['map']:.4f} | {v12['ndcg']:.4f} | {v12['recall']:.4f} |")
    L.append("| Sprint 1 repurchase baseline | 0.0244 | 0.0344 | 0.0462 |")
    L += ["", "## By customer history segment", "", "| Segment | Customers | MAP@12 | NDCG@12 |", "|---|--:|--:|--:|"]
    for g, v in r["metrics"]["model_by_segment"].items():
        L.append(f"| {g} | {v['customers']:,} | {v['map_12']:.4f} | {v['ndcg_12']:.4f} |")
    L += ["", "## Feature importance by group (share of total gain)", "", "| Group | Share |", "|---|--:|"]
    for g, v in r["feature_groups"].items():
        L.append(f"| {g} | {v:.1%} |")
    L += ["", "## Top 25 features", "", "| Feature | Gain share | Splits |", "|---|--:|--:|"]
    for x in r["importance"][:25]:
        L.append(f"| `{x['feature']}` | {x['gain_share']:.2%} | {x['splits']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
