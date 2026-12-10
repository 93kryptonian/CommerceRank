"""Content-based retrieval tuning and report -> reports/content_report.{json,md}; merges `content:` into configs/retrieval.yaml.

Stage 1 compares similarity definitions, stage 2 tunes profile/search depth, both on the tuning folds. The final report
(validation fold) compares content with ALS (if configs/retrieval.yaml has an `als:` block) and decayed popularity,
including recall split by how long the article has been on sale, and previews the hybrid list.
"""

from __future__ import annotations

import json
import statistics
import time

import numpy as np
import yaml

from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.retrieval.als import (
    ALSConfig,
    active_articles,
    build_liked,
    build_matrix,
    fit_als,
    metrics_at,
    recommend,
    recs_table,
    use_new_item_labels,
)
from commercerank.retrieval.baselines import BaselineSpec, build_recs, hybrid_with_extra
from commercerank.retrieval.content import ContentConfig, load_item_features, recommend_content
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()
PLAN = yaml.safe_load((CONFIG_DIR / "content_tuning.yaml").read_text())
S = get_settings()
SPLITS = S.paths.features_dir / "splits"
KS = (12, 50, 100, 200)


def setup(fold_name: str):
    con = connect()
    register_processed_views(con, S)
    fold = load_fold(SPLITS, fold_name)
    register_fold_eval_views(con, SPLITS, fold)
    return con, fold


def both(con, fold, table: str, ks=KS) -> dict:
    register_fold_eval_views(con, SPLITS, fold)
    std = metrics_at(con, table, ks)
    use_new_item_labels(con, SPLITS, fold)
    new = metrics_at(con, table, ks)
    register_fold_eval_views(con, SPLITS, fold)
    return {"std": {str(k): v for k, v in std.items()}, "new": {str(k): v for k, v in new.items()}}


def evaluate_config(cfg: ContentConfig, ctxs: dict, feat, caches: dict) -> list[dict]:
    out = []
    for name, (con, fold) in ctxs.items():
        info = recommend_content(
            con,
            fold.cutoff,
            cfg,
            feat,
            n=PLAN["final"]["list_length"],
            filter_liked=PLAN["select"]["filter_liked"],
            neighbour_cache=caches[name],
        )
        out.append({"fold": name, **info, **both(con, fold, "content_recs", (12, 50, 100, 200))})
    return out


def sel(results: list[dict]) -> float:
    return statistics.mean(r["new"][str(PLAN["select_metric_k"])]["recall"] for r in results)


def age_buckets(con, fold, tables: dict[str, str], n: int) -> dict:
    """Pair-level recall at ``n`` on NEW-to-customer label pairs, split by article age at the cutoff."""
    pf = S.paths.features_dir / "product_features" / fold.name / "product_features.parquet"
    use_new_item_labels(con, SPLITS, fold)
    res: dict = {}
    for label, table in tables.items():
        rows = con.execute(
            f"""WITH hit AS (SELECT l.article_idx, (r.article_idx IS NOT NULL) AS hit
                             FROM fold_labels l LEFT JOIN (SELECT * FROM {table} WHERE rank <= {n}) r
                             USING (customer_idx, article_idx)),
                b AS (SELECT h.hit, CASE WHEN p.article_idx IS NULL THEN '0 unseen before cutoff'
                                         WHEN p.days_since_first_sale < 28 THEN '1 new (<4 weeks)'
                                         WHEN p.days_since_first_sale < 84 THEN '2 4-12 weeks'
                                         ELSE '3 established (12+ weeks)' END AS bucket
                      FROM hit h LEFT JOIN read_parquet('{pf}') p USING (article_idx))
                SELECT bucket, count(*) AS pairs, avg(hit::INT) AS recall FROM b GROUP BY 1 ORDER BY 1"""
        ).fetchall()
        res[label] = {b: {"pairs": p, "recall": r} for b, p, r in rows}
    register_fold_eval_views(con, SPLITS, fold)
    return res


def main() -> None:
    t0 = time.time()
    feat_con = connect()
    register_processed_views(feat_con, S)
    feat = load_item_features(
        feat_con, with_text=True, text_dim=PLAN["final"]["text_dim"], cache_dir=S.paths.artifacts_dir / "content"
    )
    log.info("item features ready", items=feat.n_items, text=feat.text is not None)

    ctxs = {f: setup(f) for f in PLAN["tuning_folds"]}
    caches = {f: {} for f in PLAN["tuning_folds"]}
    rows: list[dict] = []
    base = dict(PLAN["base"])

    # ---- stage 1: similarity definitions
    best1, best1_score = None, -1.0
    for name, delta in PLAN["stage_1"].items():
        w = (
            {**PLAN["metadata"], **delta}
            if name != "variants_only" and name != "text_only"
            else {k: 0.0 for k in PLAN["metadata"]} | delta
        )
        cfg = ContentConfig(**{**base, **w})
        res = evaluate_config(cfg, ctxs, feat, caches)
        sc = sel(res)
        rows.append(
            {
                "stage": 1,
                "name": name,
                "config": cfg.to_dict(),
                "new_recall_200": sc,
                "new_recall_100": statistics.mean(r["new"]["100"]["recall"] for r in res),
                "std_recall_200": statistics.mean(r["std"]["200"]["recall"] for r in res),
                "users_with_recs": statistics.mean(r["users_with_recs"] for r in res),
                "seconds": statistics.mean(r["total_s"] for r in res),
            }
        )
        log.info("score", stage=1, name=name, new_r200=round(sc, 4), secs=rows[-1]["seconds"])
        if sc > best1_score:
            best1, best1_score = cfg, sc
    log.info("stage 1 best", cfg=best1.name)

    # ---- stage 2: profile / depth
    best, best_score = best1, best1_score
    for delta in PLAN["stage_2"]:
        cfg = ContentConfig(**{**best1.to_dict(), **delta})
        res = evaluate_config(cfg, ctxs, feat, caches)
        sc = sel(res)
        rows.append(
            {
                "stage": 2,
                "name": json.dumps(delta),
                "config": cfg.to_dict(),
                "new_recall_200": sc,
                "new_recall_100": statistics.mean(r["new"]["100"]["recall"] for r in res),
                "std_recall_200": statistics.mean(r["std"]["200"]["recall"] for r in res),
                "users_with_recs": statistics.mean(r["users_with_recs"] for r in res),
                "seconds": statistics.mean(r["total_s"] for r in res),
            }
        )
        log.info("score", stage=2, name=json.dumps(delta), new_r200=round(sc, 4))
        if sc > best_score:
            best, best_score = cfg, sc
    log.info("stage 2 best", cfg=best.name)

    # ---- stage 3: combinations of the stage-2 winners
    stage2_best = best
    for delta in PLAN.get("stage_3", []):
        cfg = ContentConfig(**{**stage2_best.to_dict(), **delta})
        res = evaluate_config(cfg, ctxs, feat, caches)
        sc = sel(res)
        rows.append(
            {
                "stage": 3,
                "name": json.dumps(delta),
                "config": cfg.to_dict(),
                "new_recall_200": sc,
                "new_recall_100": statistics.mean(r["new"]["100"]["recall"] for r in res),
                "std_recall_200": statistics.mean(r["std"]["200"]["recall"] for r in res),
                "users_with_recs": statistics.mean(r["users_with_recs"] for r in res),
                "seconds": statistics.mean(r["total_s"] for r in res),
            }
        )
        log.info("score", stage=3, name=json.dumps(delta), new_r200=round(sc, 4))
        if sc > best_score:
            best, best_score = cfg, sc
    log.info("stage 3 best", cfg=best.name)

    # ---- final: validation fold
    con, fold = setup(PLAN["report_fold"])
    assert fold.role == "validation"
    cache: dict = {}
    n = PLAN["final"]["list_length"]
    info = recommend_content(con, fold.cutoff, best, feat, n=n, filter_liked=True, neighbour_cache=cache)
    con.execute("CREATE OR REPLACE TEMP TABLE content_new AS SELECT * FROM content_recs")
    final: dict = {
        "fold": fold.name,
        "config": best.to_dict(),
        "info": info,
        "content_alone": both(con, fold, "content_new", (12, 50, 100, 200)),
        "baselines": {},
        "hybrid": {},
    }

    tables = {"content": "content_new"}
    build_recs(con, fold, BaselineSpec("decay", {"half_life": 7}), n)
    con.execute("CREATE OR REPLACE TEMP TABLE pop_recs AS SELECT * FROM recs")
    final["baselines"]["decay_popularity"] = both(con, fold, "pop_recs", (12, 50, 100, 200))
    tables["decay popularity"] = "pop_recs"

    # ALS on the validation fold (config from Day 10), for the new-article comparison
    rcfg = (
        yaml.safe_load((CONFIG_DIR / "retrieval.yaml").read_text()) if (CONFIG_DIR / "retrieval.yaml").exists() else {}
    )
    if "als" in rcfg:
        acfg = ALSConfig(**{k: v for k, v in rcfg["als"].items() if k in ALSConfig.__dataclass_fields__})
        shape = (
            con.execute("SELECT count(*) FROM customers").fetchall()[0][0],
            con.execute("SELECT count(*) FROM articles").fetchall()[0][0],
        )
        t1 = time.time()
        model = fit_als(build_matrix(con, fold.cutoff, acfg, shape), acfg)
        targets = np.array(
            [r[0] for r in con.execute("SELECT customer_idx FROM fold_targets ORDER BY 1").fetchall()], dtype=np.int32
        )
        users, ids, sc = recommend(
            model, build_liked(con, shape), targets, n, items=active_articles(con, fold.cutoff, 28), filter_liked=True
        )
        recs_table(con, "als_recs", users, ids, sc)
        final["baselines"]["als"] = {
            "config": acfg.to_dict(),
            "fit_s": round(time.time() - t1, 1),
            **both(con, fold, "als_recs", (12, 50, 100, 200)),
        }
        tables["als"] = "als_recs"
        con.execute(
            "CREATE OR REPLACE TEMP TABLE union_recs AS SELECT customer_idx, article_idx, 1 AS rank FROM als_recs UNION SELECT customer_idx, article_idx, 1 FROM content_new"
        )
        tables["als + content (union)"] = "union_recs"
    final["by_article_age"] = {"n": n, "pairs_recall": age_buckets(con, fold, tables, n)}

    # hybrid preview with content as the middle source
    for x in PLAN["final"]["content_quotas"]:
        extra = None
        if x > 0:
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE content_extra AS SELECT * FROM content_new WHERE rank <= {int(x)}"
            )
            extra = "content_extra"
        hybrid_with_extra(con, fold, n, extra)
        final["hybrid"][str(x)] = both(con, fold, "recs", (12, 100, 200))
        log.info("hybrid", content_quota=x, std_r200=round(final["hybrid"][str(x)]["std"]["200"]["recall"], 4))

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tuning_folds": PLAN["tuning_folds"],
        "rows": rows,
        "best_config": best.to_dict(),
        "final": final,
        "elapsed_minutes": round((time.time() - t0) / 60, 1),
    }
    (S.paths.reports_dir / "content_report.json").write_text(json.dumps(round_floats(report), indent=2, default=str))
    (S.paths.reports_dir / "content_report.md").write_text(to_markdown(report))
    path = CONFIG_DIR / "retrieval.yaml"
    cur = yaml.safe_load(path.read_text()) if path.exists() else {}
    cur["content"] = {k: v for k, v in best.to_dict().items()}
    path.write_text(
        "# Retrieval settings (ALS written by scripts/run_als.py, content by scripts/run_content.py).\n"
        + yaml.safe_dump(cur, sort_keys=False)
    )
    log.info("report written", minutes=report["elapsed_minutes"])


def to_markdown(r: dict) -> str:
    f = r["final"]
    L = [
        "# Content-Based Retrieval Report",
        "",
        f"Tuned on `{', '.join(r['tuning_folds'])}` (selection: Recall@200 on *new-to-customer* label pairs; candidates = articles sold in the last "
        f"`candidate_days` days). Final numbers on validation fold `{f['fold']}`; test fold untouched.",
        "",
        f"Best: `{ContentConfig(**r['best_config']).name}`",
        "",
        "## Tuning (mean over tuning folds)",
        "",
        "| Stage | Variant | New R@100 | **New R@200** | Std R@200 | Users with recs | Seconds |",
        "|---|---|--:|--:|--:|--:|--:|",
    ]
    for x in r["rows"]:
        L.append(
            f"| {x['stage']} | {x['name']} | {x['new_recall_100']:.4f} | **{x['new_recall_200']:.4f}** | {x['std_recall_200']:.4f} | {x['users_with_recs']:,.0f} | {x['seconds']:.0f} |"
        )
    n = f["content_alone"]["new"]["200"]["n_customers"]
    L += [
        "",
        f"## Validation: content next to the alternatives (new-pair labels, {n:,} customers)",
        "",
        "| Source (list of 200) | New R@12 | New R@100 | New R@200 |",
        "|---|--:|--:|--:|",
    ]
    for name, v in [("content (best)", f["content_alone"]), *[(k, v) for k, v in f["baselines"].items()]]:
        L.append(
            f"| {name} | {v['new']['12']['recall']:.4f} | {v['new']['100']['recall']:.4f} | {v['new']['200']['recall']:.4f} |"
        )
    ab = f["by_article_age"]
    labels = list(ab["pairs_recall"])
    buckets = sorted({b for v in ab["pairs_recall"].values() for b in v})
    L += [
        "",
        f"## Recall of new-to-customer label pairs by article age at the cutoff (list of {ab['n']}, pair level)",
        "",
        "| Article age | Label pairs | " + " | ".join(labels) + " |",
        "|---|--:|" + "--:|" * len(labels),
    ]
    for b in buckets:
        pairs = next(v[b]["pairs"] for v in ab["pairs_recall"].values() if b in v)
        L.append(
            f"| {b[2:]} | {pairs:,} | "
            + " | ".join(f"{ab['pairs_recall'][lab].get(b, {}).get('recall', float('nan')):.3f}" for lab in labels)
            + " |"
        )
    L += [
        "",
        "## Hybrid preview (validation): own articles → X content articles → decayed popularity, list of 200",
        "",
        "| Content quota X | Std R@12 | Std R@100 | **Std R@200** | New R@200 | MAP@12 |",
        "|--:|--:|--:|--:|--:|--:|",
    ]
    for x, v in f["hybrid"].items():
        L.append(
            f"| {x} | {v['std']['12']['recall']:.4f} | {v['std']['100']['recall']:.4f} | **{v['std']['200']['recall']:.4f}** | {v['new']['200']['recall']:.4f} | {v['std']['12']['map']:.4f} |"
        )
    L += ["", "X = 0 is the Sprint 1 `repurchase` baseline (bar to beat: Recall@200 0.1836, MAP@12 0.0244).", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
