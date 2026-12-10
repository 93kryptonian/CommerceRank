"""Build the public-safe demo bundle: deploy_demo/store/ (synthetic personas) + deploy_demo/analytics/ (aggregate extracts).

    uv run python scripts/build_demo_bundle.py            # refuses to overwrite an existing bundle
    uv run python scripts/build_demo_bundle.py --replace

Demo store (owner decision D-C, 2026-12-04: fully synthetic personas; key scheme ``demo-opaque``; recommendation kind
``illustrative``):
  - The personas (``demo-01`` ... ``demo-08``) are hand-written in configs/demo_personas.yaml. No persona, list or score is
    derived from a customer record: there is no mapping to any customer, and no real-customer pool is read.
  - Each list is ILLUSTRATIVE, not a model prediction. Why not the trained `none` ranker: it needs the hybrid candidates and
    four ALS features (als_rank, als_score, als_affinity, and ALS's share of the fused rank), and no ALS item factors were
    saved (artifacts/als_cache holds metrics only), so a new persona could only be scored by refitting ALS (training) or by
    feeding the ranker inputs with the ALS columns missing, which it never saw in training. Either would be an unsupported
    assumption, so the demo uses a transparent rule instead (formula in configs/demo_personas.yaml) and carries no propensity.
  - Inputs: the article catalogue and product-level 28-day sales counts as of the w01 cutoff, restricted to articles with at
    least ``min_buyers_28d`` distinct buyers (aggregates only). Synthetic margin, stock and promotion come from the business
    simulation; the API re-ranks exactly as for the model store.
  - ``demo-new`` has no pool and shows the labelled popularity fallback (aggregate, in stock).

Analytics extracts: aggregates only (no row-level data), each with the source file path and its SHA-256, so every MEASURED
number the technical view shows traces to a validated report. Synthetic business numbers carry ``synthetic: true``.
No training, fitting or model scoring; never reads w00_test or any customer-level file. Light compute (seconds).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from build_serving_store import POOL, catalogue_frames, write_store  # noqa: E402

from commercerank.config import CONFIG_DIR, PROJECT_ROOT, get_settings  # noqa: E402
from commercerank.evaluation.protocol import load_protocol  # noqa: E402
from commercerank.evaluation.split import load_fold  # noqa: E402
from commercerank.serving.identity import DEMO_ID_RE, SCHEME_DEMO  # noqa: E402
from commercerank.serving.store import KIND_ILLUSTRATIVE  # noqa: E402

OUT = PROJECT_ROOT / "deploy_demo"
PERSONAS = CONFIG_DIR / "demo_personas.yaml"
P02_RESULTS = "artifacts/experiments/p0_2_business_evaluation/results/business_evaluation/results.json"
P01_ATTRIBUTION = "artifacts/experiments/p0_1_attribution/analysis/attribution/attribution.json"
MEASURED_MODEL = "`none` s42 (G2 production candidate, 122 point-in-time features; not promoted)"
DISCLOSURE = ("The 8 demo personas are synthetic (hand-written taste profiles, not customers), and their lists are illustrative: "
              "a documented rule over the product catalogue and aggregate popularity, not predictions of the trained model. "
              "Measured model results are in the technical view.")  # fmt: skip


def sha256(rel: str) -> str:
    return hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest()


def src(rel: str) -> dict[str, str]:
    return {"path": rel, "sha256": sha256(rel)}


def persona_pools(cfg: dict[str, Any], fold_name: str, cat: dict[str, Any]) -> pl.DataFrame:
    """Rule-scored pool per persona (columns as the store's pool, keyed by ``customer_key`` = persona id)."""
    s = get_settings()
    pf = pl.read_parquet(
        s.paths.features_dir / "product_features" / fold_name / "product_features.parquet",
        columns=["article_idx", "sales_28d", "buyers_28d"],
    )
    arts = pl.read_parquet(
        s.processed_articles,
        columns=["article_idx", "index_group_name", "product_group_name", "colour_group_name", "product_code", "product_type_no"],
    )  # fmt: skip
    for name, col in (("index_group", "index_group_name"), ("product_group", "product_group_name")):
        known = set(arts[col].unique().to_list())
        unknown = {k for p in cfg["personas"].values() for k in p[name]} - known
        if unknown:
            raise SystemExit(f"demo_personas.yaml names unknown {name} values: {sorted(unknown)}")
    known_colours = set(arts["colour_group_name"].unique().to_list())
    if {c for p in cfg["personas"].values() for c in p["colours"]} - known_colours:
        raise SystemExit("demo_personas.yaml names an unknown colour")
    eligible = (
        pf.filter(pl.col("buyers_28d") >= int(cfg["min_buyers_28d"]))
        .join(arts, on="article_idx")
        .join(cat["business"].select("article_idx", "unit_margin", "promotion_flag", "inventory_status"), on="article_idx")
    )  # fmt: skip
    log_max = math.log1p(float(eligible["sales_28d"].max()))
    frames = []
    for pid, p in cfg["personas"].items():
        if not DEMO_ID_RE.match(pid):
            raise SystemExit(f"persona id {pid!r} is not an opaque demo id")
        scored = (
            eligible.with_columns(
                (
                    pl.col("index_group_name").replace_strict(p["index_group"], default=0.0, return_dtype=pl.Float64)
                    * pl.col("product_group_name").replace_strict(p["product_group"], default=0.0, return_dtype=pl.Float64)
                    * pl.when(pl.col("colour_group_name").is_in(p["colours"])).then(1.0 + float(cfg["colour_bonus"])).otherwise(1.0)
                    * (pl.col("sales_28d").cast(pl.Float64).log1p() / log_max)
                ).alias("raw")
            )
            .filter(pl.col("raw") > 0)
            .sort(["raw", "article_idx"], descending=[True, False])
            .filter(pl.int_range(pl.len()).over("product_code") < int(cfg["max_variants_per_product"]))
            .head(POOL)
        )  # fmt: skip
        if scored.height < POOL:
            raise SystemExit(f"persona {pid} fills only {scored.height} of {POOL} pool rows")
        frames.append(
            scored.with_columns(
                pl.lit(pid).alias("customer_key"),
                (pl.int_range(pl.len()) + 1).alias("relevance_rank"),
                (pl.col("raw") / pl.col("raw").max()).round(5).cast(pl.Float32).alias("relevance_score"),
                pl.lit(None, dtype=pl.Float64).alias("propensity"),
                pl.col("product_code").replace_strict(cat["codes"], return_dtype=pl.Int32).alias("product_code_idx"),
            )
        )
    return pl.concat(frames)


def analytics() -> dict[str, dict[str, Any]]:
    gate = json.loads((PROJECT_ROOT / "reports/gate_report_paired.json").read_text())
    hyb = json.loads((PROJECT_ROOT / "reports/hybrid_report.json").read_text())
    att = json.loads((PROJECT_ROOT / P01_ATTRIBUTION).read_text())
    p02 = json.loads((PROJECT_ROOT / P02_RESULTS).read_text())
    drift = json.loads((PROJECT_ROOT / "reports/drift_report.json").read_text())
    proto = yaml.safe_load((CONFIG_DIR / "evaluation.yaml").read_text())["protocol"]
    best = hyb["folds"]["w01_validation"]["best"]
    base = p02["scenarios"]["base"]

    def delta(name: str, ref: str) -> dict[str, Any]:
        d = base[name][ref]
        return {
            m: {k: d[m][k] for k in ("relative", "ci_low", "ci_high", "significant")} for m in ("map", "hits", "margin")
        }

    return {
        "retrieval": {
            "title": "Retrieval and candidate generation", "synthetic": False,
            "population": "all 72,019 customers of the w01 validation week (pre-protocol report)", "source": src("reports/hybrid_report.json"),
            "values": {"recall_200": best["std"]["200"]["recall"], "recall_100": best["std"]["100"]["recall"], "candidates_per_customer": best["candidates_per_customer"],
                       "quotas": best["config"]["quotas"], "label_pairs": best["provenance"]["label_pairs"], "reachable_share": best["provenance"]["recall_pairs"],
                       "unreachable_share": best["provenance"]["unreached"], "hit_by_source": best["provenance"]["hit_by_source"],
                       "hit_only_by_source": best["provenance"]["hit_only_by_source"], "hit_by_multiple": best["provenance"]["hit_by_multiple"],
                       "recall_200_by_segment": {k: v["recall_200"] for k, v in best["segments"]["by_history_segment"].items()}},
            "notes": ["82% of the purchased (customer, article) pairs are not among the 200 candidates, so no ranker can recover them: retrieval is the ceiling."],
        },
        "ranking": {
            "title": "Ranking: P0-5 paired gate, `none` vs `v1-full`", "synthetic": False,
            "population": f"reporting half of w01 ({gate['paired']['overall']['n']:,} customers), seeds 42/43/44", "source": src("reports/gate_report_paired.json"),
            "values": {"decision": gate["decision"], "promotion_performed": gate["promotion"]["performed"], "overall": {k: gate["paired"]["overall"][k] for k in ("n", "mean_diff", "ci_low", "ci_high", "tolerance", "status")},
                       "segments": {s: {k: v[k] for k in ("n", "candidate_map", "champion_map", "ci_low", "ci_high", "status")} for s, v in gate["paired"]["segments"].items()},
                       "seed_map": gate["paired"]["seed_map"], "coverage_min_ratio": gate["coverage"]["min_ratio"]},
            "notes": ["INCONCLUSIVE: the 95% interval of the MAP@12 difference crosses the -0.0005 non-inferiority bound. Nothing was promoted and no waiver exists."],
        },
        "attribution": {
            "title": "P0-1: what the snapshot attributes contribute", "synthetic": False,
            "population": f"reporting half of w01 ({att['customers']:,} customers), 3 seeds", "source": src(P01_ATTRIBUTION),
            "values": {"map_12_mean": {v: d["map_12_mean"] for v, d in att["variants"].items()},
                       "diff_vs_v1_full": {k.split("|")[0]: {m: c[m] for m in ("mean_diff", "ci_low", "ci_high")} for k, c in att["comparisons"].items() if k.endswith("|mean")}},
            "notes": ["`none` (122 point-in-time features) is the G2 production candidate; `v1-full` (with snapshot attributes) is the historical research benchmark. Dependence on the snapshot attributes is shown; leakage is neither proved nor excluded."],
        },
        "business": {
            "title": "Business trade-off (P0-2, SYNTHETIC margin and stock)", "synthetic": True,
            "population": f"reporting half of w01 ({p02['customers']:,} customers), `none` s42, base scenario", "source": src(P02_RESULTS),
            "values": {"availability_vs_relevance_only": delta("relevance + availability", "delta_vs_relevance_only"),
                       "frontier_vs_fair_baseline": {str(w): delta(n, "delta_vs_fair_baseline") for w, n in p02["sweep_names"].items()}},
            "notes": ["Margin, stock and promotions are simulated (configs/business.yaml); the margin effects are properties of those assumptions, not a demonstrated commercial uplift.",
                      "Fair baseline = relevance + availability. Purchases are real; 'realizable' discards purchases of articles the simulation marks out of stock."],
        },
        "drift": {
            "title": "Feature drift (training weeks vs validation)", "synthetic": False, "population": "feature distributions, no customer rows",
            "source": src("reports/drift_report.json"), "values": {"counts": drift["recent_weeks_vs_validation"]["counts"]}, "notes": [],
        },
        "protocol": {
            "title": "Evaluation protocol and its limits", "synthetic": False, "population": "w01 validation week", "source": src("configs/evaluation.yaml"),
            "values": {"version": proto["version"], "selection_customers": proto["expected"]["selection"]["customers"], "reporting_customers": proto["expected"]["reporting"]["customers"],
                       "seeds": proto["seeds"], "spent_folds": proto["spent_folds"]},
            "notes": ["Retrospective governance, not a holdout: w01 was used for early stopping, the margin weight and earlier decisions before this split existed.",
                      "The test week w00 is spent: scored once on a 25% sample and never used again.",
                      "Offline replay of one week: no causal or online claim."],
        },
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replace", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    if OUT.exists():
        if not a.replace:
            print(f"{OUT} exists; pass --replace to rebuild")
            return 1
        shutil.rmtree(OUT)
    cfg = yaml.safe_load(PERSONAS.read_text())
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    fold_name = plan["validation_fold"]
    load_protocol().assert_fold_allowed(fold_name, "validation")  # refuses the spent test week
    cutoff = load_fold(get_settings().paths.features_dir / "splits", fold_name).cutoff.isoformat()  # fold metadata only
    cat = catalogue_frames(fold_name)
    pool = persona_pools(cfg, fold_name, cat)
    needed = set(pool["article_idx"].to_list())
    fb_ids = set(cat["fallback"]["article_id"].to_list())
    products = cat["products"].filter(
        pl.col("article_idx").is_in(list(needed)) | pl.col("article_id").is_in(list(fb_ids))
    )
    nv = cfg["new_visitor"]
    profiles = {**{pid: {"name": p["name"], "description": p["description"], "label": f"{p['name']} (synthetic persona)"}
                   for pid, p in cfg["personas"].items()},
                nv["id"]: {"name": nv["name"], "description": nv["description"], "label": f"{nv['name']} (popularity fallback)"}}  # fmt: skip
    snapshot = f"{fold_name} catalogue and aggregate popularity (as of {cutoff})"
    meta = write_store(OUT / "store", pool, products, cat["fallback"], {
        "model_version": cfg["rule_version"], "snapshot": snapshot, "cutoff": cutoff, "key_scheme": SCHEME_DEMO,
        "recommendation_kind": KIND_ILLUSTRATIVE, "demo": True, "synthetic_personas": True,
        "demo_ids": [*cfg["personas"], nv["id"]], "demo_profiles": profiles,
        "population": {"demo_identities": len(cfg["personas"]), "synthetic_personas": True, "disclosure": DISCLOSURE},
        "rule": {"version": cfg["rule_version"], "config": "configs/demo_personas.yaml", "config_sha256": sha256("configs/demo_personas.yaml"),
                 "min_buyers_28d": cfg["min_buyers_28d"], "inputs": ["article catalogue (product metadata)",
                 f"product-level 28-day sales counts of {fold_name}, articles with >= {cfg['min_buyers_28d']} distinct buyers",
                 "synthetic business table (base scenario)"], "model_prediction": False},
        "measured_model_elsewhere": MEASURED_MODEL,
    })  # fmt: skip
    adir = OUT / "analytics"
    adir.mkdir(parents=True)
    extracts = analytics()
    for name, doc in extracts.items():
        (adir / f"{name}.json").write_text(
            json.dumps({"id": name, "built_at": meta["built_at"], **doc}, indent=2) + "\n"
        )
    (adir / "index.json").write_text(json.dumps({"extracts": sorted(extracts), "measured_model": MEASURED_MODEL,
                                                  "demo_recommendations": {"kind": KIND_ILLUSTRATIVE, "rule_version": cfg["rule_version"]},
                                                  "population": meta["population"], "demo_profiles": profiles}, indent=2) + "\n")  # fmt: skip
    print(f"demo bundle built in {time.time() - t0:.1f}s: {len(cfg['personas'])} synthetic personas (+ {nv['id']}), pool {POOL}, "
          f"{products.height} products, {len(extracts)} analytics extracts")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
