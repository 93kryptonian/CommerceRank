"""Materialise the HMAC-keyed recommendation store served by the API -> artifacts/serving_hmac_<candidate>/ (P0-8).

    COMMERCERANK_ID_KEY=... uv run python scripts/build_serving_store.py                 # candidate `none` (G2)
    COMMERCERANK_ID_KEY=... uv run python scripts/build_serving_store.py --candidate v2  # a stored v1/v2 variant

Snapshot: the validation fold (data as of its cutoff, 2020-09-08) for its reporting half (odd customer_idx, protocol 1.0;
these are the customers with out-of-fold calibrated propensities). Per customer the top ``POOL`` candidates by relevance are
kept with scores and the SYNTHETIC business fields of the base scenario; the API re-ranks that pool per request.

Keys: every row is keyed by ``hk_`` + HMAC-SHA256(secret, customer id); the raw id never enters the store, and the secret
(``COMMERCERANK_ID_KEY``) is read from the environment only. ``meta.json`` records ``key_scheme`` and ``key_id`` (a
fingerprint of the secret, not the secret).

Candidates (stored scores only: no training, fitting or scoring here):
    none  ranker scores of P0-1 `none_s42` (the G2 production candidate, 122 point-in-time features) with the stored
          calibrated `propensity_v2` head (same 122 features). The same hybrid as the P0-2 evaluation. NOT promoted: the
          P0-5 gate is INCONCLUSIVE, and `configs/champion.json` is unchanged.
    v1/v2 the stored `scores_propensity_v1/v2.parquet` (relevance and propensity of the same variant).

The deprecated raw-id stores (artifacts/serving, artifacts/serving_v2) are never read or written. Light compute (seconds).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from commercerank.config import CONFIG_DIR, get_settings
from commercerank.evaluation.protocol import load_protocol
from commercerank.evaluation.split import load_fold
from commercerank.ranking import attribution as at
from commercerank.serving.identity import SCHEME_HMAC, IdentityKey
from commercerank.serving.store import file_digest

POOL = 60
FALLBACK = 50
CANDIDATES = ("none", "v1", "v2")
NONE_SEED = 42
ARTICLE_COLS = ["article_idx", "article_id", "prod_name", "product_type_name", "product_group_name", "department_name",
                "colour_group_name", "product_code", "product_type_no"]  # fmt: skip


def candidate_scores(candidate: str) -> tuple[pl.DataFrame, dict[str, Any]]:
    """customer_idx, article_idx, relevance_score, propensity for the reporting half of w01, plus provenance."""
    s = get_settings()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    fold = load_fold(s.paths.features_dir / "splits", plan["validation_fold"])
    load_protocol().assert_fold_allowed(fold.name, fold.role)  # refuses the spent test week
    rank_dir = s.paths.features_dir / "ranking" / fold.name
    if candidate == "none":
        prop_path = rank_dir / "scores_propensity_v2.parquet"
        prop = (
            pl.scan_parquet(prop_path).filter(pl.col("calib_split") == "eval")
            .select("customer_idx", "article_idx", "propensity").collect()
        )  # fmt: skip
        d = at.artifact_dir(at.experiment_root(s.paths.artifacts_dir), "scores", at.run_name("none", NONE_SEED))
        done = at.read_done(d)  # complete and hash-verified
        rel = pl.read_parquet(d / "scores.parquet").select(
            "customer_idx", "article_idx", pl.col("score").alias("relevance_score")
        )
        scores = prop.join(rel, on=["customer_idx", "article_idx"], how="inner")
        if scores.height != prop.height or scores.height != rel.height:
            raise ValueError("the `none` scores and the stored propensity rows do not cover the same candidates")
        prov = {
            "candidate": "none", "seed": NONE_SEED, "model_version": f"commercerank-none-s{NONE_SEED}", "promoted": False,
            "ranker": f"P0-1 none_s{NONE_SEED} (122 point-in-time features; G2 production candidate)",
            "propensity": "stored propensity_v2 calibrated head (same 122 features); hybrid as in the P0-2 evaluation",
            "gate": "P0-5 paired gate INCONCLUSIVE (reports/gate_report_paired.json); not promoted",
            "sources": {"scores": {"path": str(d.relative_to(s.paths.artifacts_dir.parent)), "done_sha256": at.sha256_file(d / "DONE.json"),
                                   "file_sha256": done["files"]["scores.parquet"]["sha256"]},
                        "propensity": {"path": str(prop_path.relative_to(s.paths.features_dir.parent.parent)), "sha256": at.sha256_file(prop_path)}},
        }  # fmt: skip
    else:
        path = rank_dir / f"scores_propensity_{candidate}.parquet"
        scores = (
            pl.scan_parquet(path).filter(pl.col("calib_split") == "eval")
            .select("customer_idx", "article_idx", "relevance_score", "propensity").collect()
        )  # fmt: skip
        prov = {"candidate": candidate, "model_version": f"commercerank-{candidate}", "promoted": candidate == "v1",
                "sources": {"scores": {"path": str(path.relative_to(s.paths.features_dir.parent.parent)), "sha256": at.sha256_file(path)}}}  # fmt: skip
    prov["snapshot"] = f"{fold.name} (data as of {fold.cutoff})"
    prov["cutoff"] = fold.cutoff.isoformat()
    prov["fold"] = fold.name
    return scores, prov


def catalogue_frames(fold_name: str) -> dict[str, Any]:
    """Catalogue-level frames shared by the HMAC store and the demo bundle: synthetic business table, articles, products,
    the in-stock popularity fallback and the product-code index. No customer-level data."""
    s = get_settings()
    business = pl.read_parquet(s.paths.features_dir / "business" / fold_name / "base.parquet")
    articles = pl.read_parquet(s.processed_articles, columns=ARTICLE_COLS)
    codes = {c: i for i, c in enumerate(sorted(articles["product_code"].unique().to_list()))}
    products = articles.join(
        business.select("article_idx", "list_price", "unit_margin", "estimated_margin_rate", "promotion_flag", "inventory_status", "business_priority"),
        on="article_idx",
    ).drop("product_code", "product_type_no")  # fmt: skip
    pf = pl.read_parquet(
        s.paths.features_dir / "product_features" / fold_name / "product_features.parquet",
        columns=["article_idx", "pop_decay_hl7"],
    )
    fallback = (
        pf.join(business.select("article_idx", "inventory_status"), on="article_idx")
        .filter(pl.col("inventory_status") == "in_stock")
        .sort(["pop_decay_hl7", "article_idx"], descending=[True, False])
        .head(FALLBACK)
        .join(articles.select("article_idx", "article_id", "prod_name", "product_type_name", "colour_group_name"), on="article_idx")
        .sort(["pop_decay_hl7", "article_idx"], descending=[True, False])
        .with_columns((pl.int_range(pl.len()) + 1).alias("rank"))
        .select("rank", "article_id", pl.col("prod_name").alias("name"), pl.col("product_type_name").alias("product_type"),
                pl.col("colour_group_name").alias("colour"))
    )  # fmt: skip
    return {"business": business, "articles": articles, "products": products, "fallback": fallback, "codes": codes}


def pool_frames(scores: pl.DataFrame, fold_name: str) -> dict[str, pl.DataFrame]:
    """Pool (still keyed by customer_idx), products and fallback for a set of candidate scores."""
    cat = catalogue_frames(fold_name)
    business, articles = cat["business"], cat["articles"]
    pool = (
        scores.sort(["customer_idx", "relevance_score", "article_idx"], descending=[False, True, False])
        .with_columns((pl.int_range(pl.len()).over("customer_idx") + 1).alias("relevance_rank"))
        .filter(pl.col("relevance_rank") <= POOL)
        .join(business.select("article_idx", "unit_margin", "promotion_flag", "inventory_status"), on="article_idx")
        .join(articles.select("article_idx", "product_code", "product_type_no"), on="article_idx")
    )
    pool = pool.with_columns(
        pl.col("product_code").replace_strict(cat["codes"], return_dtype=pl.Int32).alias("product_code_idx")
    )
    assert pool.group_by("customer_idx", "article_idx").len()["len"].max() == 1, "duplicate candidates"
    return {"pool": pool, "products": cat["products"], "fallback": cat["fallback"]}


POOL_OUT = ["customer_key", "relevance_rank", "article_idx", "relevance_score", "propensity", "unit_margin", "promotion_flag",
            "inventory_status", "product_code_idx", "product_type_no"]  # fmt: skip


def write_store(
    out: Path, pool: pl.DataFrame, products: pl.DataFrame, fallback: pl.DataFrame, meta: dict[str, Any]
) -> dict[str, Any]:
    """Write the four files; ``pool`` must already carry ``customer_key``. The manifest hashes are added to meta."""
    out.mkdir(parents=True, exist_ok=False)
    pool.sort(["customer_key", "relevance_rank"]).select(POOL_OUT).write_parquet(
        out / "pool.parquet", compression="zstd"
    )
    products.write_parquet(out / "products.parquet", compression="zstd")
    fallback.write_parquet(out / "fallback.parquet")
    ref = float(pool["unit_margin"].mean())
    meta = {
        **meta, "reference_margin": round(ref, 5), "pool_size": POOL, "customers": int(pool["customer_key"].n_unique()), "pool_rows": pool.height,
        "products": products.height, "fallback_articles": fallback.height, "synthetic_business_fields": True,
        "default_policy": {"strategy": "balanced", "margin_weight": 0.5, "exclude_out_of_stock": True},
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {p.name: file_digest(p) for p in sorted(out.glob("*.parquet"))},
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", choices=CANDIDATES, default="none")
    ap.add_argument(
        "--replace",
        action="store_true",
        help="rebuild an existing serving_hmac_<candidate> (e.g. after a key rotation)",
    )
    a = ap.parse_args(argv)
    t0 = time.time()
    s = get_settings()
    ident = IdentityKey.from_env()
    assert ident is not None
    out = s.paths.artifacts_dir / f"serving_hmac_{a.candidate}"
    if out.exists():
        if not a.replace:
            print(f"{out} exists; pass --replace to rebuild it (the deprecated raw-id stores are never touched)")
            return 1
        shutil.rmtree(out)
    scores, prov = candidate_scores(a.candidate)
    frames = pool_frames(scores, prov["fold"])
    customers = pl.read_parquet(s.processed_customers, columns=["customer_idx", "customer_id"])
    pool = frames["pool"].join(customers, on="customer_idx")
    keys = {c: ident.store_key(c) for c in pool["customer_id"].unique().to_list()}
    pool = pool.with_columns(
        pl.col("customer_id").replace_strict(keys, return_dtype=pl.String).alias("customer_key")
    ).drop("customer_id")
    del keys, customers
    meta = write_store(out, pool, frames["products"], frames["fallback"],
                       {"model_version": prov["model_version"], "snapshot": prov["snapshot"], "cutoff": prov["cutoff"],
                        "key_scheme": SCHEME_HMAC, "key_id": ident.key_id, "provenance": prov})  # fmt: skip
    print(f"store built in {time.time() - t0:.1f}s -> {out.name}: {meta['customers']:,} customers, {meta['pool_rows']:,} pool rows, "
          f"{meta['products']:,} products, reference margin {meta['reference_margin']}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
