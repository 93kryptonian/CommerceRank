"""Ranker ablations on the validation fold (fast protocol) -> reports/ranker_ablations.json.

Every variant (and a base model) is trained with the same fast settings (higher learning rate, at most 300 trees) on
the Day 13 data, then scored on the full validation lists; each variant is compared with the base through a paired
bootstrap over customers. Variants drop one feature group, or switch the label to graded relevance.
Usage: uv run python scripts/run_ablations.py [--variants no_static no_pair ...]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import polars as pl
import yaml

from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.compare import paired, per_customer, ranks_from_scores, register_ranked
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.features.customer import load_feature_config
from commercerank.ranking.dataset import CAND_COLS, PAIR_COLS, feature_names
from commercerank.ranking.train import RankerParams, load_dataset, predict_parquet, train_ranker
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()


def groups(features: list[str]) -> dict[str, list[str]]:
    return {
        "no_static": [f for f in features if f.startswith("s_")],
        "no_pair": [f for f in features if f in PAIR_COLS],
        "no_provenance": [f for f in features if f in CAND_COLS],
        "no_customer": [f for f in features if f.startswith("c_")],
        "no_product": [f for f in features if f.startswith("p_")],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=None)
    args = ap.parse_args()
    s = get_settings()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    fast = replace(RankerParams(**plan["params"]), learning_rate=0.1, n_estimators=300, early_stopping_rounds=30)
    all_features = feature_names(load_feature_config(), include_static=True)
    root = s.paths.features_dir / "ranking"
    splits = s.paths.features_dir / "splits"
    fold = load_fold(splits, plan["validation_fold"])
    assert fold.role == "validation"
    train_files = sorted(root.glob("*_train/train.parquet"))
    sample, full = root / fold.name / "eval_sample.parquet", root / fold.name / "eval_full.parquet"

    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, splits, fold)

    def run(name: str, drop: list[str], label: str) -> tuple[dict, pl.DataFrame]:
        feats = [f for f in all_features if f not in set(drop)]
        t0 = time.time()
        params = replace(fast, label=label)
        model = train_ranker(
            load_dataset(train_files, feats, label),
            load_dataset([sample], feats, label, population="selection"),
            feats,
            params,
            log_every=1000,
        )
        scores = predict_parquet(model, full, feats)
        register_ranked(con, "abl", ranks_from_scores(scores, 200))
        frame = per_customer(con, "abl", 12)
        log.info(
            "variant",
            name=name,
            features=len(feats),
            best_iter=model.best_iteration,
            map12=round(float(frame["ap"].mean()), 5),
            secs=round(time.time() - t0, 1),
        )
        return {
            "name": name,
            "features": len(feats),
            "best_iteration": model.best_iteration,
            "map_12": float(frame["ap"].mean()),
            "ndcg_12": float(frame["ndcg"].mean()),
            "seconds": round(time.time() - t0, 1),
        }, frame

    base_row, base_frame = run("base (all features)", [], "label")
    variants = []
    spec = {**{k: (v, "label") for k, v in groups(all_features).items()}, "graded_label": ([], "label_graded")}
    for name, (drop, label) in spec.items():
        if args.variants and name not in args.variants:
            continue
        row, frame = run(name, drop, label)
        d = paired(frame, base_frame, "ap")
        row.update(
            {
                "dropped": len(drop),
                "delta_map": d["mean_diff"],
                "ci_low": d["ci_low"],
                "ci_high": d["ci_high"],
                "significant": bool(d["significant"]),
            }
        )
        variants.append(row)
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fold": fold.name,
        "note": f"Fast protocol: learning rate 0.1, at most 300 trees, trained on {len(train_files)} sampled training folds; base MAP@12 {base_row['map_12']:.4f}. "
        "Δ is variant minus base, paired bootstrap over validation customers.",
        "base": base_row,
        "variants": variants,
    }
    (s.paths.reports_dir / "ranker_ablations.json").write_text(json.dumps(round_floats(out), indent=2))
    log.info("ablations written", n=len(variants), base_map12=round(base_row["map_12"], 5))


if __name__ == "__main__":
    main()
