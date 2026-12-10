"""Assemble the ranking datasets: sampled training files for every training fold, sampled + full files for validation.

    data/features/ranking/<fold>/train.parquet                    (training folds; negatives and customers sampled)
    data/features/ranking/<validation fold>/eval_sample.parquet   (sampled customers, full candidate lists; early stopping)
    data/features/ranking/<validation fold>/eval_full.parquet     (all customers, full candidate lists; final evaluation)
    reports/ranking_data_report.json

Needs the candidate files from scripts/run_hybrid.py. The test fold is never assembled.
Usage: uv run python scripts/build_ranking_data.py [--max-train-folds N]
"""

from __future__ import annotations

import argparse
import json
import time

import yaml

from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.ranking.dataset import AssembleConfig, assemble_fold
from commercerank.utils.logging import get_logger

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train-folds", type=int, default=None)
    args = ap.parse_args()
    s = get_settings()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    splits = s.paths.features_dir / "splits"
    folds = {p.name: load_fold(splits, p.name) for p in splits.iterdir() if p.is_dir()}
    train = sorted((f for f in folds.values() if f.role == "train"), key=lambda f: f.cutoff, reverse=True)
    if args.max_train_folds:
        train = train[: args.max_train_folds]
    val = folds[plan["validation_fold"]]
    assert val.role == "validation" and not any(f.role == "test" for f in train)

    con = connect()
    register_processed_views(con, s)
    report: dict = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {}}
    jobs = [(f, "train.parquet", AssembleConfig(**plan["train"])) for f in train]
    jobs += [
        (val, "eval_sample.parquet", AssembleConfig(**plan["valid_sample"])),
        (val, "eval_full.parquet", AssembleConfig(customer_pct=100, negative_pct=100)),
    ]
    for fold, name, cfg in jobs:
        t0 = time.time()
        register_fold_eval_views(con, splits, fold)
        out = s.paths.features_dir / "ranking" / fold.name / name
        out.parent.mkdir(parents=True, exist_ok=True)
        stats = assemble_fold(con, fold, s.paths.features_dir, out, cfg, compression=s.parquet.compression)
        stats["seconds"] = round(time.time() - t0, 1)
        report["files"][f"{fold.name}/{name}"] = stats
        log.info(
            "assembled",
            fold=fold.name,
            file=name,
            rows=stats["rows"],
            customers=stats["customers"],
            pos_rate=round(stats["positive_rate"], 4),
            secs=stats["seconds"],
        )
    (s.paths.reports_dir / "ranking_data_report.json").write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
