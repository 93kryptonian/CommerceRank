"""Day 16: purchase-propensity model + isotonic calibration -> artifacts/ranker/propensity_v1, reports/propensity_report.{json,md}.

The propensity model is a LightGBM binary classifier trained on the Day 13 ranking data (negatives re-weighted for the
downsampling). Calibration is fitted on validation customers with an even index and evaluated on the odd ones (held out).
The probability is conditional on "the customer buys something in the target week" (relative propensity); see the report.
Needs the Day 13 artifacts. The test fold is never touched.
"""

from __future__ import annotations

import json
import time

import polars as pl
import yaml

from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.compare import per_customer, ranks_from_scores, register_ranked
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.ranking.propensity import Calibrator, PropensityParams, calibration_summary, train_propensity
from commercerank.ranking.train import load_dataset, load_model, predict_parquet, save_model
from commercerank.ranking.variant import PROPENSITY_DIR, RANKER_DIR, SCORES_FILE, reports_dir
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()


def main() -> None:
    t0 = time.time()
    s = get_settings()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    splits = s.paths.features_dir / "splits"
    fold = load_fold(splits, plan["validation_fold"])
    assert fold.role == "validation"
    ranker, meta = load_model(s.paths.artifacts_dir / "ranker" / RANKER_DIR)
    features = meta["features"]
    root = s.paths.features_dir / "ranking"
    train_files = sorted(root.glob("*_train/train.parquet"))
    full = root / fold.name / "eval_full.parquet"

    keep = plan["train"]["negative_pct"] / 100.0
    params = PropensityParams(negative_keep_rate=keep)
    model = train_propensity(
        load_dataset(train_files, features, "label"),
        load_dataset([root / fold.name / "eval_sample.parquet"], features, "label", population="selection"),  # P0-4
        features,
        params,
    )
    log.info("propensity trained", best_iteration=model.best_iteration, secs=round(time.time() - t0, 1))
    save_model(
        model,
        s.paths.artifacts_dir / "ranker" / PROPENSITY_DIR,
        {
            "model_version": PROPENSITY_DIR,
            "features": features,
            "params": params.to_dict(),
            "best_iteration": model.best_iteration,
            "negative_keep_rate": keep,
            "status": "trained, calibration pending",
        },
    )  # a crash later must not lose the fit

    raw = predict_parquet(model, full, features, chunk_customers=3000).rename({"score": "propensity_raw"})
    log.info("propensity scored", secs=round(time.time() - t0, 1))
    rel = predict_parquet(ranker, full, features, chunk_customers=3000).rename({"score": "relevance_score"})
    log.info("relevance scored", secs=round(time.time() - t0, 1))
    lab = pl.read_parquet(full, columns=["customer_idx", "article_idx", "label", "final_rank"])
    df = lab.join(raw, on=["customer_idx", "article_idx"]).join(rel, on=["customer_idx", "article_idx"])
    df = df.with_columns(
        pl.when(pl.col("customer_idx") % 2 == 0).then(pl.lit("fit")).otherwise(pl.lit("eval")).alias("calib_split")
    )
    fit, ev = df.filter(pl.col("calib_split") == "fit"), df.filter(pl.col("calib_split") == "eval")

    cal_p = Calibrator.fit(fit["propensity_raw"].to_numpy(), fit["label"].to_numpy())
    cal_r = Calibrator.fit(fit["relevance_score"].to_numpy(), fit["label"].to_numpy())
    cal_p.save(s.paths.artifacts_dir / "ranker" / PROPENSITY_DIR / "calibrator.json")
    cal_r.save(s.paths.artifacts_dir / "ranker" / RANKER_DIR / "calibrator.json")
    df = df.with_columns(
        pl.Series("propensity", cal_p.transform(df["propensity_raw"].to_numpy()), dtype=pl.Float32),
        pl.Series("relevance_calibrated", cal_r.transform(df["relevance_score"].to_numpy()), dtype=pl.Float32),
    )
    ev = df.filter(pl.col("calib_split") == "eval")
    y = ev["label"].to_numpy().astype(float)
    out: dict = {
        "propensity_raw": calibration_summary(ev["propensity_raw"].to_numpy(), y),
        "propensity_calibrated": calibration_summary(ev["propensity"].to_numpy(), y),
        "lambdamart_calibrated": calibration_summary(ev["relevance_calibrated"].to_numpy(), y),
    }
    top12 = (
        ev.sort(["customer_idx", "relevance_score"], descending=[False, True])
        .with_columns((pl.int_range(pl.len()).over("customer_idx") + 1).alias("r"))
        .filter(pl.col("r") <= 12)
    )
    out["top12_by_relevance"] = {
        "propensity_calibrated": calibration_summary(
            top12["propensity"].to_numpy(), top12["label"].to_numpy().astype(float)
        )
    }

    # ordering quality of the two models on the held-out customers (and the same candidate sets)
    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, splits, fold)
    ordering = {}
    for name, col in (("LambdaMART (relevance)", "relevance_score"), ("propensity model (calibrated)", "propensity")):
        sc = df.select("customer_idx", "article_idx", pl.col(col).alias("score"))
        register_ranked(con, "r_tmp", ranks_from_scores(sc, 200))
        f = per_customer(con, "r_tmp", 12).filter(pl.col("customer_idx") % 2 == 1)
        ordering[name] = {
            "map_12": float(f["ap"].mean()),
            "ndcg_12": float(f["ndcg"].mean()),
            "recall_12": float(f["recall"].mean()),
            "customers": f.height,
        }
    out["ordering_eval_half"] = ordering

    path = root / fold.name / SCORES_FILE
    df.select(
        "customer_idx", "article_idx", "relevance_score", "propensity_raw", "propensity", "calib_split", "label"
    ).write_parquet(path, compression="zstd")
    save_model(
        model,
        s.paths.artifacts_dir / "ranker" / PROPENSITY_DIR,
        {
            "model_version": PROPENSITY_DIR,
            "features": features,
            "params": params.to_dict(),
            "best_iteration": model.best_iteration,
            "negative_keep_rate": keep,
            "semantics": "P(bought | candidate, customer buys something in the target week); isotonic-calibrated on even-index validation customers",
        },
    )
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fold": fold.name,
        "best_iteration": model.best_iteration,
        "negative_keep_rate": keep,
        "metrics": out,
        "rows": {"fit": int(fit.height), "eval": int(ev.height)},
        "scores_file": str(path),
        "elapsed_minutes": round((time.time() - t0) / 60, 1),
    }
    (reports_dir(s.paths.reports_dir) / "propensity_report.json").write_text(json.dumps(round_floats(report), indent=2))
    (reports_dir(s.paths.reports_dir) / "propensity_report.md").write_text(to_markdown(report))
    log.info(
        "done",
        ece_raw=round(out["propensity_raw"]["ece"], 5),
        ece_cal=round(out["propensity_calibrated"]["ece"], 5),
        minutes=report["elapsed_minutes"],
    )


def to_markdown(r: dict) -> str:
    m = r["metrics"]
    L = [
        "# Purchase Propensity and Calibration (Sprint 3 · Day 16)",
        "",
        f"Validation fold `{r['fold']}`. Isotonic calibration fitted on {r['rows']['fit']:,} candidate rows of even-index customers; every number below is on the {r['rows']['eval']:,} rows of the held-out odd-index customers. Test fold untouched.",
        "",
        "**What the probability means.** Candidate lists exist for customers who bought something in the target week, so `propensity` is P(bought this article | candidate, the customer buys something that week). "
        "It is a *relative propensity* across articles for the same customer and is not an unconditional purchase probability. Training negatives were downsampled to "
        f"{r['negative_keep_rate']:.0%} and re-weighted, so the predictions sit on the true candidate base rate.",
        "",
        "| Score | Mean predicted | Observed rate | ECE | Brier | Brier skill | Log loss | AUC |",
        "|---|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for k, label in (
        ("propensity_raw", "propensity model, raw"),
        ("propensity_calibrated", "**propensity model, calibrated**"),
        ("lambdamart_calibrated", "LambdaMART score, calibrated"),
    ):
        x = m[k]
        L.append(
            f"| {label} | {x['mean_predicted']:.5f} | {x['base_rate']:.5f} | {x['ece']:.5f} | {x['brier']:.5f} | {x['brier_skill']:.3f} | {x['log_loss']:.5f} | {x['auc']:.4f} |"
        )
    t = m["top12_by_relevance"]["propensity_calibrated"]
    L += [
        "",
        f"Among each customer's top 12 by relevance the calibrated propensity averages {t['mean_predicted']:.4f} against an observed rate of {t['base_rate']:.4f} (ECE {t['ece']:.4f}).",
        "",
        "## Reliability of the calibrated propensity (equal-count bins, held-out customers)",
        "",
        "| Bin | Rows | Mean predicted | Observed rate |",
        "|--:|--:|--:|--:|",
    ]
    for i, b in enumerate(m["propensity_calibrated"]["reliability"], 1):
        L.append(f"| {i} | {b['n']:,} | {b['mean_predicted']:.5f} | {b['observed_rate']:.5f} |")
    L += [
        "",
        "## The two models order the same candidates differently",
        "",
        "| Ordering | MAP@12 | NDCG@12 | Recall@12 |",
        "|---|--:|--:|--:|",
    ]
    for name, x in m["ordering_eval_half"].items():
        L.append(f"| {name} | {x['map_12']:.4f} | {x['ndcg_12']:.4f} | {x['recall_12']:.4f} |")
    L += [
        "",
        "A calibrated LambdaMART score is a monotone transform of the relevance score and cannot re-order a customer's candidates; the propensity model is a separate classifier, so its ordering is a genuinely different strategy (Day 17).",
        "",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
