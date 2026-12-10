"""Day 22: index the existing results in a local MLflow tracking store and register the shipped ranker.

Light compute: reads saved reports and copies the model files; no training or scoring. Usage:
    uv run python scripts/log_mlflow.py            # writes artifacts/mlflow/ (git-ignored)
    uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db
"""

from __future__ import annotations

import contextlib
import json
import time

from commercerank.config import PROJECT_ROOT, get_settings
from commercerank.mlops.tracking import MODEL_NAME, flatten, log_run, read_json, setup
from commercerank.ranking.variant import PROPENSITY_DIR, RANKER_DIR, VARIANT, reports_dir

SYNTHETIC = "business fields (margin, stock, promotion) are synthetic"


def main() -> None:
    s = get_settings()
    rep, art = reports_dir(s.paths.reports_dir), PROJECT_ROOT / "artifacts"
    client = setup(art / "mlflow")
    runs: dict[str, str] = {}

    # Sprint 1 and retrieval baselines: one run per method on the validation fold
    ev = read_json(rep / "ranking_evaluation.json")
    for method, m in ev["summary"].items():
        if VARIANT != "v1" and method != "LambdaMART":
            continue  # baselines are identical for every variant and already logged with v1
        runs[method] = log_run(
            f"eval/{method}" + (f"_{VARIANT}" if method == "LambdaMART" and VARIANT != "v1" else ""),
            params={"method": method, "fold": ev["fold"], "customers": m["n_customers"]},
            metrics={k: v for k, v in m.items() if isinstance(v, (int, float)) and k != "n_customers"},
            tags={"stage": "evaluation", "fold": ev["fold"], "data": "real purchases"},
        )

    # The ranker
    rr = read_json(rep / "ranker_report.json")
    model_dir = art / "ranker" / RANKER_DIR
    runs["ranker"] = log_run(
        f"train/lambdamart_{VARIANT}",
        params={
            **rr["params"],
            "n_features": rr["n_features"],
            "best_iteration": rr["best_iteration"],
            "train_groups": rr["train_groups"],
            "validation_fold": rr["fold"],
            "static_attributes": "age/club snapshot",
        },
        metrics={**flatten(rr["metrics"]["model"], "val"), **flatten(rr["metrics"]["model_by_segment"], "segment")},
        tags={"stage": "training", "model": RANKER_DIR, "test_fold": "untouched"},
        files=[
            model_dir / "model.txt",
            model_dir / "meta.json",
            model_dir / "calibrator.json",
            rep / "ranker_report.json",
        ],
    )

    # Propensity classifier
    pr = read_json(rep / "propensity_report.json")
    pm = pr["metrics"]
    runs["propensity"] = log_run(
        f"train/propensity_{VARIANT}",
        params={
            "best_iteration": pr["best_iteration"],
            "negative_keep_rate": pr["negative_keep_rate"],
            "fold": pr["fold"],
        },
        metrics={
            f"{k}.{x}": pm[k][x]
            for k in ("propensity_raw", "propensity_calibrated", "lambdamart_calibrated")
            for x in ("ece", "brier", "auc", "log_loss")
        },
        tags={"stage": "training", "model": PROPENSITY_DIR},
        files=[art / "ranker" / PROPENSITY_DIR / "meta.json", rep / "propensity_report.json"],
    )

    # Commercial policy comparison: one run per configuration (synthetic business data)
    sc = read_json(rep / "strategy_comparison.json")
    for row in sc["summary"]:
        runs[row["config"]] = log_run(
            f"policy/{row['config']}" + ("" if VARIANT == "v1" else f"_{VARIANT}"),
            params={"config": row["config"], "scenarios": 6},
            metrics={k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
            tags={"stage": "business", "caveat": SYNTHETIC},
        )

    # Register the shipped ranker; "champion" is the alias the evaluation gate (Day 24) compares against
    with contextlib.suppress(Exception):  # already registered
        client.create_registered_model(MODEL_NAME, description="LambdaMART ranker over hybrid candidates")
    run_id = runs["ranker"]
    v = client.create_model_version(
        MODEL_NAME,
        source=client.get_run(run_id).info.artifact_uri,
        run_id=run_id,
        tags={"map_12": f"{ev['summary']['LambdaMART']['map_12']:.4f}", "fold": ev["fold"], "variant": VARIANT},
    )
    # only the promoted variant is champion; a candidate is registered as "challenger" until the evaluation gate decides
    alias = "champion" if VARIANT == "v1" else "challenger"
    client.set_registered_model_alias(MODEL_NAME, alias, v.version)
    summary = {
        "runs": len(runs),
        "model": MODEL_NAME,
        "version": v.version,
        "alias": alias,
        "logged_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (reports_dir(s.paths.reports_dir) / "mlflow_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
