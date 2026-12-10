"""MLflow tracking of runs that already exist on disk (Day 22). Nothing is retrained or re-scored here.

Every number logged is read from a saved report, so the tracking server is a searchable index of results already
reproducible with the Makefile, not a second source of truth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient

EXPERIMENT = "commercerank"
MODEL_NAME = "commercerank-ranker"


def setup(root: Path) -> MlflowClient:
    """Local SQLite backend plus a local artifact folder; no server needed."""
    root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').resolve()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(root / "artifacts").resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return MlflowClient()


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Nested dict -> {'a.b': value}, keeping numeric leaves only (MLflow metric names allow . _ - / space)."""
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[key] = float(v)
        elif isinstance(v, dict):
            out.update(flatten(v, key))
    return out


def clean(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._- /" else "_" for c in name)


def log_run(
    name: str,
    *,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
    files: list[Path] | None = None,
) -> str:
    """Create (or replace) the run called `name` and return its id. Re-running the script never duplicates runs."""
    client = MlflowClient()
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    for old in client.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{name}'"):
        client.delete_run(old.info.run_id)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        mlflow.log_metrics({clean(k): v for k, v in metrics.items()})
        mlflow.set_tags(tags)
        for f in files or []:
            mlflow.log_artifact(str(f))
        return run.info.run_id


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())
