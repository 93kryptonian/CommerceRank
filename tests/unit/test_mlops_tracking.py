"""MLflow tracking helpers: flattening, idempotent run logging and alias registration (temporary local store)."""

import pytest

mlflow = pytest.importorskip("mlflow")

from commercerank.mlops import tracking  # noqa: E402


def test_flatten_keeps_numeric_leaves_only():
    d = {"a": {"b": 1, "c": {"d": 2.5}}, "flag": True, "name": "x", "e": [1, 2]}
    assert tracking.flatten(d) == {"a.b": 1.0, "a.c.d": 2.5}
    assert tracking.flatten({"12": {"map": 0.1}}, "val") == {"val.12.map": 0.1}


def test_clean_replaces_illegal_characters():
    assert tracking.clean("map@12 (ci)") == "map_12 _ci_"


def test_rerun_replaces_instead_of_duplicating(tmp_path):
    client = tracking.setup(tmp_path / "mlf")
    for value in (0.1, 0.2):
        tracking.log_run("r1", params={"p": 1}, metrics={"m": value}, tags={"stage": "t"})
    exp = mlflow.get_experiment_by_name(tracking.EXPERIMENT)
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.metrics["m"] == 0.2
