"""Batch 4 release checks (no dataset): the Render Blueprint rules, the release-scope/secret check, the UI's API URL handling,
and the committed P0-5 decision (INCONCLUSIVE, nothing promoted, no waiver)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "app"))
import check_release_scope as scope  # noqa: E402
import validate_render_blueprint as rb  # noqa: E402
from ui_client import normalize_base_url  # noqa: E402

BLUEPRINT = yaml.safe_load((ROOT / "render.yaml").read_text())


def svc(bp: dict, name: str) -> dict:
    return next(s for s in bp["services"] if s["name"] == name)


def test_committed_blueprint_meets_the_project_rules():
    assert rb.project_rules(BLUEPRINT) == []


def env(bp: dict, name: str) -> list:
    return svc(bp, name)["envVars"]


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda bp: svc(bp, "commercerank-api").update(type="pserv"), "only Free web services"),
        (lambda bp: svc(bp, "commercerank-api").update(plan="0.5c-512mb"), "plan must be free"),
        (lambda bp: svc(bp, "commercerank-ui").update(plan="starter"), "plan must be free"),
        (lambda bp: svc(bp, "commercerank-ui").update(region="oregon"), "same explicit region"),
        (lambda bp: bp.update(envVarGroups=[{"name": "g", "envVars": []}]), "only 'services'"),
        (lambda bp: bp.update(databases=[{"name": "db"}]), "only 'services'"),
        (lambda bp: bp["services"].append({"type": "worker", "name": "w", "plan": "free"}), "expected exactly"),
        (lambda bp: svc(bp, "commercerank-api").update(disk={"name": "d", "mountPath": "/x"}), "'disk' is not allowed"),
        (lambda bp: svc(bp, "commercerank-api").update(numInstances=2), "'numInstances' is not allowed"),
        (lambda bp: env(bp, "commercerank-api").append({"key": "COMMERCERANK_ID_KEY", "value": "x"}), "HMAC key"),
        (lambda bp: env(bp, "commercerank-api").append({"key": "COMMERCERANK_ARTIFACTS", "value": "/mnt/store"}), "environment must be exactly"),
        (lambda bp: env(bp, "commercerank-api").__setitem__(0, {"key": "COMMERCERANK_MODE", "value": "full"}), "demo mode"),
        (lambda bp: env(bp, "commercerank-api").__setitem__(2, {"key": "COMMERCERANK_API_KEY", "value": "x" * 30}), "never be a literal"),
        (lambda bp: env(bp, "commercerank-api").__setitem__(2, {"key": "COMMERCERANK_API_KEY", "sync": False}), "Render-generated"),
        (lambda bp: svc(bp, "commercerank-api").update(healthCheckPath="/ready"), "healthCheckPath must be /health"),
        (lambda bp: env(bp, "commercerank-ui").__setitem__(1, {"key": "COMMERCERANK_API_URL", "fromService": {"type": "web", "name": "commercerank-api", "property": "hostport"}}), "not an internal host"),
        (lambda bp: env(bp, "commercerank-ui").__setitem__(1, {"key": "COMMERCERANK_API_URL", "value": "http://commercerank-api.onrender.com"}), "https URL"),
        (lambda bp: env(bp, "commercerank-ui").__setitem__(1, {"key": "COMMERCERANK_API_URL"}), "value or sync: false"),
        (lambda bp: env(bp, "commercerank-ui").__setitem__(3, {"key": "COMMERCERANK_API_KEY", "value": "x" * 30}), "never be a literal"),
        (lambda bp: env(bp, "commercerank-ui").__setitem__(3, {"key": "COMMERCERANK_API_KEY", "sync": False}), "copied from the API service"),
        (lambda bp: svc(bp, "commercerank-ui").update(autoDeployTrigger="commit"), "manual"),
        (lambda bp: svc(bp, "commercerank-ui").update(dockerfilePath="./missing.Dockerfile"), "dockerfilePath"),
    ],
)  # fmt: skip
def test_blueprint_rules_catch_unsafe_changes(mutate, expected):
    bp = copy.deepcopy(BLUEPRINT)
    mutate(bp)
    assert any(expected in e for e in rb.project_rules(bp)), rb.project_rules(bp)


def project_copy(tmp_path: Path) -> Path:
    """A minimal project tree (Dockerfiles, demo store metadata, .dockerignore) that the image rules can be run against."""
    import shutil

    for f in ("docker/api.Dockerfile", "docker/ui.Dockerfile", ".dockerignore", "deploy_demo/store/meta.json"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, tmp_path / f)
    return tmp_path


def test_images_may_copy_only_the_synthetic_demo_bundle(tmp_path):
    root = project_copy(tmp_path)
    assert rb.project_rules(BLUEPRINT, root) == []
    api = root / "docker/api.Dockerfile"
    api.write_text(api.read_text() + "\nCOPY artifacts/serving_hmac_none /app/store\n")
    assert any("artifacts/serving_hmac_none" in e and "allow-list" in e for e in rb.project_rules(BLUEPRINT, root))
    api.write_text(api.read_text().replace("COPY artifacts/serving_hmac_none /app/store\n", "COPY . /app\n"))
    assert any("allow-list" in e for e in rb.project_rules(BLUEPRINT, root))
    ui = root / "docker/ui.Dockerfile"
    ui.write_text(ui.read_text() + "\nCOPY deploy_demo/store /app/store\n")  # the UI image must not carry the store
    assert any("commercerank-ui: image copies 'deploy_demo/store'" in e for e in rb.project_rules(BLUEPRINT, root))


def test_the_demo_store_must_be_the_synthetic_persona_store(tmp_path):
    root = project_copy(tmp_path)
    meta_path = root / "deploy_demo/store/meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "key_scheme": "hmac-sha256"}))
    assert any("synthetic-persona store" in e for e in rb.project_rules(BLUEPRINT, root))
    meta_path.write_text(json.dumps({**meta, "demo_ids": ["demo-01", "a" * 64]}))
    assert any("opaque demo id" in e for e in rb.project_rules(BLUEPRINT, root))


def test_the_ui_image_must_copy_the_persona_assets(tmp_path):
    root = project_copy(tmp_path)
    ui = root / "docker/ui.Dockerfile"
    ui.write_text(ui.read_text().replace("COPY app/assets ./app/assets\n", ""))
    assert any("must copy app/assets" in e for e in rb.project_rules(BLUEPRINT, root))


def test_dockerignore_must_keep_data_and_secrets_out_of_the_build_context(tmp_path):
    root = project_copy(tmp_path)
    ignore = root / ".dockerignore"
    ignore.write_text("\n".join(line for line in ignore.read_text().splitlines() if line.strip() != "artifacts"))
    assert any(".dockerignore must exclude" in e and "artifacts" in e for e in rb.project_rules(BLUEPRINT, root))


@pytest.mark.parametrize(
    "path, ok",
    [
        ("deploy_demo/store/pool.parquet", True), ("tests/fixtures/x.parquet", True), ("data/raw/.gitkeep", True),
        ("deploy/env.example", True), ("docs/portfolio_upgrade/evaluation_protocol.md", True),
        ("data/processed/customers.parquet", False), ("artifacts/serving_hmac_none/meta.json", False), (".env", False),
        (".env.local", False), ("reports/demo_v2.md", False), ("internal_docs/a.md", False), ("reports/x.parquet", False),
        ("docs/portfolio_upgrade/01_repository_audit.md", False), ("artifacts/demo_private/demo_mapping.json", False),
        ("models/ranker.pkl", False),
    ],
)  # fmt: skip
def test_release_scope_paths(path, ok):
    assert (scope.path_problems([path]) == []) is ok


def test_secret_patterns_flag_tokens_but_not_test_constructions():
    fake = {  # assembled at run time so this file never contains a token-shaped literal
        "AWS access key id": b"key = " + b"AKIA" + b"Q" * 16,
        "GitHub token": b"ghp_" + b"a1" * 20,
        "private key": b"-----BEGIN " + b"PRIVATE KEY-----",
        "filled COMMERCERANK key": b"COMMERCERANK_API_KEY=" + b"z9" * 16,
        "secret assignment": b'api_key = "' + b"Ab3" * 10 + b'"',
    }
    for rule, data in fake.items():
        assert any(rule in p for p in scope.content_problems("f", data)), rule
    benign = b'API_KEY = "test-api-key-" + "x" * 24\nCOMMERCERANK_API_KEY=\nCOMMERCERANK_API_KEY=${COMMERCERANK_API_KEY:?set}\n'
    assert scope.content_problems("f", benign) == []


def test_ui_keeps_a_full_url_and_the_timeout_is_configurable(monkeypatch):
    from ui_client import ApiClient, default_timeout

    assert normalize_base_url("http://api:8000/") == "http://api:8000"
    assert normalize_base_url(" https://commercerank-api.onrender.com/ ") == "https://commercerank-api.onrender.com"
    assert normalize_base_url("api:8000") == "http://api:8000"  # bare host:port (compose)
    monkeypatch.delenv("COMMERCERANK_API_TIMEOUT", raising=False)
    assert default_timeout() == 5.0 and ApiClient("http://x").timeout == 5.0
    monkeypatch.setenv("COMMERCERANK_API_TIMEOUT", "75")
    assert default_timeout() == 75.0 and ApiClient("http://x").timeout == 75.0
    monkeypatch.setenv("COMMERCERANK_API_TIMEOUT", "not-a-number")
    assert default_timeout() == 5.0
    monkeypatch.setenv("COMMERCERANK_API_TIMEOUT", "9999")
    assert default_timeout() == 120.0


def test_committed_p0_5_decision_is_inconclusive_and_nothing_was_promoted():
    rep = json.loads((ROOT / "reports" / "gate_report_paired.json").read_text())
    assert rep["decision"] == "INCONCLUSIVE" and rep["statistically_accepted"] is False
    assert rep["promotion"]["performed"] is False and rep["promotion"]["automatic"] is False
    assert yaml.safe_load((ROOT / "configs" / "waivers.yaml").read_text())["waivers"] == []
