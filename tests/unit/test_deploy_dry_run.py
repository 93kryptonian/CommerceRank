"""AWS deploy.sh in DRY RUN only (P0-7 D1-D4): no AWS call is made; the printed plan is checked."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy" / "aws" / "deploy.sh"
pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git"
)


def dry_run(tmp_path: Path, scheme: str | None, *args: str, **env: str) -> subprocess.CompletedProcess:
    store = tmp_path / "store"
    store.mkdir(exist_ok=True)
    (store / "meta.json").write_text(json.dumps({"model_version": "t"} | ({"key_scheme": scheme} if scheme else {})))
    e = {
        **os.environ,
        "AWS_PROFILE": "dry",
        "BUCKET": "dry-bucket",
        "ALLOWED_CIDR": "203.0.113.7/32",
        "DRY_RUN": "1",
        "STORE_DIR": str(store),
        **env,
    }
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=e, cwd=ROOT, timeout=60)


def test_plan_creates_the_log_group_with_retention_and_uses_an_immutable_sha_tag(tmp_path):
    r = dry_run(tmp_path, "hmac-sha256")
    sha = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert "aws logs create-log-group --log-group-name /commercerank/api" in out  # D1
    assert "put-retention-policy" in out and "--retention-in-days 30" in out
    assert f"commercerank-api:{sha}" in out and ":latest" not in out and "IMMUTABLE" in out  # D3
    assert "skipping alarms" in out and "Heartbeat" not in out  # D2: no alarms without a metrics publisher
    assert "dry run: nothing was executed" in out


def test_store_step_refuses_a_store_that_is_not_hmac_keyed(tmp_path):
    r = dry_run(tmp_path, None, "store")
    assert r.returncode == 2 and "not an HMAC-keyed store" in r.stdout


def test_open_cidr_is_refused(tmp_path):
    r = dry_run(tmp_path, "hmac-sha256", ALLOWED_CIDR="0.0.0.0/0")
    assert r.returncode == 2 and "must not be open" in r.stdout


def test_alarms_are_planned_only_with_a_publisher(tmp_path):
    r = dry_run(tmp_path, "hmac-sha256", "alarms", PUBLISHER_DEPLOYED="1")
    assert r.returncode == 0 and "put-metric-alarm" in r.stdout
