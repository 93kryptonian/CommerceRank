"""CloudWatch metric mapping and deployment-file sanity checks (no AWS access needed)."""

import json
import subprocess
from pathlib import Path

from commercerank.monitoring.cloudwatch import to_metric_data

ROOT = Path(__file__).resolve().parents[2]
SNAP = {"model_version": "v1", "request_count": 10, "error_rate": 0.0, "fallback_rate": 0.1, "empty_recommendation_rate": 0.0,
        "latency_ms": {"p50": 1.0, "p95": 2.0, "p99": 3.0, "window": 10}}  # fmt: skip


def test_metric_data_has_heartbeat_and_alarm_inputs():
    names = {m["MetricName"]: m for m in to_metric_data(SNAP)}
    assert names["Heartbeat"]["Value"] == 1.0
    assert {"LatencyP95Ms", "ErrorRate", "FallbackRate", "EmptyRecommendationRate"} <= set(names)
    assert names["LatencyP95Ms"]["Unit"] == "Milliseconds"
    assert all(m["Dimensions"] == [{"Name": "ModelVersion", "Value": "v1"}] for m in names.values())


def test_every_alarm_metric_is_published():
    alarms = (ROOT / "deploy/aws/alarms.sh").read_text()
    published = {m["MetricName"] for m in to_metric_data(SNAP)}
    used = {line.split()[2] for line in alarms.splitlines() if line.startswith("alarm ")}
    assert used and used <= published


def test_iam_policy_is_least_privilege():
    pol = json.loads((ROOT / "deploy/aws/iam-ec2-policy.json").read_text())
    actions = {a for s in pol["Statement"] for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])}
    assert not any(a.endswith("*") for a in actions)  # no wildcard actions
    assert not {a for a in actions if a.startswith("s3:Put") or a.startswith("s3:Delete") or a.startswith("iam:")}
    put = next(s for s in pol["Statement"] if "cloudwatch:PutMetricData" in s["Action"])
    assert put["Condition"]["StringEquals"]["cloudwatch:namespace"] == "CommerceRank"


def test_deploy_script_dry_run_executes_nothing_and_refuses_open_cidr():
    env = {"PATH": "/usr/bin:/bin", "AWS_PROFILE": "x", "BUCKET": "b", "ALLOWED_CIDR": "203.0.113.7/32", "DRY_RUN": "1"}
    ok = subprocess.run([str(ROOT / "deploy/aws/deploy.sh"), "bucket"], env=env, capture_output=True, text=True)
    assert ok.returncode == 0 and "nothing was executed" in ok.stdout and "create-bucket" in ok.stdout
    bad = subprocess.run(
        [str(ROOT / "deploy/aws/deploy.sh")], env={**env, "ALLOWED_CIDR": "0.0.0.0/0"}, capture_output=True, text=True
    )
    assert bad.returncode == 2
    no_profile = {k: v for k, v in env.items() if k != "AWS_PROFILE"}
    assert subprocess.run([str(ROOT / "deploy/aws/deploy.sh")], env=no_profile, capture_output=True).returncode != 0
