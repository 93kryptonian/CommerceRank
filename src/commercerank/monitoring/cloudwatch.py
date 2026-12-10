"""Map the service metrics snapshot to CloudWatch custom metrics (pure function; the AWS call lives in the script)."""

from __future__ import annotations

from typing import Any

NAMESPACE = "CommerceRank"


def to_metric_data(snapshot: dict[str, Any], dimensions: list[dict[str, str]] | None = None) -> list[dict[str, Any]]:
    """CloudWatch MetricData entries. `Heartbeat` is always 1 so a missing datapoint means the publisher or service is down."""
    dims = dimensions or [{"Name": "ModelVersion", "Value": str(snapshot["model_version"])}]
    values = [
        ("LatencyP95Ms", snapshot["latency_ms"]["p95"], "Milliseconds"),
        ("LatencyP99Ms", snapshot["latency_ms"]["p99"], "Milliseconds"),
        ("ErrorRate", snapshot["error_rate"], "None"),
        ("FallbackRate", snapshot["fallback_rate"], "None"),
        ("EmptyRecommendationRate", snapshot["empty_recommendation_rate"], "None"),
        ("RequestCount", snapshot["request_count"], "Count"),
        ("Heartbeat", 1, "Count"),
    ]
    return [{"MetricName": n, "Value": float(v), "Unit": u, "Dimensions": dims} for n, v, u in values]
