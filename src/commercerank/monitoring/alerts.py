"""Alert rules over the service metrics snapshot (what a CloudWatch alarm set would watch)."""

from __future__ import annotations

from typing import Any

DEFAULT_THRESHOLDS = {
    "p95_latency_ms": 200.0,  # business-plan latency target
    "error_rate": 0.01,
    "fallback_rate": 0.30,  # share of recommendation requests served from the popularity fallback
    "empty_recommendation_rate": 0.0,  # an empty list is always a defect
    "min_requests": 20,  # rates below this many requests are too noisy to alert on
}


def evaluate(snapshot: dict[str, Any], thresholds: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """Return the alerts that currently fire (empty list = healthy)."""
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    alerts: list[dict[str, Any]] = []

    def fire(name: str, value: float, limit: float, severity: str) -> None:
        alerts.append({"alert": name, "value": round(value, 4), "threshold": limit, "severity": severity})

    p95 = snapshot["latency_ms"]["p95"]
    if snapshot["latency_ms"]["window"] >= t["min_requests"] and p95 > t["p95_latency_ms"]:
        fire("high_latency_p95", p95, t["p95_latency_ms"], "warning")
    if snapshot["request_count"] >= t["min_requests"] and snapshot["error_rate"] > t["error_rate"]:
        fire("high_error_rate", snapshot["error_rate"], t["error_rate"], "critical")
    if snapshot["recommendation_requests"] >= t["min_requests"]:
        if snapshot["fallback_rate"] > t["fallback_rate"]:
            fire("high_fallback_rate", snapshot["fallback_rate"], t["fallback_rate"], "warning")
        if snapshot["empty_recommendation_rate"] > t["empty_recommendation_rate"]:
            fire(
                "empty_recommendations",
                snapshot["empty_recommendation_rate"],
                t["empty_recommendation_rate"],
                "critical",
            )
    return alerts


def prometheus_text(snapshot: dict[str, Any]) -> str:
    """Prometheus exposition format (scrapable, and mappable to CloudWatch custom metrics)."""
    lat = snapshot["latency_ms"]
    lines = [
        "# TYPE commercerank_requests_total counter",
        f"commercerank_requests_total {snapshot['request_count']}",
        "# TYPE commercerank_errors_total counter",
        f"commercerank_errors_total {snapshot['error_count']}",
        "# TYPE commercerank_fallback_rate gauge",
        f"commercerank_fallback_rate {snapshot['fallback_rate']:.6f}",
        "# TYPE commercerank_empty_recommendation_rate gauge",
        f"commercerank_empty_recommendation_rate {snapshot['empty_recommendation_rate']:.6f}",
        "# TYPE commercerank_latency_ms gauge",
    ]
    lines += [
        f'commercerank_latency_ms{{quantile="{q}"}} {lat[p]}'
        for q, p in (("0.5", "p50"), ("0.95", "p95"), ("0.99", "p99"))
    ]
    lines += ["# TYPE commercerank_requests_by_endpoint_total counter"]
    lines += [
        f'commercerank_requests_by_endpoint_total{{endpoint="{e}"}} {n}'
        for e, n in snapshot["requests_by_endpoint"].items()
    ]
    return "\n".join(lines) + "\n"
