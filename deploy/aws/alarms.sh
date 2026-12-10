#!/usr/bin/env bash
# CloudWatch alarms on the custom metrics published by scripts/publish_cloudwatch_metrics.py (namespace CommerceRank).
# Thresholds mirror src/commercerank/monitoring/alerts.py. Set TOPIC_ARN to an SNS topic to be notified.
set -euo pipefail
REGION="${REGION:-ap-southeast-3}"; ACTIONS=(); [[ -n "${TOPIC_ARN:-}" ]] && ACTIONS=(--alarm-actions "$TOPIC_ARN")
alarm() {  # name metric statistic threshold comparison description
  echo "+ aws cloudwatch put-metric-alarm --alarm-name commercerank-$1 (metric $2 $3 $5 $4)"
  [[ "${DRY_RUN:-1}" == "1" ]] || aws cloudwatch put-metric-alarm --region "$REGION" --alarm-name "commercerank-$1" \
    --namespace CommerceRank --metric-name "$2" --statistic "$3" --period 300 --evaluation-periods 2 --threshold "$4" \
    --comparison-operator "$5" --treat-missing-data breaching --alarm-description "$6" "${ACTIONS[@]}"
}
alarm latency-p95  LatencyP95Ms          Maximum 200  GreaterThanThreshold "p95 latency above the 200 ms target"
alarm error-rate   ErrorRate             Maximum 0.01 GreaterThanThreshold "5xx rate above 1%"
alarm fallback     FallbackRate          Maximum 0.30 GreaterThanThreshold "more than 30% of recommendations are popularity fallbacks"
alarm empty-lists  EmptyRecommendationRate Maximum 0  GreaterThanThreshold "an empty recommendation list was served"
alarm heartbeat    Heartbeat             Sum     1    LessThanThreshold    "no heartbeat: service or publisher down (missing data counts as breaching)"
