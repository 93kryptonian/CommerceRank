"""Poll the API's /metrics and publish custom metrics to CloudWatch every minute (run next to the container on EC2).

    uv run --with boto3 python scripts/publish_cloudwatch_metrics.py --url http://127.0.0.1:8000 --interval 60
The instance role (deploy/aws/iam-ec2-policy.json) allows PutMetricData only in the CommerceRank namespace; no keys are used.
Add --dry-run to print what would be sent. Not yet run against a real account.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

from commercerank.monitoring.cloudwatch import NAMESPACE, to_metric_data


def fetch(url: str) -> dict:
    with urllib.request.urlopen(f"{url}/metrics", timeout=5) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--region", default="ap-southeast-3")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    client = None
    if not a.dry_run:
        import boto3  # imported here: only needed on the instance

        client = boto3.client("cloudwatch", region_name=a.region)
    while True:
        try:
            data = to_metric_data(fetch(a.url))
        except Exception as exc:  # service down: publish nothing, the missing heartbeat raises the alarm
            print(f"fetch failed: {type(exc).__name__}")
            data = []
        if data:
            if client is None:
                print(json.dumps(data)[:400])
            else:
                client.put_metric_data(Namespace=NAMESPACE, MetricData=data)
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
