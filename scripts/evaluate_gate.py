"""Day 24: champion/challenger evaluation gate. Exit code 0 = promote allowed, 1 = blocked.

    uv run python scripts/evaluate_gate.py --write-champion        # snapshot the shipped model's validation report
    uv run python scripts/evaluate_gate.py                         # gate reports/ranking_evaluation.json against it
    uv run python scripts/evaluate_gate.py --challenger path.json  # gate another evaluation report
Reads JSON only (no data, no model files), so it runs in CI.

Paired mode (P0-5): per-customer evidence from the P0-1 artifacts (seed-averaged), computed list completeness,
coverage relative to the champion, waivers from configs/waivers.yaml. It reports a decision only: it never writes the
champion and never promotes.

    uv run python scripts/evaluate_gate.py --paired --candidate-variant none --champion-variant v1-full \\
        --challenger reports/v2/ranking_evaluation.json
Exit code: 0 = PASS or WAIVED, 1 = FAIL, 2 = INCONCLUSIVE (never treated as a pass).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import yaml

from commercerank.config import CONFIG_DIR, PROJECT_ROOT
from commercerank.mlops.gate import (
    INCONCLUSIVE,
    ModelEvidence,
    evaluate_gate,
    evaluate_paired_gate,
    snapshot,
    validate_waivers,
)
from commercerank.utils.serialize import round_floats


def load_evidence(root: Path, variant: str) -> ModelEvidence:
    """Verified P0-1 artifacts of one variant (metrics and scores of every seed; hash-checked by ``read_done``)."""
    import polars as pl

    from commercerank.ranking import attribution as at

    names = [at.run_name(variant, s) for s in at.SEEDS]
    for n in names:
        at.read_done(at.artifact_dir(root, "metrics", n))
        at.read_done(at.artifact_dir(root, "scores", n))
    return ModelEvidence(
        name=variant,
        metrics=[pl.read_parquet(at.artifact_dir(root, "metrics", n) / "metrics.parquet") for n in names],
        scores=[pl.read_parquet(at.artifact_dir(root, "scores", n) / "scores.parquet") for n in names],
    )


def as_snapshot(raw: dict, model: str) -> dict:
    """A snapshot is used as given; anything else is a full evaluation report and goes through ``snapshot()``."""
    return raw if "summary" not in raw and "map_12" in raw else snapshot(raw, model)


def run_paired(a: argparse.Namespace, cfg: dict) -> int:
    import numpy as np
    import polars as pl

    from commercerank.config import get_settings
    from commercerank.evaluation.protocol import load_protocol
    from commercerank.ranking import attribution as at

    root, targets_path = a.experiment_root, a.targets
    if root is None or targets_path is None:
        s = get_settings()
        root = root or at.experiment_root(s.paths.artifacts_dir)
        if targets_path is None:
            plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
            targets_path = s.paths.features_dir / "splits" / plan["validation_fold"] / "target_customers.parquet"
    protocol = load_protocol()
    targets = pl.read_parquet(targets_path)
    ids = targets["customer_idx"].to_numpy()
    expected = np.sort(ids[protocol.mask(ids, "reporting")])
    digest = at.reporting_customers_digest(protocol, expected)
    cand, champ = load_evidence(root, a.candidate_variant), load_evidence(root, a.champion_variant)
    for ev in (cand, champ):  # the scored population must be the registered reporting population
        for n in (at.run_name(ev.name, sd) for sd in at.SEEDS):
            got = at.read_done(at.artifact_dir(root, "scores", n))["population_digest"]
            if got != digest:
                raise SystemExit(f"{n}: population digest {got} != registered reporting digest {digest}")
    # the challenger is a full evaluation report (turned into a snapshot) or an already-built snapshot (for example the
    # reporting-population evidence of P0-5); the champion file is a snapshot
    challenger = as_snapshot(json.loads(a.challenger.read_text()), cfg["model"]) if a.challenger else None
    champion = json.loads(a.champion_report.read_text()) if a.champion_report and a.champion_report.exists() else None
    waivers = validate_waivers(yaml.safe_load(a.waivers.read_text())) if a.waivers.exists() else []
    result = evaluate_paired_gate(
        challenger, champion, cfg, cand=cand, champ=champ, expected_customers=expected,
        waivers=waivers, today=a.today,
    )  # fmt: skip
    a.output.write_text(json.dumps(round_floats(result), indent=2, default=str) + "\n")
    for c in result["checks"]:
        print(f"{c['status']:<12} {c['id']:<34} {c['detail']}")
    print(f"DECISION: {result['decision']}  (promotion: not automatic, not performed)")
    return 0 if result["statistically_accepted"] else (2 if result["decision"] == INCONCLUSIVE else 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenger", type=Path, default=None)
    ap.add_argument("--paired", action="store_true", help="paired per-customer gate on the P0-1 artifacts")
    ap.add_argument("--candidate-variant", default="none")
    ap.add_argument("--champion-variant", default="v1-full")
    ap.add_argument(
        "--champion-report", type=Path, default=CONFIG_DIR / "champion.json", help="champion snapshot (paired)"
    )
    ap.add_argument("--experiment-root", type=Path, default=None)
    ap.add_argument(
        "--targets", type=Path, default=None, help="target_customers.parquet of the validation fold (paired)"
    )
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "gate.yaml", help="gate configuration")
    ap.add_argument("--waivers", type=Path, default=CONFIG_DIR / "waivers.yaml")
    ap.add_argument(
        "--today", type=date.fromisoformat, default=None, help="evaluation date for waiver expiry (default today)"
    )
    ap.add_argument("--champion", type=Path, default=CONFIG_DIR / "champion.json")
    ap.add_argument("--write-champion", action="store_true")
    ap.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "gate_report.json")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    if a.paired:
        if a.output == PROJECT_ROOT / "reports" / "gate_report.json":
            a.output = PROJECT_ROOT / "reports" / "gate_report_paired.json"  # never overwrite the legacy report
        if a.write_champion:
            raise SystemExit("--write-champion is a separate explicit action and cannot be combined with --paired")
        return run_paired(a, cfg)
    a.challenger = a.challenger or PROJECT_ROOT / "reports" / "ranking_evaluation.json"
    print(
        "legacy mode: unpaired snapshot rules only; statistical rules are NOT evaluated (use --paired)", file=sys.stderr
    )
    snap = snapshot(json.loads(a.challenger.read_text()), cfg["model"])
    if a.write_champion:
        a.champion.write_text(json.dumps(round_floats(snap), indent=2) + "\n")
        print(f"champion written: MAP@12 {snap['map_12']:.5f} on {snap['fold']}")
        return 0
    result = evaluate_gate(snap, json.loads(a.champion.read_text()), cfg)
    a.output.write_text(json.dumps(round_floats({"challenger": snap, **result}), indent=2) + "\n")
    for c in result["checks"]:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['rule']:<36} {c['detail']}")
    print("GATE:", "PASSED" if result["passed"] else "BLOCKED")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
