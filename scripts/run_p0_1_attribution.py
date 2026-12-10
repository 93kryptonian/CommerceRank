"""P0-1 snapshot attribution: 4 feature variants x seeds 42/43/44 (12 fits), scoring, placebo, analysis.

Everything is written under artifacts/experiments/p0_1_attribution/ (never artifacts/ranker, where v1 and v2 live).
There is no force option: an existing artifact is never replaced. Run ONE fit per process (peak RSS is per process).
Sequential by design. Protocol 1.0: early stopping on selection customers, scoring and metrics on reporting customers.

    uv run python scripts/run_p0_1_attribution.py preflight          # checks only: trains and scores nothing
    uv run python scripts/run_p0_1_attribution.py status             # state of every artifact
    uv run python scripts/run_p0_1_attribution.py train --variant v1-full --seed 42
    uv run python scripts/run_p0_1_attribution.py score [--variant V --seed S]   # default: all 12 models
    uv run python scripts/run_p0_1_attribution.py placebo [--seed S]             # v1-full models, default: all 3
    uv run python scripts/run_p0_1_attribution.py analyze [--name attribution]   # paired bootstrap and the table
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

from commercerank.config import CONFIG_DIR, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation.protocol import load_protocol
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.ranking import attribution as at
from commercerank.ranking.registry import VARIANT_NAMES, load_registry
from commercerank.utils.logging import get_logger

log = get_logger()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight", help="verify configuration, populations and paths; trains and scores nothing")
    sub.add_parser("status", help="list every artifact and its state")
    t = sub.add_parser("train", help="fit ONE (variant, seed) model")
    t.add_argument("--variant", required=True, choices=VARIANT_NAMES)
    t.add_argument("--seed", required=True, type=int, choices=at.SEEDS)
    s = sub.add_parser("score", help="score the reporting population and write per-customer metrics")
    s.add_argument("--variant", choices=VARIANT_NAMES)
    s.add_argument("--seed", type=int, choices=at.SEEDS)
    pl_ = sub.add_parser("placebo", help="score the v1-full models with snapshot values permuted within segments")
    pl_.add_argument("--seed", type=int, choices=at.SEEDS)
    a = sub.add_parser("analyze", help="paired bootstrap and the final attribution table")
    a.add_argument("--name", default="attribution")
    return p


def _paths() -> dict[str, Any]:
    s = get_settings()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    rank = s.paths.features_dir / "ranking"
    splits = s.paths.features_dir / "splits"
    fold = load_fold(splits, plan["validation_fold"])
    return {
        "settings": s,
        "plan": plan,
        "root": at.experiment_root(s.paths.artifacts_dir),
        "splits": splits,
        "fold": fold,
        "train_files": sorted(rank.glob("*_train/train.parquet")),
        "valid": rank / fold.name / "eval_sample.parquet",
        "eval": rank / fold.name / "eval_full.parquet",
        "targets": splits / fold.name / "target_customers.parquet",
    }


def preflight() -> int:
    p = _paths()
    registry, protocol = load_registry(), load_protocol()
    ok = True
    print(f"output root: {p['root']}  (v1/v2 live under artifacts/ranker and are never written)")
    for v in VARIANT_NAMES:
        feats = registry.variant_features(v)
        print(f"  variant {v:9s} {len(feats):3d} features  hash {at.feature_hash(feats)[:12]}")
    assert p["fold"].role == "validation"
    at.assert_train_files_allowed(protocol, p["train_files"])
    print(f"  train folds ({len(p['train_files'])}): {[f.parent.name for f in p['train_files']]}")
    for key in ("valid", "eval", "targets"):
        exists = Path(p[key]).exists()
        ok &= exists
        print(f"  {key:8s} {'ok     ' if exists else 'MISSING'} {p[key]}")
    pops = at.verify_protocol(protocol, p["targets"])
    print(f"  protocol {protocol.version}: populations match the registered digests {pops}")
    stale = at.incomplete_runs(p["root"])
    print(f"  incomplete (staging) runs: {len(stale)}")
    print("PREFLIGHT OK" if ok else "PREFLIGHT FAILED")
    return 0 if ok else 1


def status() -> int:
    p = _paths()
    root = p["root"]
    rows = [("models", n) for n in at.all_run_names()]
    rows += [("scores", n) for n in at.all_run_names() + [at.placebo_name(s) for s in at.SEEDS]]
    rows += [("metrics", n) for n in at.all_run_names() + [at.placebo_name(s) for s in at.SEEDS]]
    rows += [("analysis", "attribution")]
    for kind, name in rows:
        print(f"{kind:9s} {name:16s} {at.artifact_status(at.artifact_dir(root, kind, name))}")
    for s in at.incomplete_runs(root):
        print(f"staging   {s.name}  INCOMPLETE")
    return 0


def train(variant: str, seed: int) -> int:
    p = _paths()
    path = at.fit_variant(
        variant, seed, root=p["root"], train_files=p["train_files"], valid_path=p["valid"], plan=p["plan"]
    )
    log.info(
        "fit complete",
        artifact=str(path),
        **{k: at.read_done(path)[k] for k in ("best_iteration", "elapsed_seconds_fit", "peak_rss_mb")},
    )
    return 0


def _con(p: dict[str, Any]):  # type: ignore[no-untyped-def]
    con = connect()
    register_processed_views(con, p["settings"])
    register_fold_eval_views(con, p["splits"], p["fold"], population="reporting")
    return con


def score(variant: str | None, seed: int | None) -> int:
    p = _paths()
    con = _con(p)
    pairs = [(v, s) for v in VARIANT_NAMES for s in at.SEEDS if variant in (None, v) and seed in (None, s)]
    for v, s in pairs:
        name = at.run_name(v, s)
        res = at.score_and_measure(name, root=p["root"], model_name=name, variant=v, eval_path=p["eval"], con=con)
        log.info("scored", name=name, **res)
    return 0


def placebo(seed: int | None) -> int:
    p = _paths()
    con = _con(p)
    for s in [x for x in at.SEEDS if seed in (None, x)]:
        res = at.score_and_measure(
            at.placebo_name(s), root=p["root"], model_name=at.run_name(at.REFERENCE, s), variant=at.REFERENCE,
            eval_path=p["eval"], con=con, placebo_seed=s, targets_path=p["targets"],
        )  # fmt: skip
        log.info("placebo scored", seed=s, **res)
    return 0


def analyze(name: str) -> int:
    p = _paths()
    out = at.run_analysis(p["root"], name=name)
    log.info("analysis complete", artifact=str(out))
    return 0


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.command == "preflight":
        return preflight()
    if a.command == "status":
        return status()
    if a.command == "train":
        return train(a.variant, a.seed)
    if a.command == "score":
        return score(a.variant, a.seed)
    if a.command == "placebo":
        return placebo(a.seed)
    return analyze(a.name)


if __name__ == "__main__":
    sys.exit(main())
