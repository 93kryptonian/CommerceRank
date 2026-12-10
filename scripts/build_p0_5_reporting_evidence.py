"""P0-5 evidence preparation: reporting-population snapshots (baseline MAP@12, stale-slot share) from stored artifacts.

Read-only with respect to every existing input. No training, no model scoring or inference: the candidate lists come
from the P0-1 score artifacts (already stored) and the baseline lists from the stored candidate ranks. Reporting
customers only (protocol 1.0, customer_idx parity), fold w01_validation. It does NOT run the paired gate.

    uv run python scripts/build_p0_5_reporting_evidence.py

Output (new, versioned, never replaced; refuses if it exists): artifacts/experiments/p0_5_reporting_evidence/
    snapshots/baselines/   baseline top-12 metrics and exposure, per-customer AP, definitions, cross-checks
    snapshots/none/        gate snapshot of the P0-1 candidate (seed-averaged) + per-seed details
    snapshots/v1-full/     gate snapshot of the P0-1 champion reference (seed-averaged) + per-seed details
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from commercerank.config import CONFIG_DIR, PROJECT_ROOT, get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_processed_views
from commercerank.evaluation import reporting_evidence as re_
from commercerank.evaluation.compare import exposure, per_customer, ranks_from_scores, register_ranked
from commercerank.evaluation.protocol import load_protocol
from commercerank.evaluation.split import load_fold, register_fold_eval_views
from commercerank.evaluation.stats import bootstrap_mean_ci
from commercerank.ranking import attribution as at
from commercerank.retrieval.baselines import BaselineSpec, build_recs, popularity_table
from commercerank.retrieval.hybrid import POPULARITY
from commercerank.utils.logging import get_logger
from commercerank.utils.serialize import round_floats

log = get_logger()
EXPERIMENT = "p0_5_reporting_evidence"
CANDIDATE, CHAMPION = "none", "v1-full"
CATALOG_DAYS = 28
FINGERPRINT = PROJECT_ROOT / "reports" / "data_fingerprint.json"

DEFINITIONS = {
    "ranking_metric": (
        "MAP@12, evaluation/metrics.py::per_customer_metrics (AP = sum P@r*rel_r / min(m, 12)), mean over the "
        "evaluation population; customers without a list score 0. Binary labels = distinct articles bought in the "
        "target week."
    ),
    "baseline_map_12": (
        "best_baseline_map_12 = max MAP@12 over the non-model methods popularity, repurchase, ALS, hybrid "
        "(mlops/gate.py::snapshot: max over every summary entry except the model)."
    ),
    "stale_slot_share": (
        "evaluation/compare.py::exposure: share of top-12 recommendation slots filled with articles that were not "
        f"sold in the last {CATALOG_DAYS} days up to the fold cutoff (active catalogue = distinct articles in "
        "hist_interactions with 0 <= cutoff - t_dat < 28)."
    ),
    "candidate_lists": (
        "ranks_from_scores (higher score first, ties by article_idx) over the stored P0-1 scores of each seed; "
        "snapshot values are means over seeds 42/43/44 (per-customer AP is averaged over seeds first, as in the "
        "paired gate)."
    ),
    "baseline_lists": (
        "scripts/evaluate_ranking.py definitions: popularity = src_popularity list; repurchase = "
        "build_recs(repurchase, half_life=3); ALS = src_als then popularity; hybrid = final_rank. Rebuilt from the "
        "stored rank columns of eval_full.parquet (evaluation/reporting_evidence.py); popularity and repurchase are "
        "cross-checked against the original SQL code on the same customers."
    ),
}


def sha(p: Path) -> str:
    return at.sha256_file(p)


def power_state() -> str:
    try:
        return subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]
    except Exception:  # pragma: no cover - platform specific
        return "unknown"


def exposure_and_metrics(con: Any, lists: pl.DataFrame, cutoff: Any) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Original compare.py code on a list table with ranks 1..12: per-customer metrics and exposure."""
    register_ranked(con, "ev_list", lists)
    return per_customer(con, "ev_list", 12), exposure(con, "ev_list", cutoff, 12)


def main() -> int:
    t0 = time.time()
    s = get_settings()
    plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
    protocol = load_protocol()
    splits = s.paths.features_dir / "splits"
    fold = load_fold(splits, plan["validation_fold"])
    assert fold.role == "validation" and fold.name == "w01_validation", fold
    protocol.assert_fold_allowed(fold.name, fold.role)  # refuses the spent test week
    p0_1 = at.experiment_root(s.paths.artifacts_dir)
    out_root = s.paths.artifacts_dir / "experiments" / EXPERIMENT
    eval_path = s.paths.features_dir / "ranking" / fold.name / "eval_full.parquet"
    targets_path = splits / fold.name / "target_customers.parquet"
    labels_path = splits / fold.name / "labels.parquet"
    for n in (CANDIDATE, CHAMPION, "baselines"):
        if at.artifact_status(at.artifact_dir(out_root, "snapshots", n)) != "absent":
            raise SystemExit(f"{out_root}/snapshots/{n} already exists; it is never replaced")

    # ---- population and input integrity -------------------------------------------------------------------------
    ids = pl.read_parquet(targets_path, columns=["customer_idx"])["customer_idx"].to_numpy()
    found = at.verify_protocol(protocol, targets_path)  # raises unless both populations match the registered digests
    print("protocol populations match the registered digests:", found)
    reporting = np.sort(ids[protocol.mask(ids, "reporting")])
    digest = at.reporting_customers_digest(protocol, reporting)
    assert reporting.size == 36065, reporting.size
    inputs: dict[str, Any] = {
        "candidate_rows": {"path": str(eval_path.relative_to(PROJECT_ROOT)), "sha256": sha(eval_path)},
        "target_customers": {"path": str(targets_path.relative_to(PROJECT_ROOT)), "sha256": sha(targets_path)},
        "labels": {"path": str(labels_path.relative_to(PROJECT_ROOT)), "sha256": sha(labels_path)},
        "evaluation_yaml": {"path": "configs/evaluation.yaml", "sha256": sha(CONFIG_DIR / "evaluation.yaml")},
        "data_fingerprint": {"path": "reports/data_fingerprint.json", "sha256": sha(FINGERPRINT)},
        "p0_1_artifacts": {},
    }  # fmt: skip
    for variant in (CANDIDATE, CHAMPION):
        for sd in at.SEEDS:
            n = at.run_name(variant, sd)
            for kind in ("scores", "metrics"):
                d = at.artifact_dir(p0_1, kind, n)
                done = at.read_done(d)  # raises unless complete and hash-verified
                if kind == "scores" and done["population_digest"] != digest:
                    raise SystemExit(f"{n}: population digest differs from the registered reporting digest")
                inputs["p0_1_artifacts"][f"{kind}/{n}"] = {
                    "done_sha256": sha(d / "DONE.json"), "file_sha256": done["files"][f"{kind}.parquet"]["sha256"],
                    "row_key_digest": done.get("row_key_digest"),
                }  # fmt: skip

    # ---- stored candidate rows: reporting customers only --------------------------------------------------------
    cand = (
        pl.scan_parquet(eval_path)
        .select("customer_idx", "article_idx", *re_.RANK_COLUMNS)
        .filter((pl.col("customer_idx") % 2) == protocol.reporting_parity)
        .collect()
    )
    got = np.sort(cand["customer_idx"].unique().to_numpy())
    assert np.array_equal(got, reporting), "stored candidate rows do not cover exactly the reporting customers"
    assert (cand["customer_idx"].to_numpy() % 2 == protocol.reporting_parity).all(), "a selection customer is present"
    structure = re_.rank_structure(cand)
    print("rank structure:", structure)
    if not structure["ok"]:
        raise SystemExit("stored rank columns do not reproduce the baseline lists; stopping (nothing written)")
    lists = re_.baseline_lists(cand)

    # ---- evaluation context: reporting customers only -----------------------------------------------------------
    con = connect()
    register_processed_views(con, s)
    register_fold_eval_views(con, splits, fold, population="reporting")
    n_targets = con.execute("SELECT count(*) FROM fold_targets").fetchall()[0][0]
    n_odd_off = con.execute("SELECT count(*) FROM fold_targets WHERE customer_idx % 2 <> 1").fetchall()[0][0]
    n_lab_off = con.execute("SELECT count(*) FROM fold_labels WHERE customer_idx % 2 <> 1").fetchall()[0][0]
    assert n_targets == 36065 and n_odd_off == 0 and n_lab_off == 0, (n_targets, n_odd_off, n_lab_off)

    # ---- baselines ----------------------------------------------------------------------------------------------
    base: dict[str, Any] = {}
    base_ap: dict[str, np.ndarray] = {}
    seg_ref: np.ndarray | None = None
    for name in re_.BASELINES:
        pc, expo = exposure_and_metrics(con, lists[name], fold.cutoff)
        n_list = int(lists[name].group_by("customer_idx").len()["len"].min())
        if seg_ref is None:
            seg_ref = pc["history_segment"].to_numpy()
        base_ap[name] = pc["ap"].to_numpy()
        base[name] = {
            "map_12": float(pc["ap"].mean()), "ndcg_12": float(pc["ndcg"].mean()),
            "recall_12": float(pc["recall"].mean()),
            "n_customers": int(pc.height), "min_list_length": n_list, "exposure": expo,
            "segments": {
                g: float(pc.filter(pl.col("history_segment") == g)["ap"].mean())
                for g in sorted(pc["history_segment"].unique().to_list())
            },
        }  # fmt: skip
        print(
            f"baseline {name:11s} MAP@12 {base[name]['map_12']:.5f}  "
            f"stale {expo['stale_slot_share']:.6f}  n={pc.height}"
        )
    assert all(b["n_customers"] == 36065 and b["min_list_length"] == 12 for b in base.values())
    best_name = max(base, key=lambda k: base[k]["map_12"])
    best = base[best_name]["map_12"]

    # cross-check popularity and repurchase against the original SQL baseline code (same customers, no model involved)
    popularity_table(
        con, fold, "pop_list", 200, window_days=POPULARITY["window_days"], half_life=POPULARITY["half_life"]
    )
    sql_pop = con.sql(
        "SELECT t.customer_idx, p.article_idx, p.rank::INTEGER AS rank "
        "FROM fold_targets t CROSS JOIN pop_list p WHERE p.rank <= 12"
    ).pl()
    build_recs(con, fold, BaselineSpec("repurchase", {"half_life": 3}), 12)
    sql_rep = con.sql("SELECT customer_idx, article_idx, rank FROM recs").pl()
    cross = {
        "popularity_lists_identical_to_original_sql": re_.lists_equal(lists["popularity"], sql_pop),
        "repurchase_lists_identical_to_original_sql": re_.lists_equal(lists["repurchase"], sql_rep),
    }
    print("cross-check against original baseline SQL:", cross)
    if not all(cross.values()):
        raise SystemExit(
            "reconstructed baseline lists differ from the original SQL baselines; stopping (nothing written)"
        )

    # ---- candidate and champion reference: stored P0-1 scores -> original ranking and metric code ---------------
    snaps: dict[str, dict[str, Any]] = {}
    details: dict[str, dict[str, Any]] = {}
    for variant in (CANDIDATE, CHAMPION):
        ap_by_seed, rec200, cov, stale, per_seed = [], [], [], [], {}
        segments = None
        for sd in at.SEEDS:
            n = at.run_name(variant, sd)
            scores = pl.read_parquet(at.artifact_dir(p0_1, "scores", n) / "scores.parquet")
            ranked = ranks_from_scores(scores, 200)
            lens = ranked.group_by("customer_idx").len()
            complete = float(lens["len"].min() >= 12 and lens.height == reporting.size)
            register_ranked(con, "ev_cand", ranked)
            pc12, pc200 = per_customer(con, "ev_cand", 12), per_customer(con, "ev_cand", 200)
            expo = exposure(con, "ev_cand", fold.cutoff, 12)
            stored = pl.read_parquet(at.artifact_dir(p0_1, "metrics", n) / "metrics.parquet").sort("customer_idx")
            assert np.array_equal(stored["customer_idx"].to_numpy(), pc12["customer_idx"].to_numpy())
            max_diff = float(np.abs(stored["ap"].to_numpy() - pc12["ap"].to_numpy()).max())
            assert max_diff < 1e-9, f"{n}: recomputed AP differs from the stored P0-1 metrics by {max_diff}"
            if segments is None:
                segments = pc12["history_segment"].to_numpy()
            assert np.array_equal(segments, seg_ref), "segment labels differ between lists"
            ap_by_seed.append(pc12["ap"].to_numpy())
            rec200.append(float(pc200["recall"].mean()))
            cov.append(expo["catalog_coverage"])
            stale.append(expo["stale_slot_share"])
            per_seed[str(sd)] = {
                "map_12": float(pc12["ap"].mean()), "recall_200": rec200[-1], "catalog_coverage": cov[-1],
                "stale_slot_share": stale[-1], "exposure": expo, "lists_complete": complete,
                "max_abs_ap_difference_vs_stored_p0_1_metrics": max_diff,
            }  # fmt: skip
            print(
                f"{n}: MAP@12 {pc12['ap'].mean():.5f}  stale {expo['stale_slot_share']:.6f}  "
                f"Recall@200 {rec200[-1]:.5f}  max|dAP| vs stored {max_diff:.1e}"
            )
        mean_ap = np.mean(np.vstack(ap_by_seed), axis=0)
        _, lo, hi = bootstrap_mean_ci(mean_ap)
        snaps[variant] = re_.make_snapshot(
            variant=variant, fold=fold.name, n_customers=int(mean_ap.size), ap_by_seed=ap_by_seed,
            segments=segments if segments is not None else np.array([]), recall200_by_seed=rec200,
            coverage_by_seed=cov, stale_by_seed=stale,
            lists_complete=min(v["lists_complete"] for v in per_seed.values()),
            best_baseline_map_12=best, ci=(lo, hi),
        )  # fmt: skip
        details[variant] = {"per_seed": per_seed, "stale_slot_share_max_over_seeds": float(max(stale))}

    # ---- write (atomic, never replaced) -------------------------------------------------------------------------
    common = {
        "experiment": EXPERIMENT, "population": "reporting", "protocol_version": protocol.version, "fold": fold.name,
        "customers": int(reporting.size), "population_digest": digest, "definitions": DEFINITIONS, "inputs": inputs,
        "code": {
            "script_sha256": sha(Path(__file__)), "module_sha256": sha(Path(re_.__file__)),
            "gate_yaml_sha256": sha(CONFIG_DIR / "gate.yaml"),
        },
        "git": at.git_state(), "power": power_state(),
        "no_training_no_scoring": "no model file is read; candidate lists come from stored score artifacts",
        "not_accessed": "w00_test (spent fold)",
    }  # fmt: skip
    base_doc = {
        "baselines": base, "best_baseline": best_name, "best_baseline_map_12": best, "rank_structure": structure,
        "cross_checks": cross, "fusion_quotas": {"repurchase": 50, "als": 25, "content": 25, "popularity": 100},
    }  # fmt: skip

    def w_base(d: Path) -> None:
        (d / "baselines.json").write_text(json.dumps(round_floats(base_doc), indent=2, default=str) + "\n")
        pl.DataFrame(
            {"customer_idx": reporting, "history_segment": seg_ref, **{k: v for k, v in base_ap.items()}}
        ).write_parquet(d / "baseline_customer_ap.parquet", compression="zstd")

    at.write_artifact(out_root, "snapshots", "baselines", w_base, {**common, "detail": "baseline MAP@12 and exposure",
                      "best_baseline": best_name, "best_baseline_map_12": best})  # fmt: skip
    for variant in (CANDIDATE, CHAMPION):

        def w_snap(d: Path, v: str = variant) -> None:
            (d / "snapshot.json").write_text(json.dumps(round_floats(snaps[v]), indent=2) + "\n")
            (d / "details.json").write_text(json.dumps(round_floats(details[v]), indent=2, default=str) + "\n")

        at.write_artifact(out_root, "snapshots", variant, w_snap, {**common, "variant": variant,
                          "map_12": snaps[variant]["map_12"], "stale_slot_share": snaps[variant]["stale_slot_share"],
                          "best_baseline_map_12": best})  # fmt: skip
    print(f"written under {out_root} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
