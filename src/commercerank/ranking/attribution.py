"""P0-1 snapshot attribution: library behind ``scripts/run_p0_1_attribution.py``.

Question: how much does the ranker depend on the six end-of-data customer snapshot columns (``s_*``)? Four feature
sets (registry variants ``v1-full``, ``age-only``, ``no-age``, ``none``) x seeds 42/43/44 = 12 fits, plus a scoring-time
placebo that permutes the snapshot values within history segments for the v1-full models (no training).

Evaluation protocol 1.0 (docs/model-evaluation.md): early stopping uses selection customers only,
every reported number uses reporting customers only, the spent test week is never touched, and the reporting population
is NOT an untouched holdout. The untimestamped snapshot cannot prove or disprove historical leakage: this experiment
measures dependence of the model on the attributes and nothing more.

Artifact safety (everything lives under one new root, ``artifacts/experiments/p0_1_attribution/``):

* every artifact is a directory ``<kind>/<name>/`` whose completeness is certified by ``DONE.json`` (file hashes, sizes,
  configuration, metadata); it is written last, inside a staging directory that is renamed into place atomically;
* an existing artifact, complete or not, is never replaced (there is no force option); a crash leaves only a staging
  directory, which is clearly incomplete and is the only thing a retry may remove;
* existing v1/v2 artifacts and historical reports are outside the root and are never written.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
import polars as pl

from commercerank.evaluation.compare import per_customer, ranks_from_scores, register_ranked
from commercerank.evaluation.protocol import Protocol, ProtocolViolation, load_protocol
from commercerank.ranking.dataset import STATIC_COLS
from commercerank.ranking.registry import VARIANT_NAMES, Registry, feature_hash, load_registry
from commercerank.ranking.train import (
    RankerParams,
    feature_importance,
    load_dataset,
    load_model,
    save_model,
    train_ranker,
)

SEEDS = (42, 43, 44)
REFERENCE = "v1-full"
PLACEBO = "placebo"
EXPERIMENT = "p0_1_attribution"
MARGIN = 0.0005  # owner-approved practical-equivalence half-width for the overall MAP@12 comparison
Status = Literal["absent", "incomplete", "corrupt", "complete"]


class ArtifactError(Exception):
    """An artifact cannot be written or trusted (it exists, is incomplete, or fails its integrity check)."""


class ArtifactExists(ArtifactError):
    """The artifact already exists in some state; this code never replaces it."""


# ----------------------------------------------------------------------------------------------------- naming, paths
def run_name(variant: str, seed: int) -> str:
    if variant not in VARIANT_NAMES:
        raise ValueError(f"unknown variant {variant!r}")
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}, got {seed}")
    return f"{variant}_s{seed}"


def placebo_name(seed: int) -> str:
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}, got {seed}")
    return f"{PLACEBO}_s{seed}"


def all_run_names() -> list[str]:
    return [run_name(v, s) for v in VARIANT_NAMES for s in SEEDS]


def artifact_dir(root: Path, kind: str, name: str) -> Path:
    return root / kind / name


def experiment_root(artifacts_dir: Path) -> Path:
    """The dedicated, versioned output root. Never ``artifacts/ranker`` (where v1 and v2 live)."""
    return artifacts_dir / "experiments" / EXPERIMENT


# ------------------------------------------------------------------------------------------------ integrity helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def row_key_digest(customer_idx: np.ndarray, article_idx: np.ndarray) -> str:
    """SHA-256 over the ordered (customer, article) row keys: equal digests mean identical scored rows."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(customer_idx, dtype="<i8").tobytes())
    h.update(np.ascontiguousarray(article_idx, dtype="<i8").tobytes())
    return h.hexdigest()


def peak_rss_mb() -> float:
    """Peak resident set size of THIS process in MB. Run one fit per process so the number is per fit."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1 << 20) if sys.platform == "darwin" else rss / 1024, 1)  # macOS: bytes, Linux: KB


def git_state() -> dict[str, Any]:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
        return {"commit": head, "dirty_working_tree": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty_working_tree": None}


def artifact_status(final: Path) -> Status:
    """absent | incomplete (no DONE.json) | corrupt (DONE.json disagrees with the files) | complete."""
    if not final.exists():
        return "absent"
    done = final / "DONE.json"
    if not done.is_file():
        return "incomplete"
    try:
        meta = json.loads(done.read_text())
        files = meta["files"]
        if not meta.get("complete") or not files:
            return "corrupt"
        on_disk = {p.name for p in final.iterdir() if p.is_file() and p.name != "DONE.json"}
        if on_disk != set(files):
            return "corrupt"
        for name, info in files.items():
            p = final / name
            if p.stat().st_size != info["size"] or sha256_file(p) != info["sha256"]:
                return "corrupt"
    except (OSError, ValueError, KeyError, TypeError):
        return "corrupt"
    return "complete"


def read_done(final: Path) -> dict[str, Any]:
    if artifact_status(final) != "complete":
        raise ArtifactError(f"{final} is not a complete artifact ({artifact_status(final)})")
    out: dict[str, Any] = json.loads((final / "DONE.json").read_text())
    return out


Writer = Callable[[Path], dict[str, Any] | None]


def write_artifact(root: Path, kind: str, name: str, writer: Writer, meta: dict[str, Any]) -> Path:
    """Create ``root/kind/name`` atomically; refuse if it exists in any state.

    ``writer`` fills a staging directory with flat files and may return extra metadata. DONE.json is written last, then
    the staging directory is renamed into place (``os.rename`` also fails if the target exists and is not empty).
    On any failure the staging directory stays behind, without DONE.json, as evidence of an incomplete run.
    """
    final = artifact_dir(root, kind, name)
    status = artifact_status(final)
    if status != "absent":
        raise ArtifactExists(
            f"{final} already exists ({status}); it is never replaced. Inspect it; use a new root to rerun"
        )
    staging = root / ".staging" / f"{kind}__{name}__{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True)
    extra = writer(staging) or {}
    files = {
        p.name: {"sha256": sha256_file(p), "size": p.stat().st_size}
        for p in sorted(staging.iterdir())
        if p.is_file() and p.name != "DONE.json"
    }
    if not files:
        raise ArtifactError(f"writer produced no files for {kind}/{name}")
    done = {
        "schema": 1,
        "complete": True,
        "kind": kind,
        "name": name,
        "files": files,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        **meta,
        **extra,
    }
    tmp = staging / "DONE.json.tmp"
    tmp.write_text(json.dumps(done, indent=2, default=str))
    os.replace(tmp, staging / "DONE.json")
    final.parent.mkdir(parents=True, exist_ok=True)
    os.rename(staging, final)
    return final


def incomplete_runs(root: Path) -> list[Path]:
    """Staging directories left by interrupted writes (never final artifacts)."""
    s = root / ".staging"
    return sorted(p for p in s.iterdir() if p.is_dir()) if s.exists() else []


def clean_staging(root: Path, kind: str, name: str) -> list[Path]:
    """Remove leftover staging directories of one artifact. This never touches a final artifact directory."""
    removed = []
    for p in incomplete_runs(root):
        if p.name.startswith(f"{kind}__{name}__"):
            shutil.rmtree(p)
            removed.append(p)
    return removed


# --------------------------------------------------------------------------------------------------- protocol checks
def verify_protocol(protocol: Protocol, target_customers: Path) -> dict[str, Any]:
    """The real w01 population must match the registered digests (the customer index has not changed)."""
    idx = pl.read_parquet(target_customers, columns=["customer_idx"])["customer_idx"].to_numpy()
    return protocol.check_expected(idx)


def assert_train_files_allowed(protocol: Protocol, train_files: list[Path]) -> None:
    if not train_files:
        raise ValueError("no training files")
    for p in train_files:
        protocol.assert_fold_allowed(p.parent.name)
        if "test" in p.parent.name or not p.parent.name.endswith("_train"):
            raise ProtocolViolation(f"{p.parent.name!r} is not a training fold")


# -------------------------------------------------------------------------------------------------------- training
def fit_variant(
    variant: str,
    seed: int,
    *,
    root: Path,
    train_files: list[Path],
    valid_path: Path,
    plan: dict[str, Any],
    registry: Registry | None = None,
    protocol: Protocol | None = None,
) -> Path:
    """Fit one (variant, seed) model and certify it. Sequential by construction: one fit per call."""
    registry = registry or load_registry()
    protocol = protocol or load_protocol()
    name = run_name(variant, seed)
    final = artifact_dir(root, "models", name)
    status = artifact_status(final)
    if status != "absent":
        raise ArtifactExists(f"{final} already exists ({status}); it is never replaced")
    features = registry.variant_features(variant)
    assert_train_files_allowed(protocol, train_files)
    removed = clean_staging(root, "models", name)  # leftovers of a crashed earlier attempt of THIS fit only
    params = replace(RankerParams(**plan["params"]), seed=seed)

    t0 = time.time()
    train = load_dataset(train_files, features, params.label)
    valid = load_dataset([valid_path], features, params.label, population="selection")
    protocol.assert_selection_only(valid.customer_idx, "P0-1 early stopping")
    t_load = time.time() - t0
    t1 = time.time()
    model = train_ranker(train, valid, features, params)
    fit_s = time.time() - t1
    peak = peak_rss_mb()

    meta = {
        "experiment": EXPERIMENT,
        "variant": variant,
        "seed": seed,
        "features": features,
        "feature_hash": feature_hash(features),
        "n_features": len(features),
        "snapshot_features": [f for f in features if f in set(registry.snapshot_features())],
        "registry_version": registry.registry_version,
        "params": params.to_dict(),
        "train_folds": [p.parent.name for p in train_files],
        "validation_fold": valid_path.parent.name,
        "early_stopping_population": "selection",
        "protocol_version": protocol.version,
        "sampling": plan["train"],
        "best_iteration": model.best_iteration,
        "train_rows": int(len(train.y)),
        "train_groups": len(train.groups),
        "valid_rows": int(len(valid.y)),
        "valid_customers": int(len(np.unique(valid.customer_idx))),
    }

    def writer(d: Path) -> dict[str, Any]:
        save_model(model, d, meta)
        (d / "importance.json").write_text(json.dumps(feature_importance(model), indent=2))
        return {}

    run = {
        "elapsed_seconds_load": round(t_load, 1),
        "elapsed_seconds_fit": round(fit_s, 1),
        "peak_rss_mb": peak,
        "removed_stale_staging": [str(p) for p in removed],
        "git": git_state(),
    }
    return write_artifact(root, "models", name, writer, {**meta, **run})


# ------------------------------------------------------------------------------------------------------- placebo
def build_placebo_table(
    snapshot: pl.DataFrame, segments: pl.DataFrame, seed: int
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Permute the six snapshot values among customers of the SAME history segment.

    ``snapshot``: one row per customer with ``customer_idx`` and ``STATIC_COLS``. ``segments``: ``customer_idx``,
    ``history_segment``. Each customer receives the whole six-column row of one other customer of its segment (a
    permutation per segment, RNG seeded by ``(seed, segment index)``), so the joint distribution of the columns within a
    segment is preserved and only their attachment to the customer is broken. Inputs are not modified.
    """
    if snapshot["customer_idx"].n_unique() != snapshot.height:
        raise ValueError("snapshot must have one row per customer")
    merged = snapshot.join(segments.select("customer_idx", "history_segment"), on="customer_idx", how="left")
    if merged["history_segment"].null_count() or segments.height != snapshot.height:
        raise ValueError("every scored customer needs a history segment, and no extra segment rows are allowed")
    parts, per_segment, fixed, donors_all = [], {}, 0, []
    for k, seg in enumerate(sorted(merged["history_segment"].unique().to_list())):
        part = merged.filter(pl.col("history_segment") == seg).sort("customer_idx")
        n = part.height
        perm = np.random.default_rng([seed, k]).permutation(n)
        donor_values = part.select(STATIC_COLS)[perm]
        cust = part["customer_idx"]
        parts.append(pl.concat([cust.to_frame(), donor_values], how="horizontal"))
        donors_all.append(np.stack([cust.to_numpy(), cust.to_numpy()[perm]], axis=1))
        per_segment[seg] = n
        fixed += int((perm == np.arange(n)).sum())
    table = pl.concat(parts).sort("customer_idx")
    mapping = np.concatenate(donors_all).astype("<i8")
    prov = {
        "kind": "within_segment_permutation_of_snapshot_rows",
        "seed": seed,
        "rng": "numpy.random.default_rng([seed, segment_index]), segments in sorted name order",
        "columns": list(STATIC_COLS),
        "customers_per_segment": per_segment,
        "customers_keeping_own_values": fixed,
        "mapping_sha256": hashlib.sha256(mapping.tobytes()).hexdigest(),
    }
    return table, prov


def apply_placebo(df: pl.DataFrame, table: pl.DataFrame) -> pl.DataFrame:
    """Replace the snapshot columns of ``df`` by the permuted values; every customer must be covered."""
    if not df["customer_idx"].is_in(table["customer_idx"].implode()).all():
        raise ValueError("placebo table does not cover every scored customer")
    return df.drop(STATIC_COLS).join(table, on="customer_idx", how="left")


# ------------------------------------------------------------------------------------------------------- scoring
def reporting_customers_digest(protocol: Protocol, customer_idx: np.ndarray) -> str:
    from commercerank.evaluation.protocol import population_digest

    return population_digest(customer_idx[protocol.mask(customer_idx, "reporting")])


def score_reporting(
    model_dir: Path,
    eval_path: Path,
    features: list[str],
    *,
    protocol: Protocol,
    transform: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
    chunk_customers: int = 10_000,
    n_jobs: int = 8,
) -> pl.DataFrame:
    """Score only reporting-population customers of the w01 evaluation file, in chunks of whole customers."""
    model, _ = load_model(model_dir)
    ids = pl.read_parquet(eval_path, columns=["customer_idx"])["customer_idx"].unique(maintain_order=True).to_numpy()
    ids = ids[protocol.mask(ids, "reporting")]
    best = model.best_iteration if model.best_iteration > 0 else None
    out = []
    for s in range(0, len(ids), chunk_customers):
        lo, hi = ids[s], ids[min(s + chunk_customers, len(ids)) - 1]
        df = (
            pl.scan_parquet(eval_path)
            .filter(
                pl.col("customer_idx").is_between(lo, hi) & ((pl.col("customer_idx") % 2) == protocol.reporting_parity)
            )
            .select(["customer_idx", "article_idx", *features])
            .collect()
        )
        if transform is not None:
            df = transform(df)
        X = df.select([pl.col(f).cast(pl.Float32) for f in features]).to_numpy()
        out.append(
            df.select("customer_idx", "article_idx").with_columns(
                pl.Series("score", model.predict(X, num_iteration=best, num_threads=n_jobs), dtype=pl.Float32)
            )
        )
    return pl.concat(out)


def load_placebo_inputs(eval_path: Path, targets_path: Path, protocol: Protocol) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per-customer snapshot rows (reporting only; checked constant within a customer) and history segments."""
    lf = (
        pl.scan_parquet(eval_path)
        .select("customer_idx", *STATIC_COLS)
        .filter((pl.col("customer_idx") % 2) == protocol.reporting_parity)
    )
    varying = (
        lf.group_by("customer_idx")
        .agg([pl.col(c).n_unique().alias(c) for c in STATIC_COLS])
        .filter(pl.any_horizontal([pl.col(c) > 1 for c in STATIC_COLS]))
    ).collect()
    if varying.height:
        raise ValueError(f"{varying.height} customers have snapshot values that vary across rows")
    snap = lf.unique(subset="customer_idx", keep="first").sort("customer_idx").collect()
    seg = (
        pl.read_parquet(targets_path, columns=["customer_idx", "history_segment"])
        .filter(pl.col("customer_idx") % 2 == protocol.reporting_parity)
        .sort("customer_idx")
    )
    return snap, seg


def customer_metrics(con: duckdb.DuckDBPyConnection, scores: pl.DataFrame) -> pl.DataFrame:
    """Per-customer AP/recall/precision/NDCG@12 via the project's metric code (needs ``fold_targets``/``fold_labels``).

    The scored customers must equal the registered evaluation population exactly.
    """
    targets = con.sql("SELECT customer_idx FROM fold_targets ORDER BY 1").pl()["customer_idx"].to_numpy()
    scored = np.sort(scores["customer_idx"].unique().to_numpy())
    if not np.array_equal(targets, scored):
        raise ValueError("scored customers differ from the evaluation population (fold_targets)")
    register_ranked(con, "p01_ranked", ranks_from_scores(scores, 12))
    return per_customer(con, "p01_ranked", 12)


def score_and_measure(
    name: str,
    *,
    root: Path,
    model_name: str,
    variant: str,
    eval_path: Path,
    con: duckdb.DuckDBPyConnection,
    registry: Registry | None = None,
    protocol: Protocol | None = None,
    placebo_seed: int | None = None,
    targets_path: Path | None = None,
    kind: str = "scores",
) -> dict[str, str]:
    """Score (or reuse a verified complete scoring of) one model and write its per-customer metrics artifact.

    ``placebo_seed`` set => the model's snapshot columns are permuted within segments at scoring time (variant must be
    v1-full). Completed artifacts are verified and reused; nothing complete is ever replaced.
    """
    registry = registry or load_registry()
    protocol = protocol or load_protocol()
    model_dir = artifact_dir(root, "models", model_name)
    done_model = read_done(model_dir)  # raises unless complete and hash-verified
    features = registry.variant_features(variant)
    if done_model["features"] != features or done_model["variant"] != variant:
        raise ArtifactError(f"{model_name}: saved features differ from the registry variant {variant!r}")
    if placebo_seed is not None and variant != REFERENCE:
        raise ValueError("the placebo applies to the v1-full models only")
    status: dict[str, str] = {}
    sdir = artifact_dir(root, kind, name)
    if artifact_status(sdir) == "complete":
        status["scores"] = "reused (verified)"
        scores = pl.read_parquet(sdir / "scores.parquet")
    else:
        clean_staging(root, kind, name)
        transform = None
        prov: dict[str, Any] = {}
        if placebo_seed is not None:
            if targets_path is None:
                raise ValueError("targets_path is required for the placebo")
            snap, seg = load_placebo_inputs(eval_path, targets_path, protocol)
            table, prov = build_placebo_table(snap, seg, placebo_seed)

            def transform(df: pl.DataFrame) -> pl.DataFrame:
                return apply_placebo(df, table)

        t0 = time.time()
        scores = score_reporting(model_dir, eval_path, features, protocol=protocol, transform=transform)
        elapsed = time.time() - t0
        digest = row_key_digest(scores["customer_idx"].to_numpy(), scores["article_idx"].to_numpy())
        cust = scores["customer_idx"].unique().to_numpy()

        def write_scores(d: Path) -> None:
            scores.write_parquet(d / "scores.parquet", compression="zstd")

        write_artifact(
            root, kind, name, write_scores,
            {
                "experiment": EXPERIMENT, "model": model_name, "variant": variant, "seed": done_model["seed"],
                "population": "reporting", "protocol_version": protocol.version,
                "rows": scores.height, "customers": int(cust.size),
                "population_digest": reporting_customers_digest(protocol, cust),
                "row_key_digest": digest, "model_sha256": done_model["files"]["model.txt"]["sha256"],
                "placebo": prov or None, "elapsed_seconds": round(elapsed, 1), "peak_rss_mb": peak_rss_mb(),
                "git": git_state(),
            },
        )  # fmt: skip
        status["scores"] = "written"
    mdir = artifact_dir(root, "metrics", name)
    if artifact_status(mdir) == "complete":
        status["metrics"] = "reused (verified)"
    else:
        clean_staging(root, "metrics", name)
        metrics = customer_metrics(con, scores)

        def write_metrics(d: Path) -> None:
            metrics.write_parquet(d / "metrics.parquet", compression="zstd")

        write_artifact(
            root, "metrics", name, write_metrics,
            {"experiment": EXPERIMENT, "model": model_name, "population": "reporting", "customers": metrics.height,
             "map_12": float(metrics["ap"].to_numpy().mean())},
        )  # fmt: skip
        status["metrics"] = "written"
    return status


# ----------------------------------------------------------------------------------------------------- statistics
def bootstrap_means(
    arrays: dict[str, np.ndarray], n_boot: int, seed: int = 0, chunk: int = 250
) -> dict[str, np.ndarray]:
    """Resampled means of several aligned per-customer arrays using the SAME resample indices (paired and shared).

    The index stream equals ``evaluation.stats.paired_bootstrap`` (one ``rng.integers(0, n, n)`` per resample), so a
    1,000-resample result agrees with the existing implementation; chunking does not change the stream.
    """
    if not arrays:
        return {}
    n = len(next(iter(arrays.values())))
    if any(len(a) != n for a in arrays.values()):
        raise ValueError("arrays must be aligned")
    rng = np.random.default_rng(seed)
    out = {k: np.empty(n_boot) for k in arrays}
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(b, n))
        for k, a in arrays.items():
            out[k][done : done + b] = a[idx].mean(axis=1)
        done += b
    return out


def interval(means: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    a = (1 - level) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    return float(lo), float(hi), float(means.std(ddof=1))


def _phi(z: float) -> float:
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def mc_error_of_bound(sd: float, n_boot: int, level: float = 0.95) -> float:
    """Approximate Monte-Carlo standard error of a percentile bound of a roughly normal bootstrap distribution."""
    p = (1 - level) / 2
    z = 1.959963984540054 if abs(level - 0.95) < 1e-12 else abs(_norm_ppf(p))
    return math.sqrt(p * (1 - p) / n_boot) * sd / _phi(z)


def _norm_ppf(p: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(p)


def classify_equivalence(lo: float, hi: float, margin: float = MARGIN) -> str:
    """Overall practical interpretation of a 95% CI against the equivalence interval [-margin, +margin]."""
    if lo >= -margin and hi <= margin:
        return "practically_negligible"
    if hi < -margin or lo > margin:
        return "potentially_practically_meaningful"
    return "inconclusive"


def near_threshold(lo: float, hi: float, sd: float, n_boot: int, margin: float = MARGIN, mult: float = 3.0) -> bool:
    """True if a CI bound lies within ``mult`` x Monte-Carlo error of a practical-equivalence boundary."""
    tol = mult * mc_error_of_bound(sd, n_boot)
    return any(abs(b - t) <= tol for b in (lo, hi) for t in (-margin, margin))


def decide(delta: np.ndarray, n_boot: int, rerun: int, seed: int = 0, margin: float = MARGIN) -> dict[str, Any]:
    """Primary overall verdict for one paired delta array, with the pre-registered BORDERLINE procedure.

    10,000 resamples decide; a result near a boundary is rerun ONCE at ``rerun`` resamples; if it is still near the
    boundary it stays BORDERLINE, which is never reported as negligible or meaningful.
    """
    means = bootstrap_means({"d": delta}, n_boot, seed)["d"]
    lo, hi, sd = interval(means)
    used, rerun_done = n_boot, False
    if near_threshold(lo, hi, sd, n_boot, margin):
        means = bootstrap_means({"d": delta}, rerun, seed)["d"]
        lo, hi, sd = interval(means)
        used, rerun_done = rerun, True
    borderline = near_threshold(lo, hi, sd, used, margin)
    return {
        "mean_diff": float(delta.mean()), "ci_low": lo, "ci_high": hi, "resamples": used, "rerun_performed": rerun_done,
        "excludes_zero": bool(lo > 0 or hi < 0),
        "practical": "BORDERLINE" if borderline else classify_equivalence(lo, hi, margin),
    }  # fmt: skip


# ------------------------------------------------------------------------------------------------------- analysis
VARIANT_ORDER = (REFERENCE, "age-only", "no-age", "none", PLACEBO)


def _names(variant: str) -> list[str]:
    return [placebo_name(s) if variant == PLACEBO else run_name(variant, s) for s in SEEDS]


def load_metric_frames(root: Path) -> dict[str, pl.DataFrame]:
    """All 15 per-customer metric frames, after verifying every artifact and that the scored rows are identical."""
    frames: dict[str, pl.DataFrame] = {}
    digests, pops = set(), set()
    for v in VARIANT_ORDER:
        for n in _names(v):
            read_done(artifact_dir(root, "metrics", n))
            sd = read_done(artifact_dir(root, "scores", n))
            digests.add(sd["row_key_digest"])
            pops.add(sd["population_digest"])
            frames[n] = pl.read_parquet(artifact_dir(root, "metrics", n) / "metrics.parquet")
    if len(digests) != 1 or len(pops) != 1:
        raise ArtifactError("scored rows or populations differ across variants and seeds; the comparison is invalid")
    first = next(iter(frames.values()))
    for n, f in frames.items():
        if not (np.array_equal(f["customer_idx"].to_numpy(), first["customer_idx"].to_numpy())
                and f["history_segment"].to_list() == first["history_segment"].to_list()):  # fmt: skip
            raise ArtifactError(f"{n}: customers or segments differ from the others")
    return frames


def _spread(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {"min": float(a.min()), "max": float(a.max()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0}


def compute_analysis(
    frames: dict[str, pl.DataFrame], registry: Registry, protocol: Protocol, n_boot: int, rerun: int, seed: int = 0
) -> dict[str, Any]:
    first = next(iter(frames.values()))
    seg = np.asarray(first["history_segment"].to_list())
    segments = sorted(set(seg.tolist()))
    ap = {n: f["ap"].to_numpy() for n, f in frames.items()}
    avg = {v: np.mean([ap[n] for n in _names(v)], axis=0) for v in VARIANT_ORDER}
    ref_names = _names(REFERENCE)
    out: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "protocol_version": protocol.version,
        "population": "reporting (odd customer_idx) of the w01 validation week",
        "customers": int(first.height),
        "customers_per_segment": {s: int((seg == s).sum()) for s in segments},
        "seeds": list(SEEDS),
        "bootstrap": {"resamples": n_boot, "rerun_resamples": rerun, "seed": seed, "level": 0.95},
        "practical_margin": MARGIN,
        "variants": {},
        "comparisons": {},
        "segments": {},
    }
    for v in VARIANT_ORDER:
        per_seed = [float(ap[n].mean()) for n in _names(v)]
        out["variants"][v] = {
            "features": None if v == PLACEBO else len(registry.variant_features(v)),
            "map_12_mean": float(avg[v].mean()), "map_12_per_seed": per_seed, "map_12_spread": _spread(per_seed),
        }  # fmt: skip
    # ---- overall paired comparisons against v1-full (same customers, same seeds, shared resample indices)
    deltas: dict[str, np.ndarray] = {}
    for v in VARIANT_ORDER[1:]:
        for s, n, r in zip(SEEDS, _names(v), ref_names, strict=True):
            deltas[f"{v}|s{s}"] = ap[n] - ap[r]
        deltas[f"{v}|mean"] = avg[v] - avg[REFERENCE]
    boots = bootstrap_means(deltas, n_boot, seed)
    for key, d in deltas.items():
        lo, hi, _ = interval(boots[key])
        out["comparisons"][key] = {
            "mean_diff": float(d.mean()), "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0),
        }  # fmt: skip
    for v in VARIANT_ORDER[1:]:  # primary verdict (seed-averaged): the only place the equivalence interval is applied
        out["comparisons"][f"{v}|mean"]["primary"] = decide(deltas[f"{v}|mean"], n_boot, rerun, seed)
        sd = _spread([out["comparisons"][f"{v}|s{s}"]["mean_diff"] for s in SEEDS])
        out["comparisons"][f"{v}|mean"]["seed_spread_of_delta"] = sd
    # ---- segments: customer counts, MAP, paired difference with CI, seed spread. No pass/fail rule is applied here.
    for g in segments:
        m = seg == g
        sub = {f"{v}": avg[v][m] - avg[REFERENCE][m] for v in VARIANT_ORDER[1:]}
        sb = bootstrap_means(sub, n_boot, seed)
        rows: dict[str, Any] = {"customers": int(m.sum()), "variants": {}}
        for v in VARIANT_ORDER:
            per_seed = [float(ap[n][m].mean()) for n in _names(v)]
            row: dict[str, Any] = {"map_12_mean": float(avg[v][m].mean()), "map_12_spread": _spread(per_seed)}
            if v != REFERENCE:
                lo, hi, _ = interval(sb[v])
                per_seed_d = [float((ap[n][m] - ap[r][m]).mean()) for n, r in zip(_names(v), ref_names, strict=True)]
                row |= {
                    "delta_mean": float(sub[v].mean()), "ci_low": lo, "ci_high": hi,
                    "delta_seed_spread": _spread(per_seed_d), "excludes_zero": bool(lo > 0 or hi < 0),
                }  # fmt: skip
            rows["variants"][v] = row
        out["segments"][g] = rows
    return out


LIMITATIONS = [
    "The reporting population (odd customer_idx) is NOT an untouched holdout: business analysis, the margin weight and "
    "the v1/v2 decision used it earlier, and the legacy models were early-stopped on both halves.",
    "The customer snapshot has no timestamps. Dependence of the model on a snapshot attribute is measured here; "
    "temporal leakage can be neither proved nor excluded from this data. A drop when an attribute is removed "
    "or permuted is evidence of dependence, not of leakage, and not of a causal effect of that attribute on purchases.",
    "Seed spread covers LightGBM randomness only: the training and early-stopping samples use fixed hash seeds.",
    "Bootstrap intervals capture customer sampling only, not week-to-week variation (one validation week).",
    "The practical-equivalence interval applies to the overall seed-averaged MAP@12 comparison only; segment rows are "
    "descriptive and are not a pass/fail rule. Cold start is a small segment (about 2,700 reporting customers).",
    "A BORDERLINE verdict (still within 3x Monte-Carlo error of a boundary after one 100,000-resample rerun) is never "
    "counted as negligible or as meaningful.",
]


def render_markdown(res: dict[str, Any]) -> str:
    v = res["variants"]
    L = [
        "# P0-1 snapshot attribution (reporting population)",
        "",
        f"Protocol {res['protocol_version']} · {res['customers']:,} reporting customers · seeds {res['seeds']} · "
        f"{res['bootstrap']['resamples']:,} bootstrap resamples (95% CI), paired by customer, shared resample indices.",
        "Δ = MAP@12(variant) − MAP@12(v1-full), seed-averaged per customer. Practical interval "
        f"[−{res['practical_margin']}, +{res['practical_margin']}].",
        "",
        "## Overall",
        "",
        "| Variant | Features | MAP@12 (mean of seeds) | seed min–max | Δ vs v1-full | 95% CI | per-seed Δ "
        "| CI excludes 0 | Practical verdict |",
        "|---|--:|--:|--:|--:|--|--|---|---|",
    ]
    for name in VARIANT_ORDER:
        s = v[name]
        sp = s["map_12_spread"]
        feats = s["features"] or "128 (permuted)"
        base = f"| {name} | {feats} | {s['map_12_mean']:.5f} | {sp['min']:.5f}–{sp['max']:.5f} |"
        if name == REFERENCE:
            L.append(base + " reference | | | | |")
            continue
        c = res["comparisons"][f"{name}|mean"]
        p = c["primary"]
        per = ", ".join(f"{res['comparisons'][f'{name}|s{x}']['mean_diff']:+.5f}" for x in res["seeds"])
        rr = " (rerun 100k)" if p["rerun_performed"] else ""
        L.append(
            base + f" {c['mean_diff']:+.5f} | [{p['ci_low']:+.5f}, {p['ci_high']:+.5f}] | {per} | "
            f"{'yes' if p['excludes_zero'] else 'no'} | {p['practical']}{rr} |"
        )
    L += ["", "## By history segment (descriptive; no pass/fail rule)", ""]
    L += [
        "| Segment | Customers | Variant | MAP@12 | Δ vs v1-full | 95% CI | Δ seed min–max |",
        "|---|--:|---|--:|--:|--|--|",
    ]
    for g, sd in res["segments"].items():
        for name in VARIANT_ORDER:
            r = sd["variants"][name]
            if name == REFERENCE:
                L.append(f"| {g} | {sd['customers']:,} | {name} | {r['map_12_mean']:.5f} | reference | | |")
            else:
                sp = r["delta_seed_spread"]
                L.append(
                    f"| {g} | {sd['customers']:,} | {name} | {r['map_12_mean']:.5f} | {r['delta_mean']:+.5f} | "
                    f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] | {sp['min']:+.5f} to {sp['max']:+.5f} |"
                )
    L += ["", "## Interpretation rules", ""]
    L += [
        "- Entire 95% CI inside the interval: practically negligible. CI entirely outside it: potentially practically "
        "meaningful. Otherwise inconclusive. Statistical significance (CI excludes 0) is reported separately.",
        "- The placebo keeps the v1-full models and permutes the six snapshot values within history segments at "
        "scoring time; a loss similar to `no-age` or `none` shows the model relies on the values being attached to "
        "the right customer.",
        "",
        "## Limitations",
        "",
    ]
    L += [f"- {x}" for x in LIMITATIONS]
    return "\n".join(L) + "\n"


def run_analysis(
    root: Path,
    *,
    name: str = "attribution",
    n_boot: int = 10_000,
    rerun: int = 100_000,
    seed: int = 0,
    registry: Registry | None = None,
    protocol: Protocol | None = None,
) -> Path:
    """Write the final attribution table as a certified artifact ``analysis/<name>`` (never replaces one)."""
    registry = registry or load_registry()
    protocol = protocol or load_protocol()
    if artifact_status(artifact_dir(root, "analysis", name)) != "absent":
        raise ArtifactExists(f"analysis/{name} already exists; choose another --name")
    frames = load_metric_frames(root)
    t0 = time.time()
    res = compute_analysis(frames, registry, protocol, n_boot, rerun, seed)

    def writer(d: Path) -> None:
        (d / "attribution.json").write_text(json.dumps(res, indent=2))
        (d / "attribution.md").write_text(render_markdown(res))

    clean_staging(root, "analysis", name)
    return write_artifact(
        root, "analysis", name, writer,
        {
            "experiment": EXPERIMENT, "elapsed_seconds": round(time.time() - t0, 1),
            "peak_rss_mb": peak_rss_mb(), "git": git_state(),
        },
    )  # fmt: skip
