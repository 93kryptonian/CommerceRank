"""P0-2: business evaluation of the approved `none` candidate against the FAIR baseline (relevance + availability).

EVERYTHING COMMERCIAL HERE IS SYNTHETIC (margins, stock, promotions: configs/business.yaml; H&M data has none).
Measured: the ranking itself (MAP@12) and which articles customers really bought in the target week (labels).
Simulated: the unit margin, stock status and promotion flags the purchases are valued with. Outcomes are *realizable*
hits and margin: real purchases of articles the simulation marks out of stock are discarded.

Read-only replay. No training, fitting or scoring: it reads
    ranker scores    P0-1 `none_s42` (stored, reporting customers only; the 122 point-in-time features)
    propensity       stored `propensity_v2` calibrated column (same 122 features, calibrated on even customers)
    labels, business tables, article attributes (existing files)
and reuses the existing re-ranking and evaluation code (scripts/rerank_strategies.py, compare_strategies.py).
Reporting population only (protocol 1.0, odd customer_idx, w01_validation). w00_test is never read.

    uv run python scripts/run_p0_2_business_evaluation.py

Output (new, never replaced): artifacts/experiments/p0_2_business_evaluation/results/business_evaluation/
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from compare_strategies import configurations  # noqa: E402
from rerank_strategies import evaluate  # noqa: E402

from commercerank.analysis.plotting import NEUTRAL, SERIES, TEXT_2, apply_style, plt, save  # noqa: E402
from commercerank.business.simulate import load_business_config  # noqa: E402
from commercerank.config import CONFIG_DIR, PROJECT_ROOT, get_settings  # noqa: E402
from commercerank.data.db import connect  # noqa: E402
from commercerank.data.ingest import register_processed_views  # noqa: E402
from commercerank.evaluation.protocol import load_protocol  # noqa: E402
from commercerank.evaluation.split import load_fold, register_fold_eval_views  # noqa: E402
from commercerank.evaluation.stats import N_BOOT, paired_bootstrap  # noqa: E402
from commercerank.ranking import attribution as at  # noqa: E402
from commercerank.reranking.strategies import RerankConfig, rerank  # noqa: E402
from commercerank.utils.serialize import round_floats  # noqa: E402

EXPERIMENT = "p0_2_business_evaluation"
CANDIDATE = "none"
PRIMARY_SEED = 42  # declared before the run; seeds 43 and 44 are a robustness check on the base scenario
FAIR = "relevance + availability"
RAW = "relevance only"
SWEEP = [round(float(w), 2) for w in np.arange(0.0, 1.0001, 0.05)]
NAMED = {0.25, 0.5, 0.75, 1.0}  # weights already in the existing configuration set (same computation, not repeated)
KEY = ("relevance + availability", "margin weight 0.5 + availability", "balanced (default constraints, w=0.5)",
       "commercial value (no constraints)")  # fmt: skip
ROBUST = (RAW, FAIR, "margin weight 0.25 + availability", "margin weight 0.5 + availability",
          "margin weight 0.75 + availability", "margin weight 1.0 + availability")  # fmt: skip
PAIRED = (("map", "ap"), ("hits", "hits_av"), ("margin", "margin_av"))


def sweep_name(w: float) -> str:
    return f"margin weight {w} + availability" if w in NAMED else f"sweep w={w:.2f} + availability"


def power_state() -> str:
    try:
        return subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]
    except Exception:  # pragma: no cover
        return "unknown"


# --------------------------------------------------------------------------------------------------------- inputs
class Inputs:
    """Stored candidate rows of the reporting customers: keys, labels, calibrated propensity, ranker scores."""

    def __init__(self) -> None:
        self.s = get_settings()
        self.plan = yaml.safe_load((CONFIG_DIR / "ranking.yaml").read_text())
        self.protocol = load_protocol()
        self.splits = self.s.paths.features_dir / "splits"
        self.fold = load_fold(self.splits, self.plan["validation_fold"])
        assert self.fold.role == "validation" and self.fold.name == "w01_validation", self.fold
        self.protocol.assert_fold_allowed(self.fold.name, self.fold.role)  # refuses the spent test week
        self.root = at.experiment_root(self.s.paths.artifacts_dir)
        self.rank_dir = self.s.paths.features_dir / "ranking" / self.fold.name
        self.prop_path = self.rank_dir / "scores_propensity_v2.parquet"
        self.eval_path = self.rank_dir / "eval_full.parquet"
        self.arts = pl.read_parquet(
            self.s.processed_articles, columns=["article_idx", "product_code", "product_type_no"]
        )
        self.prop = (
            pl.scan_parquet(self.prop_path)
            .filter(pl.col("calib_split") == "eval")
            .select(
                "customer_idx", "article_idx", "propensity", "label", pl.col("relevance_score").alias("v2_relevance")
            )
            .sort("customer_idx", "article_idx")
            .collect()
        )

    def none_scores(self, seed: int) -> pl.DataFrame:
        name = at.run_name(CANDIDATE, seed)
        d = at.artifact_dir(self.root, "scores", name)
        at.read_done(d)  # complete and hash-verified
        return (
            pl.read_parquet(d / "scores.parquet")
            .rename({"score": "relevance_score"})
            .sort("customer_idx", "article_idx")
        )

    def frame(self, relevance: pl.DataFrame, scenario: str) -> pl.DataFrame:
        """One row per candidate: ranker score, propensity, label, business fields and article attributes."""
        path = self.s.paths.features_dir / "business" / self.fold.name / f"{scenario}.parquet"
        business = pl.read_parquet(path).select(
            "article_idx", "unit_margin", "estimated_margin_rate", "selling_price", "promotion_flag",
            "inventory_status", "business_priority",
        )  # fmt: skip
        base = self.prop.select("customer_idx", "article_idx", "propensity", "label").join(
            relevance.select("customer_idx", "article_idx", "relevance_score"), on=["customer_idx", "article_idx"]
        )
        df = base.join(business, on="article_idx", how="left").join(self.arts, on="article_idx", how="left")
        assert df.height == self.prop.height, "a join changed the number of candidate rows"
        assert df["unit_margin"].null_count() == 0 and df["product_code"].null_count() == 0
        return df


def reference_margin(df: pl.DataFrame) -> float:
    """As compare_strategies.py: mean unit margin of the top-60 candidates by relevance (scales the margin blend)."""
    return round(
        float(
            df.sort(["customer_idx", "relevance_score"], descending=[False, True])
            .group_by("customer_idx", maintain_order=True)
            .head(60)["unit_margin"]
            .mean()
        ),
        5,
    )


def run_configs(con: Any, fold: Any, df: pl.DataFrame, cfgs: dict[str, tuple[str, RerankConfig]]) -> tuple[dict, dict]:
    """Rerank and evaluate every configuration; deltas (paired bootstrap, N_BOOT resamples) vs both references."""
    ref_top, _ = rerank(df, "relevance", cfgs[RAW][1])
    res: dict[str, dict] = {}
    frames: dict[str, pl.DataFrame] = {}
    for name, (strategy, cfg) in cfgs.items():
        top, diag = rerank(df, strategy, cfg)
        r, frame = evaluate(con, fold, top, ref_top)
        r["relaxed_share"] = diag["relaxed_customers"] / max(diag["customers"], 1)
        res[name], frames[name] = r, frame
    for refname in (RAW, FAIR):
        if refname not in frames:
            continue
        ref = frames[refname]
        for name, frame in frames.items():
            if name == refname:
                continue
            assert np.array_equal(frame["customer_idx"].to_numpy(), ref["customer_idx"].to_numpy())
            d = {}
            for key, col in PAIRED:
                pb = paired_bootstrap(
                    frame[col].to_numpy().astype(float), ref[col].to_numpy().astype(float), n_boot=N_BOOT
                )
                d[key] = {
                    "relative": pb["relative_lift"], "ci_low": pb["ci_low"] / pb["mean_b"],
                    "ci_high": pb["ci_high"] / pb["mean_b"], "significant": pb["significant"],
                    "mean_diff": pb["mean_diff"], "mean_reference": pb["mean_b"],
                }  # fmt: skip
            res[name][f"delta_vs_{'relevance_only' if refname == RAW else 'fair_baseline'}"] = d
    return res, frames


def segments_of(frames: dict[str, pl.DataFrame], names: list[str]) -> dict[str, dict]:
    out = {}
    for n in names:
        g = frames[n].group_by("history_segment").agg(
            pl.len().alias("n"), pl.col("hits_av").mean().alias("hits"), pl.col("margin_av").mean().alias("margin"),
            pl.col("ap").mean().alias("ap"),
        )  # fmt: skip
        out[n] = {r["history_segment"]: r for r in g.to_dicts()}
    return out


# ---------------------------------------------------------------------------------------------------------- figure
def figure(res_base: dict, out_dir: Path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.axhline(0, color=NEUTRAL, lw=0.8)
    ax.axvline(0, color=NEUTRAL, lw=0.8)
    xs, ys = [], []
    for w in SWEEP:
        d = res_base[sweep_name(w)]["delta_vs_fair_baseline"]
        x, y = d["hits"]["relative"] * 100, d["margin"]["relative"] * 100
        xs.append(x)
        ys.append(y)
        ax.errorbar(x, y, xerr=[[x - d["hits"]["ci_low"] * 100], [d["hits"]["ci_high"] * 100 - x]],
                    yerr=[[y - d["margin"]["ci_low"] * 100], [d["margin"]["ci_high"] * 100 - y]],
                    fmt="none", ecolor=NEUTRAL, elinewidth=0.6, alpha=0.7, zorder=2)  # fmt: skip
        if abs(w * 100 % 25) < 1e-9 or w in (0.05, 0.1):
            ax.annotate(f"w={w:g}", (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7, color=TEXT_2)
    ax.plot(xs, ys, color=SERIES[0], lw=1.2, zorder=3)
    ax.scatter(xs, ys, s=22, color=SERIES[0], zorder=4)
    d = res_base[RAW]["delta_vs_fair_baseline"]
    ax.scatter([d["hits"]["relative"] * 100], [d["margin"]["relative"] * 100], s=40, color=SERIES[1], zorder=4)
    ax.annotate("relevance only (no availability filter)", (d["hits"]["relative"] * 100, d["margin"]["relative"] * 100),
                xytext=(6, -10), textcoords="offset points", fontsize=7, color=TEXT_2)  # fmt: skip
    ax.set_xlabel("Change in realizable purchases per list vs relevance + availability (%)")
    ax.set_ylabel("Change in realizable margin (%, synthetic)")
    ax.set_title("Margin weight sweep, base scenario, `none` ranker (95% paired CIs)")
    save(fig, "margin_weight_frontier", out_dir)
    plt.close(fig)


# -------------------------------------------------------------------------------------------------------------- main
def main() -> int:
    t0 = time.time()
    inp = Inputs()
    out_root = inp.s.paths.artifacts_dir / "experiments" / EXPERIMENT
    final = at.artifact_dir(out_root, "results", "business_evaluation")
    if at.artifact_status(final) != "absent":
        raise SystemExit(f"{final} already exists; it is never replaced")
    expected = np.sort(
        pl.read_parquet(inp.splits / inp.fold.name / "target_customers.parquet", columns=["customer_idx"])[
            "customer_idx"
        ].to_numpy()
    )
    expected = expected[inp.protocol.mask(expected, "reporting")]
    digest = at.reporting_customers_digest(inp.protocol, expected)
    assert expected.size == 36065 and (inp.prop["customer_idx"].to_numpy() % 2 == 1).all()

    # ---- input verification -------------------------------------------------------------------------------------
    checks: dict[str, Any] = {
        "protocol": inp.protocol.version,
        "population_digest": digest,
        "customers": int(expected.size),
    }
    inputs: dict[str, Any] = {}
    for sd in at.SEEDS:
        d = at.artifact_dir(inp.root, "scores", at.run_name(CANDIDATE, sd))
        done = at.read_done(d)
        assert done["variant"] == CANDIDATE and done["seed"] == sd and done["population_digest"] == digest
        inputs[f"scores/{at.run_name(CANDIDATE, sd)}"] = {
            "done_sha256": at.sha256_file(d / "DONE.json"), "file_sha256": done["files"]["scores.parquet"]["sha256"],
            "model_sha256": done["model_sha256"], "row_key_digest": done["row_key_digest"],
        }  # fmt: skip
    # candidate identity: the registry's `none` variant is the same 122 point-in-time columns as the v2 models
    from commercerank.ranking.registry import load_registry

    feats = load_registry().variant_features(CANDIDATE)
    for m in ("lgbm_v2", "propensity_v2"):
        meta = json.loads((inp.s.paths.artifacts_dir / "ranker" / m / "meta.json").read_text())
        assert meta["features"] == feats, f"{m} features differ from the `none` variant"
    mod = json.loads(
        (at.artifact_dir(inp.root, "models", at.run_name(CANDIDATE, PRIMARY_SEED)) / "DONE.json").read_text()
    )
    assert mod["features"] == feats and mod["variant"] == CANDIDATE
    checks["candidate_features"] = len(feats)
    checks["none_features_equal_v2_and_propensity_v2"] = True
    s42 = inp.none_scores(PRIMARY_SEED)
    assert s42.height == inp.prop.height == 7_213_000
    keys_equal = np.array_equal(s42["customer_idx"].to_numpy(), inp.prop["customer_idx"].to_numpy()) and np.array_equal(
        s42["article_idx"].to_numpy(), inp.prop["article_idx"].to_numpy()
    )
    assert keys_equal, "row keys of the `none` scores differ from the stored propensity/label file"
    lab = (
        pl.scan_parquet(inp.eval_path)
        .select("customer_idx", "article_idx", "label")
        .filter(pl.col("customer_idx") % 2 == inp.protocol.reporting_parity)
        .sort("customer_idx", "article_idx")
        .collect()
    )
    assert np.array_equal(lab["label"].to_numpy(), inp.prop["label"].to_numpy()), "labels differ from eval_full"
    checks |= {"row_keys_equal_across_inputs": True, "labels_equal_eval_full": True, "candidate_rows": int(s42.height),
               "candidates_per_customer": 200}  # fmt: skip
    inputs["propensity_and_labels"] = {
        "path": str(inp.prop_path.relative_to(PROJECT_ROOT)),
        "sha256": at.sha256_file(inp.prop_path),
    }
    inputs["eval_full_labels"] = {
        "path": str(inp.eval_path.relative_to(PROJECT_ROOT)),
        "sha256": at.sha256_file(inp.eval_path),
    }
    scenarios = list(load_business_config()["scenarios"])
    for sc in scenarios:
        p = inp.s.paths.features_dir / "business" / inp.fold.name / f"{sc}.parquet"
        inputs[f"business/{sc}"] = {"path": str(p.relative_to(PROJECT_ROOT)), "sha256": at.sha256_file(p)}
    inputs["business_config"] = {
        "path": "configs/business.yaml",
        "sha256": at.sha256_file(CONFIG_DIR / "business.yaml"),
    }
    print("inputs verified:", checks, flush=True)

    con = connect()
    register_processed_views(con, inp.s)
    register_fold_eval_views(con, inp.splits, inp.fold, population="reporting")
    assert con.execute("SELECT count(*) FROM fold_targets").fetchall()[0][0] == 36065

    # ---- harness check 1: the existing pipeline on the STORED v2 scores reproduces the stored v2 report --------
    stored = json.loads((PROJECT_ROOT / "reports" / "v2" / "strategy_comparison.json").read_text())["scenarios"]["base"]
    v2rel = inp.prop.select("customer_idx", "article_idx", pl.col("v2_relevance").alias("relevance_score"))
    dfv2 = inp.frame(v2rel, "base")
    cfgs_v2 = configurations(reference_margin(dfv2))
    pick = {n: cfgs_v2[n] for n in (RAW, FAIR, "margin weight 0.5 + availability")}
    got, _ = run_configs(con, inp.fold, dfv2, pick)
    repro: dict[str, Any] = {}
    for n, r in got.items():
        s = stored[n]
        diffs = {k: abs(r[k] - s[k]) for k in ("realizable_hits_per_list", "realizable_margin_per_list", "map_12",
                                                "promotion_share", "mean_distinct_product_types")}  # fmt: skip
        if n != RAW:
            diffs["hits_relative_vs_relevance_only"] = abs(
                r["delta_vs_relevance_only"]["hits"]["relative"] - s["delta"]["hits"]["relative"]
            )
            diffs["margin_relative_vs_relevance_only"] = abs(
                r["delta_vs_relevance_only"]["margin"]["relative"] - s["delta"]["margin"]["relative"]
            )
        repro[n] = {"max_abs_difference": max(diffs.values()), **diffs}
        print(f"reproduction of stored v2 report [{n}]: max |diff| {max(diffs.values()):.2e}", flush=True)
    assert all(v["max_abs_difference"] < 5e-8 for v in repro.values()), (
        "the harness does not reproduce the stored v2 report"
    )
    checks["reproduces_stored_v2_report"] = repro

    # ---- main: `none` seed 42, six scenarios, existing configuration set (+ the weight sweep in `base`) ----------
    results: dict[str, dict] = {}
    base_frames: dict[str, pl.DataFrame] = {}
    segments: dict[str, dict] = {}
    for sc in scenarios:
        df = inp.frame(s42, sc)
        cfgs = configurations(reference_margin(df))
        if sc == "base":
            avail = cfgs[FAIR][1]
            for w in SWEEP:
                if w not in NAMED:
                    cfgs[sweep_name(w)] = ("balanced", replace(avail, margin_weight=w))
            # w = 0 is "propensity order under availability" (the roadmap's anchor), distinct from relevance order
        res, frames = run_configs(con, inp.fold, df, cfgs)
        results[sc] = res
        if sc == "base":
            base_frames = frames
            segments = segments_of(frames, [RAW, FAIR, *KEY[1:], sweep_name(0.0), sweep_name(0.25)])
            ref_margin_base = cfgs[RAW][1].reference_margin
            if sc == "base":  # determinism: the same configuration twice gives identical per-customer outcomes
                top, _ = rerank(df, "balanced", cfgs["margin weight 0.5 + availability"][1])
                _, again = evaluate(con, inp.fold, top, rerank(df, "relevance", cfgs[RAW][1])[0])
                same = all(np.array_equal(again[c].to_numpy(), frames["margin weight 0.5 + availability"][c].to_numpy())
                           for c in ("ap", "hits_av", "margin_av"))  # fmt: skip
                assert same, "re-running a configuration changed its per-customer outcomes"
                checks["deterministic_rerun_identical"] = True
        print(f"{sc}: done ({time.time() - t0:.0f}s)", flush=True)

    # ---- robustness: seeds 43 and 44, base scenario, anchors and named weights ---------------------------------
    robust: dict[str, dict] = {}
    for sd in (43, 44):
        df = inp.frame(inp.none_scores(sd), "base")
        cfgs = configurations(reference_margin(df))
        r, _ = run_configs(con, inp.fold, df, {n: cfgs[n] for n in ROBUST})
        robust[str(sd)] = r
        print(f"seed {sd} robustness done ({time.time() - t0:.0f}s)", flush=True)

    outcomes = pl.DataFrame(
        {"customer_idx": base_frames[RAW]["customer_idx"], "history_segment": base_frames[RAW]["history_segment"]}
    )
    for n, f in base_frames.items():
        outcomes = outcomes.with_columns(
            f["ap"].alias(f"{n} | ap"), f["hits_av"].alias(f"{n} | hits_av"), f["margin_av"].alias(f"{n} | margin_av")
        )
    doc = {
        "candidate": {"variant": CANDIDATE, "seed": PRIMARY_SEED, "features": len(feats), "robustness_seeds": [43, 44]},
        "fold": inp.fold.name, "population": "reporting", "customers": int(expected.size), "n_boot": N_BOOT,
        "scenarios": results, "segments_base": segments, "robustness_base": robust, "sweep_weights": SWEEP,
        "sweep_names": {str(w): sweep_name(w) for w in SWEEP},
        "reference_margin_base": ref_margin_base, "checks": checks,
        "p05_gate": "INCONCLUSIVE (unchanged by this evaluation)",
    }  # fmt: skip

    def writer(d: Path) -> None:
        (d / "results.json").write_text(json.dumps(round_floats(doc), indent=2, default=str) + "\n")
        outcomes.write_parquet(d / "base_customer_outcomes.parquet", compression="zstd")
        figure(results["base"], d)

    at.write_artifact(
        out_root,
        "results",
        "business_evaluation",
        writer,
        {
            "experiment": EXPERIMENT,
            "population": "reporting",
            "protocol_version": inp.protocol.version,
            "fold": inp.fold.name,
            "customers": int(expected.size),
            "population_digest": digest,
            "candidate": CANDIDATE,
            "primary_seed": PRIMARY_SEED,
            "synthetic_commercial_inputs": True,
            "inputs": inputs,
            "checks": checks,
            "git": at.git_state(),
            "power": power_state(),
            "code": {"script_sha256": at.sha256_file(Path(__file__))},
            "n_boot": N_BOOT,
            "elapsed_seconds": round(time.time() - t0, 1),
            "not_accessed": "w00_test (spent fold)",
            "no_training_no_scoring": "stored scores only; no model file read",
        },
    )
    print(f"written under {final} in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
