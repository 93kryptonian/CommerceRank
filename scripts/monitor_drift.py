"""Day 23: feature and score drift between the training folds and the validation fold -> reports/drift_report.{json,md}.

Light compute: reads stored feature files only (no model scoring except the saved relevance scores).
Bias control: training files keep only a 15% sample of negatives, so candidate-level features are compared on negatives
only (a uniform sample), and customer-level features are compared once per customer, never per candidate row.
A second comparison (the same weeks one year earlier vs validation) shows what real seasonal drift looks like, and a
synthetic-shift check proves the monitor can fire.
"""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl

from commercerank.config import PROJECT_ROOT, get_settings
from commercerank.monitoring.drift import MAJOR, MODERATE, drift_table, psi
from commercerank.ranking.variant import RANKER_DIR, SCORES_FILE
from commercerank.utils.serialize import round_floats

REFERENCE_FOLDS = ["w02_train", "w03_train", "w04_train", "w05_train"]
SEASONAL_FOLDS = ["w52_train", "w53_train"]
CUSTOMER_PREFIXES = ("c_", "cust_", "s_", "price_vs_cust")
NON_FEATURES = {"customer_idx", "article_idx", "label", "weight", "group"}


def load(path, features: list[str] | None = None) -> pl.DataFrame:
    lf = pl.scan_parquet(path)
    names = lf.collect_schema().names()
    cols = [c for c in names if c in (features or names)] + [c for c in ("label", "customer_idx") if c in names]
    return lf.select(list(dict.fromkeys(cols))).collect()


def split_frames(df: pl.DataFrame, features: list[str]) -> dict[str, np.ndarray]:
    """Customer-level features once per customer; candidate-level features on negatives only."""
    cust = [f for f in features if f.startswith(CUSTOMER_PREFIXES)]
    cand = [f for f in features if f not in cust]
    out = {
        f: v
        for f, v in ((f, df.unique("customer_idx", keep="first", maintain_order=False)[f].to_numpy()) for f in cust)
    }
    neg = df.filter(pl.col("label") == 0)
    out.update({f: neg[f].to_numpy() for f in cand})
    return out


def main() -> None:
    t0 = time.time()
    s = get_settings()
    root = s.paths.features_dir / "ranking"
    meta = json.loads((PROJECT_ROOT / "artifacts" / "ranker" / RANKER_DIR / "meta.json").read_text())
    features = meta["features"]

    by_fold = {
        f: split_frames(load(root / f / "train.parquet", features), features) for f in REFERENCE_FOLDS + SEASONAL_FOLDS
    }

    def pooled(folds: list[str]) -> dict[str, np.ndarray]:
        parts = [by_fold[f] for f in folds]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    ref = pooled(REFERENCE_FOLDS)
    # noise floor: how far apart two adjacent *training* weeks already are, per feature
    pairs = list(zip(REFERENCE_FOLDS[:-1], REFERENCE_FOLDS[1:], strict=True))
    floor = {f: max(psi(by_fold[a][f], by_fold[b][f]) for a, b in pairs) for f in ref}
    cur = split_frames(load(root / "w01_validation" / "eval_sample.parquet", features), features)
    seasonal = pooled(SEASONAL_FOLDS)

    recent = drift_table(ref, cur)
    season = drift_table(seasonal, cur)
    for rows in (recent, season):
        for r in rows:
            r["week_to_week_floor"] = floor.get(r["feature"], 0.0)
            # unusual = beyond the moderate threshold AND more than twice the largest gap seen between adjacent training weeks
            r["unusual"] = bool(r["psi"] > MODERATE and r["psi"] > 2 * r["week_to_week_floor"])

    # relevance score of the shipped model (negatives only, same bias control)
    scores = pl.read_parquet(root / "w01_validation" / SCORES_FILE, columns=["relevance_score", "label"])
    score_psi = None  # no training-fold scores are stored; reported as unavailable rather than guessed

    # sensitivity: the monitor must fire on a deliberate shift and stay quiet on a resample
    rng = np.random.default_rng(0)
    probe = ref[next(f for f in features if f in ref and np.nanstd(ref[f]) > 0 and len(np.unique(ref[f])) > 20)]
    probe = probe[~np.isnan(probe)]
    sensitivity = {
        "same_data_resampled_psi": psi(probe, rng.choice(probe, size=len(probe))),
        "mean_shifted_by_0.5_std_psi": psi(probe, probe + 0.5 * probe.std()),
        "mean_shifted_by_2_std_psi": psi(probe, probe + 2 * probe.std()),
    }
    assert sensitivity["same_data_resampled_psi"] < MODERATE < MAJOR < sensitivity["mean_shifted_by_2_std_psi"]

    def counts(rows):
        return {
            **{k: sum(r["severity"] == k for r in rows) for k in ("stable", "moderate", "major")},
            "unusual": sum(r["unusual"] for r in rows),
        }

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "features": len(features),
        "reference": {"folds": REFERENCE_FOLDS, "rows": {k: len(v) for k, v in list(ref.items())[:1]}},
        "current": "w01_validation (eval_sample)",
        "thresholds": {"moderate": MODERATE, "major": MAJOR},
        "recent_weeks_vs_validation": {
            "counts": counts(recent),
            "top": recent[:15],
            "unusual": [r for r in recent if r["unusual"]],
        },
        "year_earlier_vs_validation": {
            "folds": SEASONAL_FOLDS,
            "counts": counts(season),
            "top": season[:15],
            "unusual": [r for r in season if r["unusual"]],
        },
        "sensitivity": sensitivity,
        "validation_relevance_score": {
            "mean": float(scores["relevance_score"].mean()),
            "psi_vs_training": score_psi,
            "note": "training-fold scores are not stored",
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (s.paths.reports_dir / "drift_report.json").write_text(json.dumps(round_floats(report), indent=2))
    (s.paths.reports_dir / "drift_report.md").write_text(to_markdown(report))
    print(
        json.dumps(
            round_floats(
                {k: report[k] for k in ("recent_weeks_vs_validation", "year_earlier_vs_validation", "sensitivity")}, 4
            ),
            default=str,
        )[:1500]
    )


def to_markdown(r: dict) -> str:
    L = ["# Feature Drift Report (Sprint 4 · Day 23)", ""]
    L.append(
        f"PSI of {r['features']} model features, current = validation fold. Convention: < {r['thresholds']['moderate']} stable, "
        f"{r['thresholds']['moderate']}-{r['thresholds']['major']} moderate, > {r['thresholds']['major']} major (a rule of thumb, not a statistical test). "
        "Customer-level features are compared once per customer; candidate-level features on negatives only (training files keep a uniform 15% sample of negatives)."
    )
    for key, title in (
        ("recent_weeks_vs_validation", f"Training weeks {', '.join(REFERENCE_FOLDS)} vs validation"),
        ("year_earlier_vs_validation", f"Same season one year earlier ({', '.join(SEASONAL_FOLDS)}) vs validation"),
    ):
        d = r[key]
        L += [
            "",
            f"## {title}",
            "",
            f"Stable {d['counts']['stable']}, moderate {d['counts']['moderate']}, major {d['counts']['major']}.",
            "",
            "| Feature | PSI | Severity |",
            "|---|--:|---|",
        ]
        L += [f"| {x['feature']} | {x['psi']:.3f} | {x['severity']} |" for x in d["top"][:10]]
    se = r["sensitivity"]
    L += [
        "",
        "## Does the monitor work? (synthetic checks)",
        "",
        "| Check | PSI | Expected |",
        "|---|--:|---|",
        f"| same data resampled | {se['same_data_resampled_psi']:.4f} | stable |",
        f"| shifted by 0.5 std | {se['mean_shifted_by_0.5_std_psi']:.3f} | moderate or major |",
        f"| shifted by 2 std | {se['mean_shifted_by_2_std_psi']:.3f} | major |",
    ]
    L += [
        "",
        "## Limits",
        "",
        "- The adjacent-week floor is the largest PSI between two neighbouring training weeks (three pairs); a feature is only called unusual when it is beyond it twice over. Category-share features move every week with fashion and sales, so raw PSI over-alerts on them.",
        "- Drift in inputs does not prove a quality loss; it is a prompt to re-evaluate. Neither does a quiet monitor prove quality: only labelled outcomes do.",
        "- The relevance-score distribution is not compared because training-fold scores are not stored (needs a scoring pass, deferred).",
        "- Production use needs the same computation over the live request features, which requires feature logging that the prototype API does not do (it serves precomputed pools).",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
