"""Champion/challenger evaluation gate: pure functions over report dictionaries (CI needs no data or models)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import polars as pl


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"rule": name, "passed": bool(ok), "detail": detail}


def snapshot(report: dict[str, Any], model: str) -> dict[str, Any]:
    """The part of an evaluation report the gate needs; this is what is stored as the champion."""
    m = report["summary"][model]
    return {
        "model": model,
        "fold": report["fold"],
        "map_12": m["map_12"],
        "map_12_ci": m["map_12_ci"],
        "recall_200": m["recall_200"],
        "lists_complete": m["lists_complete"],
        "catalog_coverage": report["exposure"][model]["catalog_coverage"],
        "stale_slot_share": report["exposure"][model]["stale_slot_share"],
        "segments": {k: v["map_12"] for k, v in report["segments"][model].items()},
        "best_baseline_map_12": max(v["map_12"] for k, v in report["summary"].items() if k != model),
        "n_customers": m["n_customers"],
    }


def evaluate_gate(challenger: dict[str, Any], champion: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Compare two snapshots. Returns {"passed": bool, "checks": [...]}; every rule is always evaluated and reported."""
    c, ch = challenger, champion
    checks = [
        _check("evaluated on an allowed fold", c["fold"] in cfg["allowed_folds"], f"fold={c['fold']}"),
        _check("same evaluation fold as champion", c["fold"] == ch["fold"], f"{c['fold']} vs {ch['fold']}"),
        _check("all lists complete", c["lists_complete"] == 1.0, f"lists_complete={c['lists_complete']}"),
        _check(
            "MAP@12 not worse than champion",
            c["map_12"] >= ch["map_12"] - cfg["max_map_drop"],
            f"{c['map_12']:.5f} vs {ch['map_12']:.5f} (allowed drop {cfg['max_map_drop']})",
        ),
    ]
    if cfg["require_ci_overlap"]:
        checks.append(
            _check(
                "MAP@12 interval reaches champion",
                c["map_12_ci"][1] >= ch["map_12"],
                f"upper bound {c['map_12_ci'][1]:.5f} vs champion {ch['map_12']:.5f}",
            )
        )
    if cfg["must_beat_baseline"]:
        checks.append(
            _check(
                "beats the best baseline",
                c["map_12"] > c["best_baseline_map_12"],
                f"{c['map_12']:.5f} vs {c['best_baseline_map_12']:.5f}",
            )
        )
    checks += [
        _check(
            "Recall@200 guard",
            c["recall_200"] >= ch["recall_200"] - cfg["max_recall200_drop"],
            f"{c['recall_200']:.4f} vs {ch['recall_200']:.4f}",
        ),
        _check(
            "catalogue coverage floor",
            c["catalog_coverage"] >= cfg["min_catalog_coverage"],
            f"{c['catalog_coverage']:.3f} (floor {cfg['min_catalog_coverage']})",
        ),
        _check(
            "stale-article share cap",
            c["stale_slot_share"] <= cfg["max_stale_slot_share"],
            f"{c['stale_slot_share']:.5f} (cap {cfg['max_stale_slot_share']})",
        ),
    ]
    worst = {}
    for seg, base in ch["segments"].items():
        new = c["segments"].get(seg)
        worst[seg] = None if new is None else (new / base - 1.0 if base else 0.0)
    missing = [s for s, v in worst.items() if v is None]
    drops = {s: v for s, v in worst.items() if v is not None}
    bad = {s: v for s, v in drops.items() if v < -cfg["max_segment_relative_drop"]}
    checks.append(
        _check(
            "no segment regression",
            not bad and not missing,
            "worst "
            + (f"{min(drops, key=drops.get)} {min(drops.values()):+.1%}" if drops else "n/a")
            + (f"; missing segments {missing}" if missing else ""),
        )
    )
    return {"passed": all(x["passed"] for x in checks), "checks": checks}


# ======================================================================================================================
# P0-5: paired statistical gate. ``evaluate_gate`` above is kept unchanged (legacy, unpaired snapshot rules). The code
# below adds the statistically sound path: paired per-customer comparison, computed list completeness, coverage relative
# to the champion, explicit waivers and a four-state decision. It never promotes a model: it only reports a decision.
# ======================================================================================================================
PASS, FAIL, INCONCLUSIVE, WAIVED = "PASS", "FAIL", "INCONCLUSIVE", "WAIVED"

_PARAM_KEYS = (
    "n_boot", "rerun_boot", "level", "seed", "min_customers_per_comparison", "min_customers_per_segment",
    "descriptive_segments", "min_relative_topk_coverage",
)  # fmt: skip

_LABEL_RULES = {"evaluated on an allowed fold", "same evaluation fold as champion"}  # need only the fold labels

# legacy rules (by their rule text) that need only the evaluation-report snapshots, and the ids they get in paired mode
_RETAINED = {
    "evaluated on an allowed fold": ("fold_allowed", False),
    "same evaluation fold as champion": ("fold_same", False),
    "beats the best baseline": ("beats_baseline", True),
    "Recall@200 guard": ("recall200_guard", True),
    "stale-article share cap": ("stale_share_cap", True),
}
# legacy rules replaced in paired mode (independent intervals, point estimates, absolute floors, or a trusted flag)
_SUPERSEDED = {
    "all lists complete": "computed from the scored lists (lists_complete)",
    "MAP@12 not worse than champion": "paired overall non-inferiority (overall_noninferiority)",
    "MAP@12 interval reaches champion": "paired overall non-inferiority (independent intervals are not a paired test)",
    "catalogue coverage floor": "top-k article coverage relative to the champion (topk_coverage_vs_champion)",
    "no segment regression": "paired per-segment non-inferiority (segment_noninferiority:<segment>)",
}


@dataclass
class ModelEvidence:
    """Per-customer evidence of one model: one metrics frame and one scores frame per seed (same seeds, same customers).

    ``metrics``: columns customer_idx, history_segment, ap. ``scores``: columns customer_idx, article_idx, score
    (the full candidate pool of every customer, higher = better).
    """

    name: str
    metrics: list[pl.DataFrame]
    scores: list[pl.DataFrame] = field(default_factory=list)


def _chk(cid: str, rule: str, status: str, detail: str, *, waivable: bool = True, blocking: bool = True, **extra: Any):
    return {"id": cid, "rule": rule, "status": status, "passed": status == PASS, "detail": detail,
            "waivable": waivable, "blocking": blocking, **extra}  # fmt: skip


def align_pairs(cand: list[pl.DataFrame], champ: list[pl.DataFrame]) -> dict[str, Any]:
    """Align candidate and champion per-customer AP on the same customers (seed-averaged per customer).

    Never pairs on an intersection: a customer present on one side only, a duplicate customer, a missing or non-finite
    value, or a different segment label makes the pairing invalid (``ok`` False, ``problems`` lists why), because an
    intersection would let a model with missing lists look better.
    """
    problems: list[str] = []
    frames = [("candidate", i, f) for i, f in enumerate(cand)] + [("champion", i, f) for i, f in enumerate(champ)]
    if not cand or not champ:
        return {"ok": False, "problems": ["candidate and champion each need at least one metrics frame"]}
    if len(cand) != len(champ):
        problems.append(f"different number of seeds: candidate {len(cand)}, champion {len(champ)}")
    clean: list[pl.DataFrame] = []
    for side, i, f in frames:
        miss = {"customer_idx", "history_segment", "ap"} - set(f.columns)
        if miss:
            return {"ok": False, "problems": [f"{side}[{i}] lacks columns {sorted(miss)}"]}
        if f["customer_idx"].n_unique() != f.height:
            problems.append(f"{side}[{i}] has duplicate customers")
        if f["ap"].null_count() or not np.isfinite(f["ap"].to_numpy()).all():
            problems.append(f"{side}[{i}] has null or non-finite AP")
        clean.append(f.sort("customer_idx"))
    ref = clean[0]
    for (side, i, _), f in zip(frames, clean, strict=True):
        if f.height != ref.height or not np.array_equal(f["customer_idx"].to_numpy(), ref["customer_idx"].to_numpy()):
            a, b = set(ref["customer_idx"].to_list()), set(f["customer_idx"].to_list())
            problems.append(f"{side}[{i}] customers differ from candidate[0]: {len(a - b)} missing, {len(b - a)} extra")
        elif f["history_segment"].to_list() != ref["history_segment"].to_list():
            problems.append(f"{side}[{i}] history segments differ from candidate[0]")
    if problems:
        return {"ok": False, "problems": problems}
    n_c = len(cand)
    return {
        "ok": True, "problems": [], "customers": ref["customer_idx"].to_numpy(),
        "segment": np.asarray(ref["history_segment"].to_list()),
        "cand_ap": np.mean([f["ap"].to_numpy() for f in clean[:n_c]], axis=0),
        "champ_ap": np.mean([f["ap"].to_numpy() for f in clean[n_c:]], axis=0),
        "cand_seed_map": [float(f["ap"].to_numpy().mean()) for f in clean[:n_c]],
        "champ_seed_map": [float(f["ap"].to_numpy().mean()) for f in clean[n_c:]],
    }  # fmt: skip


def completeness(scores: pl.DataFrame, expected: np.ndarray, *, k: int = 12, n_candidates: int = 200) -> dict[str, Any]:
    """``lists_complete`` computed from the scored lists and the expected customers (never a supplied flag).

    Complete means: every expected customer has a list, no unexpected customer, every list has at least
    ``n_candidates`` distinct candidates (hence a full top-``k``), and every score is finite.
    """
    exp = set(np.asarray(expected).tolist())
    per = scores.group_by("customer_idx").agg(
        pl.len().alias("rows"), pl.col("article_idx").n_unique().alias("distinct"),
        (~pl.col("score").is_finite()).sum().alias("bad_scores"),
    )  # fmt: skip
    have = set(per["customer_idx"].to_list())
    in_exp = per.filter(pl.col("customer_idx").is_in(list(have & exp)))
    out = {
        "expected_customers": len(exp), "customers_with_list": len(have & exp),
        "missing_customers": len(exp - have), "unexpected_customers": len(have - exp),
        "short_pools": int((in_exp["distinct"] < n_candidates).sum()),
        "duplicate_slots": int((in_exp["rows"] - in_exp["distinct"]).sum()),
        "non_finite_scores": int(in_exp["bad_scores"].sum()), "k": k, "expected_candidates": n_candidates,
    }  # fmt: skip
    out["lists_complete"] = bool(
        len(exp) > 0 and out["missing_customers"] == 0 and out["unexpected_customers"] == 0
        and out["short_pools"] == 0 and out["duplicate_slots"] == 0 and out["non_finite_scores"] == 0
    )  # fmt: skip
    return out


def pools_identical(a: pl.DataFrame, b: pl.DataFrame) -> bool:
    """Both scored the same (customer, article) candidate keys (so retrieval, hence Recall@200, is identical)."""
    keys = ["customer_idx", "article_idx"]
    return a.height == b.height and a.select(keys).sort(keys).equals(b.select(keys).sort(keys))


def topk_coverage(scores: pl.DataFrame, k: int = 12) -> int:
    """Distinct articles that appear in any customer's top-``k`` (exposure diversity, not retrieval recall)."""
    from commercerank.evaluation.compare import ranks_from_scores

    return int(ranks_from_scores(scores, k)["article_idx"].n_unique())


def _near(lo: float, hi: float, sd: float, n_boot: int, boundary: float, mult: float = 3.0) -> bool:
    from commercerank.ranking.attribution import mc_error_of_bound

    tol = mult * mc_error_of_bound(sd, n_boot)
    return any(abs(b - boundary) <= tol for b in (lo, hi))


def classify_ci(lo: float, hi: float, tol: float, borderline: bool = False) -> tuple[str, str]:
    """Decision from the interval alone. Touching the bound (lo == -tol or hi == -tol) is INCONCLUSIVE."""
    if borderline:
        return INCONCLUSIVE, "BORDERLINE: CI bound within 3 Monte-Carlo errors of the bound after escalation"
    if hi < -tol:
        return FAIL, "whole CI below the non-inferiority bound"
    if lo > -tol:
        return PASS, "whole CI above the non-inferiority bound"
    return INCONCLUSIVE, "CI crosses or touches the non-inferiority bound"


def noninferiority(
    delta: np.ndarray, tol: float, pc: dict[str, Any], *, seed: int | None = None, min_n: int | None = None
) -> dict[str, Any]:
    """Paired non-inferiority verdict for one per-customer difference array (candidate minus champion).

    The decision uses the 95% CI only (``classify_ci``); the point estimate is reported but never decides:
    * PASS: the lower bound is above -tol;
    * FAIL: the upper bound is below -tol (confidently worse than allowed);
    * INCONCLUSIVE: the interval crosses or touches -tol, a bound is within 3 Monte-Carlo errors of -tol after the one
      escalation (BORDERLINE), or there are too few customers.
    The escalation is the P0-1 procedure: a bound near -tol is recomputed once with ``rerun_boot`` resamples.
    """
    from commercerank.ranking.attribution import bootstrap_means, interval

    n = int(delta.size)
    seed = pc["seed"] if seed is None else seed
    mean = float(delta.mean()) if n else float("nan")
    base = {"n": n, "mean_diff": mean, "tolerance": tol, "ci_low": None, "ci_high": None, "resamples": 0,
            "rerun_performed": False, "borderline": False}  # fmt: skip
    min_n = pc["min_customers_per_comparison"] if min_n is None else min_n
    if n < min_n:
        return {**base, "status": INCONCLUSIVE, "reason": f"insufficient sample: {n} < {min_n}"}
    used = pc["n_boot"]
    lo, hi, sd = interval(bootstrap_means({"d": delta}, used, seed)["d"], pc["level"])
    rerun = False
    if _near(lo, hi, sd, used, -tol):
        used, rerun = pc["rerun_boot"], True
        lo, hi, sd = interval(bootstrap_means({"d": delta}, used, seed)["d"], pc["level"])
    borderline = _near(lo, hi, sd, used, -tol)
    base.update(ci_low=lo, ci_high=hi, resamples=used, rerun_performed=rerun, borderline=borderline)
    status, reason = classify_ci(lo, hi, tol, borderline)
    return {**base, "status": status, "reason": reason}


def _fmt(v: dict[str, Any]) -> str:
    if v["ci_low"] is None:
        return f"n={v['n']}: {v['reason']}"
    return (f"delta {v['mean_diff']:+.5f} [{v['ci_low']:+.5f}, {v['ci_high']:+.5f}], bound -{v['tolerance']:.5f}, "
            f"n={v['n']}, {v['resamples']} resamples" + (" (escalated)" if v["rerun_performed"] else "")
            + f": {v['reason']}")  # fmt: skip


def validate_waivers(raw: Any) -> list[dict[str, Any]]:
    """Waiver records must carry id, check, candidate, approver, reason, decision='waive', and an expiry date."""
    items = (raw or {}).get("waivers") or []
    need = ("id", "check", "candidate", "approver", "reason", "decision", "expires")
    out = []
    for w in items:
        missing = [f for f in need if not w.get(f)]
        if missing or w["decision"] != "waive":
            raise ValueError(f"invalid waiver {w.get('id')!r}: missing {missing}, decision must be 'waive'")
        exp = w["expires"] if isinstance(w["expires"], date) else date.fromisoformat(str(w["expires"]))
        out.append({**w, "expires": exp})
    ids = [w["id"] for w in out]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate waiver ids")
    return out


def apply_waivers(
    checks: list[dict[str, Any]], waivers: list[dict[str, Any]], *, candidate: str, today: date
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Turn waived FAIL/INCONCLUSIVE checks into WAIVED without touching the measured values.

    A waived check keeps ``underlying_status`` and its original ``detail``; it gains the waiver record. A waiver is
    ignored (and logged with its outcome) if expired, for another candidate, for an unknown or already passing check,
    or for a rule that is not waivable (fold, alignment, completeness).
    """
    by_id = {c["id"]: c for c in checks}
    log, out = [], {c["id"]: dict(c) for c in checks}
    for w in waivers:
        rec = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in w.items()}
        c = by_id.get(w["check"])
        if w["candidate"] != candidate:
            rec["outcome"] = "ignored: other candidate"
        elif w["expires"] < today:
            rec["outcome"] = "ignored: expired"
        elif c is None:
            rec["outcome"] = "ignored: unknown check"
        elif not c["waivable"]:
            rec["outcome"] = "rejected: this rule is not waivable"
        elif c["status"] == PASS:
            rec["outcome"] = "unused: the check passed"
        elif c["status"] == WAIVED:
            rec["outcome"] = "ignored: already waived"
        else:
            out[c["id"]].update(status=WAIVED, passed=False, underlying_status=c["status"],
                                waiver={"id": w["id"], "approver": w["approver"], "reason": w["reason"],
                                        "expires": rec["expires"]})  # fmt: skip
            rec["outcome"] = f"applied to {c['status']}"
        log.append(rec)
    return list(out.values()), log


def decide_paired(checks: list[dict[str, Any]]) -> str:
    """FAIL if any blocking check failed; else INCONCLUSIVE if any blocking check is inconclusive; else WAIVED if any
    blocking check was waived; else PASS. Non-blocking (descriptive) checks never change the decision."""
    st = [c["status"] for c in checks if c["blocking"]]
    if FAIL in st:
        return FAIL
    if INCONCLUSIVE in st:
        return INCONCLUSIVE
    return WAIVED if WAIVED in st else PASS


def evaluate_paired_gate(
    challenger: dict[str, Any] | None,
    champion: dict[str, Any] | None,
    cfg: dict[str, Any],
    *,
    cand: ModelEvidence,
    champ: ModelEvidence,
    expected_customers: np.ndarray,
    waivers: list[dict[str, Any]] | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Paired champion/challenger gate. Returns the decision, every check with its own status, and a promotion block.

    ``challenger``/``champion`` are report snapshots (``snapshot()``); they feed only the rules that need report
    numbers (fold, baseline, stale share, and Recall@200 when the pools differ). Everything statistical comes from the
    per-customer evidence. A missing snapshot, or one over a different customer population than the paired evidence,
    makes the metric rules INCONCLUSIVE, never PASS. Recall@200 is exactly equal if both models scored identical pools.
    """
    pc, today = cfg["paired"], today or date.today()
    checks: list[dict[str, Any]] = []
    # ---- rules that need report snapshots. Fold labels are plain strings, always usable. The metric rules (baseline,
    # stale share, and Recall@200 when the candidate pools differ) are used only if the snapshots describe the same
    # customers as the paired evidence; otherwise they are INCONCLUSIVE with the reason, never silently applied.
    n_need = int(np.asarray(expected_customers).size)
    snaps = challenger is not None and champion is not None
    why = "report snapshot missing"
    if snaps:
        ns = (challenger or {}).get("n_customers"), (champion or {}).get("n_customers")
        compatible = all(n == n_need for n in ns)
        why = f"snapshot population ({ns[0]} / {ns[1]} customers) differs from the paired evidence ({n_need})"
    else:
        compatible = False
    legacy = {c["rule"]: c for c in evaluate_gate(challenger, champion, cfg)["checks"]} if snaps else {}  # type: ignore[arg-type]
    pools_same = bool(cand.scores) and len(cand.scores) == len(champ.scores)
    pools_same = pools_same and all(pools_identical(a, b) for a, b in zip(cand.scores, champ.scores, strict=True))
    for rule, (cid, waivable) in _RETAINED.items():
        if rule == "Recall@200 guard" and pools_same:
            checks.append(
                _chk(
                    cid,
                    rule,
                    PASS,
                    "identical candidate pools (same customer/article keys for every seed): "
                    "the Recall@200 difference is exactly 0",
                    waivable=waivable,
                )
            )
        elif rule in legacy and (compatible or rule in _LABEL_RULES):
            c = legacy[rule]
            checks.append(_chk(cid, rule, PASS if c["passed"] else FAIL, c["detail"], waivable=waivable))
        else:
            checks.append(_chk(cid, rule, INCONCLUSIVE, f"not evaluated: {why}", waivable=waivable))
    # ---- completeness, computed from the scored lists of every seed and both models
    comp = {}
    for label, ev in (("candidate", cand), ("champion", champ)):
        per = [
            completeness(s, expected_customers, k=pc["top_k"], n_candidates=pc["expected_candidates"])
            for s in ev.scores
        ]
        comp[label] = per
        ok = bool(per) and all(p["lists_complete"] for p in per)
        bad = [p for p in per if not p["lists_complete"]]
        detail = (f"{len(per)} seed(s) complete for {per[0]['expected_customers']} expected customers" if ok else
                  "no scored lists supplied" if not per else
                  "; ".join(f"missing {p['missing_customers']}, unexpected {p['unexpected_customers']}, short pools "
                            f"{p['short_pools']}, duplicates {p['duplicate_slots']}, "
                            f"non-finite {p['non_finite_scores']}"
                            for p in bad))  # fmt: skip
        claim = (challenger if label == "candidate" else champion) or {}
        if "lists_complete" in claim and bool(claim["lists_complete"] == 1.0) != ok:
            detail += f" (the supplied flag lists_complete={claim['lists_complete']} disagrees and is ignored)"
        checks.append(
            _chk(
                f"lists_complete:{label}",
                f"{label} lists complete (computed)",
                PASS if ok else FAIL,
                detail,
                waivable=False,
            )
        )
    # ---- pairing
    pair = align_pairs(cand.metrics, champ.metrics)
    pair_ok = pair["ok"]
    exp_ids = np.sort(np.asarray(expected_customers))
    if pair_ok and not np.array_equal(pair["customers"], exp_ids):
        pair_ok = False
        pair = {"ok": False, "problems": ["paired customers differ from the expected population"]}
    checks.append(_chk("population_alignment", "candidate and champion evaluated on the same customers",
                       PASS if pair_ok else FAIL,
                       f"{len(pair['customers'])} customers, identical segments" if pair_ok
                       else "; ".join(pair["problems"]),
                       waivable=False))  # fmt: skip
    stats: dict[str, Any] = {}
    if pair_ok:
        delta = pair["cand_ap"] - pair["champ_ap"]
        seg = pair["segment"]
        tol = cfg["max_map_drop"]
        v = noninferiority(delta, tol, pc)
        stats["overall"] = v
        checks.append(_chk("overall_noninferiority", "paired MAP@12 non-inferiority vs champion", v["status"], _fmt(v)))
        stats["segments"] = {}
        for g in sorted(set(seg.tolist())):
            m = seg == g
            seg_tol = cfg["max_segment_relative_drop"] * float(pair["champ_ap"][m].mean())
            vg = noninferiority(delta[m], seg_tol, pc, min_n=pc["min_customers_per_segment"])
            vg["champion_map"] = float(pair["champ_ap"][m].mean())
            vg["candidate_map"] = float(pair["cand_ap"][m].mean())
            stats["segments"][g] = vg
            descriptive = g in pc["descriptive_segments"]
            status = vg["status"]
            note = ""
            if descriptive and status != FAIL:
                note = " [descriptive segment: not evidence of non-inferiority; blocks only if confidently worse]"
            checks.append(_chk(f"segment_noninferiority:{g}", f"paired segment non-inferiority: {g}", status,
                               _fmt(vg) + note, blocking=not (descriptive and status != FAIL),
                               descriptive=descriptive))  # fmt: skip
        stats["seed_map"] = {"candidate": pair["cand_seed_map"], "champion": pair["champ_seed_map"]}
    # ---- coverage relative to the champion (top-k exposure on the same customers; not retrieval recall)
    cov: dict[str, Any] = {}
    lists_ok = all(c["status"] == PASS for c in checks if c["id"].startswith("lists_complete"))
    if lists_ok and len(cand.scores) == len(champ.scores):
        ratios = []
        for a, b in zip(cand.scores, champ.scores, strict=True):
            na, nb = topk_coverage(a, pc["top_k"]), topk_coverage(b, pc["top_k"])
            ratios.append({"candidate_distinct": na, "champion_distinct": nb, "ratio": na / nb if nb else 0.0})
        worst = min(r["ratio"] for r in ratios)
        cov = {"per_seed": ratios, "min_ratio": worst, "floor": pc["min_relative_topk_coverage"], "k": pc["top_k"]}
        checks.append(_chk("topk_coverage_vs_champion", "top-k article coverage relative to champion",
                           PASS if worst >= pc["min_relative_topk_coverage"] else FAIL,
                           f"min ratio over seeds {worst:.3f} (floor {pc['min_relative_topk_coverage']})"))  # fmt: skip
    else:
        checks.append(_chk("topk_coverage_vs_champion", "top-k article coverage relative to champion", INCONCLUSIVE,
                           "not evaluated: lists incomplete or seeds not matched"))  # fmt: skip
    # ---- waivers, decision, promotion block
    checks, wlog = apply_waivers(checks, waivers or [], candidate=cand.name, today=today)
    decision = decide_paired(checks)
    return {
        "mode": "paired", "candidate": cand.name, "champion": champ.name, "decision": decision,
        "statistically_accepted": decision in (PASS, WAIVED),
        "passed": decision == PASS,
        "promotion": {"automatic": False, "performed": False,
                      "note": "The gate reports a decision only. Promotion is a separate, explicit owner action."},
        "checks": checks, "waivers": wlog, "paired": stats, "completeness": comp, "coverage": cov,
        "non_blocking_inconclusive": [c["id"] for c in checks if not c["blocking"] and c["status"] == INCONCLUSIVE],
        "superseded_legacy_rules": _SUPERSEDED,
        "parameters": {k: pc[k] for k in _PARAM_KEYS}
        | {"max_map_drop": cfg["max_map_drop"], "max_segment_relative_drop": cfg["max_segment_relative_drop"]},
        "evaluated_on": today.isoformat(),
    }  # fmt: skip
