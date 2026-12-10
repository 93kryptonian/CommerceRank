"""P0-5 paired evaluation gate on synthetic evidence: alignment, determinism, CI vs bound, samples, segments, coverage,
computed completeness, waivers, and the absence of any automatic promotion. No data, no models."""

import copy
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from commercerank.mlops import gate as g

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "configs" / "gate.yaml").read_text())
CFG["paired"] = {**CFG["paired"], "n_boot": 400, "rerun_boot": 1200, "min_customers_per_comparison": 300,
                 "min_customers_per_segment": 150, "descriptive_segments": ["cold_start"]}  # fmt: skip
TODAY = date(2026, 12, 3)
N = 1200
SEGS = np.array(["active"] * 600 + ["lapsed"] * 400 + ["cold_start"] * 200)
IDS = np.arange(N) * 2 + 1  # odd customer ids, like the reporting population
K, CAND = 12, 20  # small pools keep the synthetic scores light
PC = {**CFG["paired"], "expected_candidates": CAND}
CFG["paired"] = PC


def metrics(ap: np.ndarray, ids=IDS, seg=SEGS) -> pl.DataFrame:
    return pl.DataFrame({"customer_idx": ids, "history_segment": seg, "ap": ap})


def scores(ids=IDS, shift: int = 0, n_cand: int = CAND) -> pl.DataFrame:
    """CAND candidates per customer; the top-12 articles are drawn from a window that ``shift`` can narrow."""
    rows = []
    for c in ids:
        art = (np.arange(n_cand) + (c % 50)) % 5000
        sc = np.arange(n_cand, dtype=float)[::-1] + (shift * (art % 7))
        rows.append(pl.DataFrame({"customer_idx": np.full(n_cand, c), "article_idx": art, "score": sc}))
    return pl.concat(rows)


def centered(seed, mean, sd, n=N):
    """Normal sample with exactly the requested sample mean (no sampling noise in the point estimate)."""
    d = np.random.default_rng(seed).normal(0.0, sd, n)
    return d - d.mean() + mean


def rng_ap(seed, mean=0.05, n=N):
    return np.clip(np.random.default_rng(seed).normal(mean, 0.05, n), 0, 1)


def evidence(name, ap_list, score_list=None):
    sl = [scores() for _ in ap_list] if score_list is None else score_list
    return g.ModelEvidence(name, [metrics(a) for a in ap_list], sl)


CHAMP_AP = [rng_ap(1), rng_ap(2)]


def run(cand_ap, *, cand_scores=None, champ_scores=None, waivers=None, challenger=None, champion=None, **kw):
    cand = evidence("cand", cand_ap, cand_scores)
    champ = evidence("champ", CHAMP_AP, champ_scores)
    return g.evaluate_paired_gate(challenger, champion, CFG, cand=cand, champ=champ, expected_customers=IDS,
                                  waivers=waivers, today=TODAY, **kw)  # fmt: skip


def by_id(res):
    return {c["id"]: c for c in res["checks"]}


# ------------------------------------------------------------------------------------------------ alignment
def test_pairing_uses_identical_customers_and_averages_seeds():
    r = g.align_pairs([metrics(rng_ap(3))], [metrics(rng_ap(4))])
    assert r["ok"] and np.array_equal(r["customers"], IDS)
    shuffled = metrics(rng_ap(3)).sample(fraction=1.0, shuffle=True, seed=1)
    assert g.align_pairs([shuffled], [metrics(rng_ap(3))])["ok"]  # row order does not matter, customer ids do


def test_missing_extra_duplicate_and_segment_mismatch_invalidate_pairing():
    base = metrics(rng_ap(3))
    assert not g.align_pairs([base.head(N - 5)], [base])["ok"]  # missing customers: no intersection pairing
    extra = pl.concat([base, pl.DataFrame({"customer_idx": [99999], "history_segment": ["active"], "ap": [0.1]})])
    assert not g.align_pairs([extra], [base])["ok"]
    assert not g.align_pairs([pl.concat([base, base.head(1)])], [base])["ok"]  # duplicate customer
    other = base.with_columns(pl.when(pl.col("customer_idx") == IDS[0]).then(pl.lit("lapsed")).otherwise(
        pl.col("history_segment")).alias("history_segment"))  # fmt: skip
    r = g.align_pairs([other], [base])
    assert not r["ok"] and "segments differ" in r["problems"][0]
    assert not g.align_pairs([base.with_columns(pl.lit(float("nan")).alias("ap"))], [base])["ok"]


def test_gate_fails_population_alignment_when_candidate_lists_are_missing():
    ap = rng_ap(5)
    cand = g.ModelEvidence("cand", [metrics(ap).head(N - 10)], [scores(IDS[:-10])])
    champ = evidence("champ", [CHAMP_AP[0]])
    res = g.evaluate_paired_gate(None, None, CFG, cand=cand, champ=champ, expected_customers=IDS, today=TODAY)
    c = by_id(res)
    assert c["population_alignment"]["status"] == g.FAIL and c["lists_complete:candidate"]["status"] == g.FAIL
    assert res["decision"] == g.FAIL and "overall_noninferiority" not in c  # nothing is compared on an intersection


# ------------------------------------------------------------------------------------------------ bootstrap
def test_bootstrap_is_deterministic_and_seed_sensitive():
    d = np.random.default_rng(0).normal(0.0, 0.05, N)
    a = g.noninferiority(d, 0.0005, PC)
    assert a == g.noninferiority(d, 0.0005, PC)
    assert a["ci_low"] != g.noninferiority(d, 0.0005, PC, seed=7)["ci_low"]


# ------------------------------------------------------------------------------------------------ CI vs bound
def test_clearly_better_candidate_passes_and_clearly_worse_fails():
    better = g.noninferiority(centered(1, 0.01, 0.01), 0.0005, PC)
    worse = g.noninferiority(centered(1, -0.01, 0.01), 0.0005, PC)
    assert better["status"] == g.PASS and better["ci_low"] > -0.0005
    assert worse["status"] == g.FAIL and worse["ci_high"] < -0.0005


def test_ci_crossing_the_bound_is_inconclusive_not_pass():
    # mean -0.0002 (inside the bound) with a wide CI: the point estimate looks acceptable but the CI crosses -0.0005
    d = centered(2, -0.0002, 0.02)
    v = g.noninferiority(d, 0.0005, PC)
    assert v["mean_diff"] > -0.0005 and v["ci_low"] < -0.0005 < v["ci_high"]
    assert v["status"] == g.INCONCLUSIVE


def test_point_estimate_below_bound_with_ci_crossing_is_inconclusive_not_fail():
    d = centered(3, -0.0009, 0.02)  # point estimate below -0.0005, interval wide
    v = g.noninferiority(d, 0.0005, PC)
    assert v["mean_diff"] < -0.0005 < v["ci_high"] and v["ci_low"] < -0.0005
    assert v["status"] == g.INCONCLUSIVE and "crosses" in v["reason"]


def _fake_interval(monkeypatch, lo, hi, sd=1e-9):
    """Force the bootstrap interval to (lo, hi) so the decision rule is tested independently of sampling noise."""
    from commercerank.ranking import attribution as at

    monkeypatch.setattr(at, "interval", lambda means, level=0.95: (lo, hi, sd))


def test_point_estimate_below_bound_but_ci_entirely_above_passes(monkeypatch):
    _fake_interval(monkeypatch, -0.0004, 0.0010)  # CI above -0.0005 although the sample mean is below it
    d = centered(5, -0.0007, 0.02)
    v = g.noninferiority(d, 0.0005, PC)
    assert v["mean_diff"] < -0.0005 and v["status"] == g.PASS  # the point estimate is descriptive only


def test_ci_entirely_below_bound_fails(monkeypatch):
    _fake_interval(monkeypatch, -0.0030, -0.0010)
    v = g.noninferiority(centered(6, -0.002, 0.02), 0.0005, PC)
    assert v["status"] == g.FAIL and v["ci_high"] < -0.0005


def test_ci_touching_the_bound_is_inconclusive_on_either_side():
    assert g.classify_ci(-0.0005, 0.001, 0.0005)[0] == g.INCONCLUSIVE  # lower bound touches
    assert g.classify_ci(-0.002, -0.0005, 0.0005)[0] == g.INCONCLUSIVE  # upper bound touches
    assert g.classify_ci(-0.00049, 0.001, 0.0005)[0] == g.PASS
    assert g.classify_ci(-0.002, -0.00051, 0.0005)[0] == g.FAIL
    assert g.classify_ci(-0.0004, 0.001, 0.0005, borderline=True)[0] == g.INCONCLUSIVE  # borderline never passes


def test_borderline_just_inside_fail_or_pass_side_stays_inconclusive(monkeypatch):
    # a bound within 3 Monte-Carlo errors of -tol after escalation: not PASS, not FAIL
    _fake_interval(monkeypatch, -0.0005 + 1e-12, 0.001, sd=0.0005)
    assert g.noninferiority(centered(7, 0.0, 0.02), 0.0005, PC)["status"] == g.INCONCLUSIVE
    _fake_interval(monkeypatch, -0.002, -0.0005 - 1e-12, sd=0.0005)
    assert g.noninferiority(centered(7, -0.001, 0.02), 0.0005, PC)["status"] == g.INCONCLUSIVE


def test_the_escalation_to_100000_resamples_happens_once(monkeypatch):
    from commercerank.ranking import attribution as at

    calls = []
    real = at.bootstrap_means
    monkeypatch.setattr(
        at,
        "bootstrap_means",
        lambda arr, n_boot, seed=0, chunk=250: calls.append(n_boot) or real(arr, n_boot, seed, chunk),
    )
    monkeypatch.setattr(at, "interval", lambda means, level=0.95: (-0.0005, 0.001, 0.0005))  # always near the bound
    v = g.noninferiority(centered(8, 0.0, 0.02), 0.0005, {**PC, "rerun_boot": 2000})
    assert calls == [PC["n_boot"], 2000] and v["rerun_performed"] and v["borderline"] and v["status"] == g.INCONCLUSIVE


def test_borderline_after_escalation_is_inconclusive_and_records_the_rerun():
    d = np.random.default_rng(4).normal(0.0, 0.004, 100000)
    d = d - d.mean()
    # place the lower bound essentially on -tol: shift so that the interval's lower end sits at the bound
    base = g.noninferiority(d, 0.0005, PC)
    shift = -0.0005 - base["ci_low"]
    v = g.noninferiority(d + shift, 0.0005, {**PC, "min_customers_per_comparison": 300})
    assert v["rerun_performed"] and v["borderline"] and v["status"] == g.INCONCLUSIVE and "BORDERLINE" in v["reason"]


def test_segment_below_minimum_gets_no_verdict():
    v = g.noninferiority(np.full(100, -0.5), 0.001, PC, min_n=PC["min_customers_per_segment"] + 1)
    assert v["status"] == g.INCONCLUSIVE and "insufficient" in v["reason"] and v["ci_low"] is None


def test_insufficient_sample_is_inconclusive_for_any_effect():
    v = g.noninferiority(np.full(50, 0.5), 0.0005, PC)
    assert v["status"] == g.INCONCLUSIVE and "insufficient sample" in v["reason"] and v["ci_low"] is None


# ------------------------------------------------------------------------------------------------ segments
def test_segment_regression_blocks_only_when_confident_and_small_segments_are_descriptive():
    cand = [a.copy() for a in CHAMP_AP]
    for a in cand:
        a[SEGS == "lapsed"] = np.clip(a[SEGS == "lapsed"] - 0.04, 0, 1)  # large regression in one large segment
        a[SEGS == "cold_start"] += centered(11, 0.0, 0.3, int((SEGS == "cold_start").sum()))  # noisy, mean unchanged
    res = run(cand)
    c = by_id(res)
    assert c["segment_noninferiority:lapsed"]["status"] == g.FAIL and res["decision"] == g.FAIL
    # cold_start has 200 customers (< 300): descriptive, never evidence of non-inferiority
    assert c["segment_noninferiority:cold_start"]["blocking"] is False
    assert c["segment_noninferiority:cold_start"]["status"] == g.INCONCLUSIVE
    assert "segment_noninferiority:cold_start" in res["non_blocking_inconclusive"]


def test_small_segment_with_a_confident_regression_still_blocks():
    cand = [a.copy() for a in CHAMP_AP]
    for a in cand:
        a[SEGS == "cold_start"] = 0.0
    c = by_id(run(cand))["segment_noninferiority:cold_start"]
    assert c["status"] == g.FAIL and c["blocking"] is True


def test_identical_candidate_overall_status_follows_paired_ci_not_point_estimate():
    res = run([a.copy() for a in CHAMP_AP])  # delta exactly 0 everywhere; CI is a point at 0, above -bound
    c = by_id(res)
    assert c["overall_noninferiority"]["status"] == g.PASS
    assert res["paired"]["overall"]["mean_diff"] == 0.0


# ------------------------------------------------------------------------------------------------ coverage
def test_coverage_is_relative_to_champion_on_the_same_customers():
    cand_scores = [scores(shift=0) for _ in range(2)]
    res = run([a.copy() for a in CHAMP_AP], cand_scores=cand_scores, champ_scores=[scores(), scores()])
    assert by_id(res)["topk_coverage_vs_champion"]["status"] == g.PASS and res["coverage"]["min_ratio"] == 1.0


def test_low_relative_coverage_fails_while_retrieval_pool_stays_complete():
    def concentrated(ids=IDS):  # every customer gets the same top-12 articles, pool of 20 distinct per customer
        rows = []
        for c in ids:
            art = np.concatenate([np.arange(12), 100 + (c % 50) + np.arange(CAND - 12)])
            sc = np.arange(CAND, dtype=float)[::-1]
            rows.append(pl.DataFrame({"customer_idx": np.full(CAND, c), "article_idx": art, "score": sc}))
        return pl.concat(rows)

    res = run([a.copy() for a in CHAMP_AP], cand_scores=[concentrated(), concentrated()])
    c = by_id(res)
    assert c["lists_complete:candidate"]["status"] == g.PASS  # complete lists, low exposure diversity
    assert c["topk_coverage_vs_champion"]["status"] == g.FAIL and res["coverage"]["min_ratio"] < 0.85
    assert res["decision"] == g.FAIL


# ------------------------------------------------------------------------------------------------ completeness
def test_completeness_is_computed_from_scores_not_supplied():
    exp = IDS
    ok = g.completeness(scores(), exp, k=K, n_candidates=CAND)
    assert ok["lists_complete"] and ok["customers_with_list"] == N
    assert not g.completeness(scores(IDS[:-3]), exp, k=K, n_candidates=CAND)["lists_complete"]  # missing customers
    assert not g.completeness(scores(n_cand=CAND - 1), exp, k=K, n_candidates=CAND)["lists_complete"]  # short pools
    dup = pl.concat([scores(), scores().head(1)])
    assert g.completeness(dup, exp, k=K, n_candidates=CAND)["duplicate_slots"] == 1
    bad = scores().with_columns(pl.when(pl.col("customer_idx") == IDS[0]).then(float("nan")).otherwise(
        pl.col("score")).alias("score"))  # fmt: skip
    assert g.completeness(bad, exp, k=K, n_candidates=CAND)["non_finite_scores"] > 0
    extra = pl.concat([scores(), scores(ids=[999999])])
    assert g.completeness(extra, exp, k=K, n_candidates=CAND)["unexpected_customers"] == 1
    assert not g.completeness(scores(), np.array([]), k=K, n_candidates=CAND)["lists_complete"]  # nothing expected


def test_a_wrong_supplied_lists_complete_flag_cannot_produce_a_pass_or_hide_a_failure():
    snap = {"model": "m", "fold": "w01_validation", "lists_complete": 1.0, "map_12": 0.04, "map_12_ci": [0.03, 0.05],
            "recall_200": 0.2, "catalog_coverage": 0.5, "stale_slot_share": 0.0, "segments": {}, "n_customers": N,
            "best_baseline_map_12": 0.02}  # fmt: skip
    broken = [scores(IDS[:-4]), scores(IDS[:-4])]
    ap = [metrics(a).head(N - 4) for a in CHAMP_AP]
    cand = g.ModelEvidence("cand", ap, broken)
    res = g.evaluate_paired_gate(snap, snap, CFG, cand=cand, champ=evidence("champ", CHAMP_AP), expected_customers=IDS,
                                 today=TODAY)  # fmt: skip
    c = by_id(res)["lists_complete:candidate"]
    assert c["status"] == g.FAIL and "disagrees and is ignored" in c["detail"] and res["decision"] == g.FAIL
    # and the flag cannot fail a complete computation either
    snap0 = {**snap, "lists_complete": 0.0}
    ok = g.evaluate_paired_gate(snap0, snap, CFG, cand=evidence("cand", CHAMP_AP), champ=evidence("champ", CHAMP_AP),
                                expected_customers=IDS, today=TODAY)  # fmt: skip
    assert by_id(ok)["lists_complete:candidate"]["status"] == g.PASS


def test_missing_scores_cannot_pass():
    cand = g.ModelEvidence("cand", [metrics(a) for a in CHAMP_AP], [])  # no lists supplied at all
    res = g.evaluate_paired_gate(None, None, CFG, cand=cand, champ=evidence("champ", CHAMP_AP),
                                 expected_customers=IDS, today=TODAY)  # fmt: skip
    c = by_id(res)
    assert (
        c["lists_complete:candidate"]["status"] == g.FAIL
        and "no scored lists" in c["lists_complete:candidate"]["detail"]
    )
    assert c["topk_coverage_vs_champion"]["status"] == g.INCONCLUSIVE and res["decision"] == g.FAIL


def test_missing_report_snapshots_are_inconclusive_not_pass():
    res = run([a.copy() for a in CHAMP_AP])
    c = by_id(res)
    assert c["beats_baseline"]["status"] == g.INCONCLUSIVE and c["stale_share_cap"]["status"] == g.INCONCLUSIVE
    assert c["recall200_guard"]["status"] == g.PASS  # identical candidate pools: Recall@200 difference is exactly 0
    assert res["decision"] == g.INCONCLUSIVE and not res["statistically_accepted"]


def test_snapshot_over_a_different_population_is_not_silently_used():
    snap = {"model": "m", "fold": "w01_validation", "lists_complete": 1.0, "map_12": 0.04, "map_12_ci": [0.03, 0.05],
            "recall_200": 0.2, "catalog_coverage": 0.5, "stale_slot_share": 0.0, "segments": {},
            "n_customers": N * 2, "best_baseline_map_12": 0.02}  # fmt: skip
    res = run([a.copy() for a in CHAMP_AP], challenger=snap, champion=snap)
    c = by_id(res)
    for cid in ("beats_baseline", "stale_share_cap"):
        assert c[cid]["status"] == g.INCONCLUSIVE and "differs from the paired evidence" in c[cid]["detail"]
    assert c["fold_allowed"]["status"] == g.PASS  # fold labels remain usable
    assert res["decision"] == g.INCONCLUSIVE


def test_different_candidate_pools_make_recall_inconclusive_without_a_compatible_snapshot():
    other = [scores(n_cand=CAND + 1), scores(n_cand=CAND + 1)]  # a different pool (extra candidate per customer)
    res = run([a.copy() for a in CHAMP_AP], cand_scores=other)
    assert by_id(res)["recall200_guard"]["status"] == g.INCONCLUSIVE
    assert not g.pools_identical(other[0], scores())


def test_pools_identical_ignores_scores_and_row_order():
    a = scores()
    b = a.with_columns((pl.col("score") * -1).alias("score")).sample(fraction=1.0, shuffle=True, seed=3)
    assert g.pools_identical(a, b) and not g.pools_identical(a, a.head(a.height - 1))


# ------------------------------------------------------------------------------------------------ cold start
def _cold_cand(effect=None, noise=None):
    cand = [a.copy() for a in CHAMP_AP]
    m = SEGS == "cold_start"
    for a in cand:
        if effect is not None:
            a[m] = effect
        if noise is not None:
            a[m] += centered(11, 0.0, noise, int(m.sum()))
    return cand


def test_confidently_worse_cold_start_blocks_the_gate():
    res = full_run(cand_ap=_cold_cand(effect=0.0))
    c = by_id(res)["segment_noninferiority:cold_start"]
    assert c["status"] == g.FAIL and c["blocking"] is True and c["descriptive"] is True
    assert res["decision"] == g.FAIL


def test_inconclusive_cold_start_does_not_independently_block():
    res = full_run(cand_ap=_cold_cand(noise=0.3))
    c = by_id(res)["segment_noninferiority:cold_start"]
    assert c["status"] == g.INCONCLUSIVE and c["blocking"] is False
    assert "segment_noninferiority:cold_start" in res["non_blocking_inconclusive"]
    blockers = [x["id"] for x in res["checks"] if x["blocking"] and x["status"] != g.PASS]
    assert "segment_noninferiority:cold_start" not in blockers  # whatever else blocks, it is not the cold start
    # and in isolation: the only non-passing check being a non-blocking inconclusive cold start leaves the decision PASS
    only_cold = [
        x if x["id"] == "segment_noninferiority:cold_start" else {**x, "status": g.PASS} for x in res["checks"]
    ]
    assert g.decide_paired(only_cold) == g.PASS


def test_cold_start_is_always_visible_in_the_report():
    for cand in (_cold_cand(effect=0.0), _cold_cand(noise=0.3), [a.copy() for a in CHAMP_AP]):
        res = full_run(cand_ap=cand)
        assert "segment_noninferiority:cold_start" in by_id(res) and "cold_start" in res["paired"]["segments"]
        assert "cold_start" in json.dumps(res, default=str)


def test_other_segments_keep_their_normal_blocking_behaviour_with_inconclusive_results():
    cand = [a.copy() for a in CHAMP_AP]
    m = SEGS == "lapsed"
    for a in cand:
        a[m] += centered(12, 0.0, 0.3, int(m.sum()))  # wide, mean unchanged: INCONCLUSIVE in a non-descriptive segment
    res = full_run(cand_ap=cand)
    c = by_id(res)["segment_noninferiority:lapsed"]
    assert c["status"] == g.INCONCLUSIVE and c["blocking"] is True and res["decision"] == g.INCONCLUSIVE


def test_segment_below_the_500_style_minimum_gets_no_verdict_and_blocks_if_not_descriptive():
    cfg = copy.deepcopy(CFG)
    cfg["paired"]["min_customers_per_segment"] = 450  # lapsed has 400 customers
    res = g.evaluate_paired_gate(None, None, cfg, cand=evidence("c", CHAMP_AP), champ=evidence("h", CHAMP_AP),
                                 expected_customers=IDS, today=TODAY)  # fmt: skip
    c = by_id(res)["segment_noninferiority:lapsed"]
    assert c["status"] == g.INCONCLUSIVE and "insufficient" in c["detail"] and c["blocking"] is True


# ------------------------------------------------------------------------------------------------ waivers
def full_run(waivers=None, **kw):
    snap = {"model": "m", "fold": "w01_validation", "lists_complete": 1.0, "map_12": 0.04, "map_12_ci": [0.03, 0.05],
            "recall_200": 0.2, "catalog_coverage": 0.5, "stale_slot_share": 0.0, "segments": {}, "n_customers": N,
            "best_baseline_map_12": 0.02}  # fmt: skip
    return run(kw.pop("cand_ap", [a.copy() for a in CHAMP_AP]), challenger=snap, champion=snap, waivers=waivers, **kw)


def waiver(**ch):
    w = {"id": "W1", "check": "overall_noninferiority", "candidate": "cand", "approver": "owner", "reason": "accepted",
         "decision": "waive", "expires": "2026-12-31"}  # fmt: skip
    return g.validate_waivers({"waivers": [{**w, **ch}]})


def inconclusive_candidate():
    return [a + centered(9, -0.0002, 0.05) for a in CHAMP_AP]


def test_without_waivers_the_pass_run_is_pass_and_decision_logic_is_four_state():
    assert full_run()["decision"] == g.PASS
    inc = full_run(cand_ap=inconclusive_candidate())
    assert by_id(inc)["overall_noninferiority"]["status"] in (g.INCONCLUSIVE, g.FAIL)


def test_waiver_marks_waived_keeps_the_measurement_and_is_logged():
    cand = inconclusive_candidate()
    plain = full_run(cand_ap=cand)
    st = by_id(plain)["overall_noninferiority"]["status"]
    assert st in (g.INCONCLUSIVE, g.FAIL)
    waived = full_run(cand_ap=cand, waivers=waiver())
    c = by_id(waived)["overall_noninferiority"]
    assert c["status"] == g.WAIVED and c["underlying_status"] == st
    assert c["detail"] == by_id(plain)["overall_noninferiority"]["detail"]  # the metric text is not rewritten
    assert waived["paired"]["overall"] == plain["paired"]["overall"]
    assert c["waiver"]["id"] == "W1" and waived["waivers"][0]["outcome"].startswith("applied")
    others = [x for x in waived["checks"] if x["blocking"] and x["id"] != "overall_noninferiority"]
    if all(x["status"] == g.PASS for x in others):
        assert waived["decision"] == g.WAIVED and waived["statistically_accepted"] and not waived["passed"]


def test_expired_wrong_candidate_unknown_unused_and_nonwaivable_waivers_do_nothing():
    cand = inconclusive_candidate()
    for ch, outcome in [({"expires": "2026-12-02"}, "expired"), ({"candidate": "other"}, "other candidate"),
                        ({"check": "nope"}, "unknown check"), ({"check": "population_alignment"}, "rejected"),
                        ({"check": "lists_complete:candidate"}, "rejected")]:  # fmt: skip
        r = full_run(cand_ap=cand, waivers=waiver(**ch))
        assert r["waivers"][0]["outcome"].split(":")[0] in outcome or outcome in r["waivers"][0]["outcome"]
        assert by_id(r)["overall_noninferiority"]["status"] != g.WAIVED


def test_a_waiver_cannot_override_non_waivable_failures():
    ap = rng_ap(5)
    cand = g.ModelEvidence("cand", [metrics(ap).head(N - 10)], [scores(IDS[:-10])])
    ws = g.validate_waivers({"waivers": [
        {"id": "W9", "check": "lists_complete:candidate", "candidate": "cand", "approver": "o", "reason": "r",
         "decision": "waive", "expires": "2026-12-31"}]})  # fmt: skip
    res = g.evaluate_paired_gate(None, None, CFG, cand=cand, champ=evidence("champ", [CHAMP_AP[0]]),
                                 expected_customers=IDS, waivers=ws, today=TODAY)  # fmt: skip
    assert by_id(res)["lists_complete:candidate"]["status"] == g.FAIL
    assert res["waivers"][0]["outcome"] == "rejected: this rule is not waivable" and res["decision"] == g.FAIL


@pytest.mark.parametrize("bad", [{"approver": ""}, {"reason": None}, {"decision": "approve"}, {"expires": None}])
def test_invalid_waiver_records_are_rejected(bad):
    w = {"id": "W1", "check": "overall_noninferiority", "candidate": "c", "approver": "o", "reason": "r",
         "decision": "waive", "expires": "2026-12-31", **bad}  # fmt: skip
    with pytest.raises(ValueError):
        g.validate_waivers({"waivers": [w]})


def test_duplicate_waiver_ids_are_rejected():
    w = {"id": "W1", "check": "overall_noninferiority", "candidate": "c", "approver": "o", "reason": "r",
         "decision": "waive", "expires": "2026-12-31"}  # fmt: skip
    with pytest.raises(ValueError):
        g.validate_waivers({"waivers": [w, w]})


def test_committed_waiver_file_is_valid_and_empty():
    assert g.validate_waivers(yaml.safe_load((ROOT / "configs" / "waivers.yaml").read_text())) == []


# ------------------------------------------------------------------------------------------------ no promotion
def test_no_automatic_promotion_and_champion_file_is_untouched():
    champ_file = ROOT / "configs" / "champion.json"
    before = champ_file.read_bytes()
    res = full_run()
    assert res["decision"] == g.PASS
    assert res["promotion"] == {"automatic": False, "performed": False, "note": res["promotion"]["note"]}
    assert champ_file.read_bytes() == before
    json.dumps(res, default=str)  # the result is serializable for the gate report


def test_inputs_are_not_modified_and_legacy_gate_is_unchanged():
    cfg_before = copy.deepcopy(CFG)
    ev = evidence("cand", CHAMP_AP)
    frames_before = [m.clone() for m in ev.metrics]
    g.evaluate_paired_gate(None, None, CFG, cand=ev, champ=evidence("champ", CHAMP_AP), expected_customers=IDS,
                           today=TODAY)  # fmt: skip
    assert cfg_before == CFG and all(a.equals(b) for a, b in zip(frames_before, ev.metrics, strict=True))
    champ = json.loads((ROOT / "configs" / "champion.json").read_text())
    assert g.evaluate_gate(champ, champ, CFG)["passed"]  # the legacy function still behaves as before
