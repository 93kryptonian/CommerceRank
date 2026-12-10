"""End-to-end wiring of ``scripts/evaluate_gate.py --paired`` on synthetic artifacts in a temp directory.

No real P0-1 artifact root, no real data, no model: argument parsing, artifact loading and verification, variant
selection, customer alignment, decision serialization, exit codes, report generation and the absence of promotion.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from commercerank.evaluation.protocol import load_protocol
from commercerank.ranking import attribution as at

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("evaluate_gate_script", ROOT / "scripts" / "evaluate_gate.py")
script = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
spec.loader.exec_module(script)  # type: ignore[union-attr]

N, CAND = 1200, 20
IDS = np.arange(N) * 2 + 1  # odd = reporting population of protocol 1.0
SEGS = np.array(["active"] * 600 + ["lapsed"] * 400 + ["cold_start"] * 200)
PROTOCOL = load_protocol()
DIGEST = at.reporting_customers_digest(PROTOCOL, IDS)


def _ap(seed: int, mean: float = 0.05) -> np.ndarray:
    return np.clip(np.random.default_rng(seed).normal(mean, 0.05, N), 0, 1)


def _scores(ids: np.ndarray = IDS) -> pl.DataFrame:
    c = np.repeat(ids, CAND)
    art = (np.tile(np.arange(CAND), ids.size) + (c % 50)) % 5000
    return pl.DataFrame({"customer_idx": c, "article_idx": art, "score": np.tile(np.arange(CAND, 0, -1.0), ids.size)})


def _write(root: Path, variant: str, ap_by_seed: dict[int, np.ndarray], *, ids=IDS, digest=DIGEST, segs=SEGS):
    for seed, ap in ap_by_seed.items():
        name = at.run_name(variant, seed)
        sc = _scores(ids)
        at.write_artifact(root, "scores", name, lambda d, sc=sc: sc.write_parquet(d / "scores.parquet"),
                          {"population_digest": digest, "variant": variant, "seed": seed})  # fmt: skip
        m = pl.DataFrame({"customer_idx": ids, "history_segment": segs[: ids.size], "ap": ap[: ids.size]})
        at.write_artifact(root, "metrics", name, lambda d, m=m: m.write_parquet(d / "metrics.parquet"), {})


def _snapshot_dict(n: int = N) -> dict:
    return {"model": "LambdaMART", "fold": "w01_validation", "map_12": 0.04, "map_12_ci": [0.03, 0.05],
            "recall_200": 0.2, "lists_complete": 1.0, "catalog_coverage": 0.5, "stale_slot_share": 0.0,
            "segments": {}, "best_baseline_map_12": 0.02, "n_customers": n}  # fmt: skip


def _champion_file(path: Path, n: int = N) -> Path:
    """The champion file is a snapshot (the format of configs/champion.json)."""
    path.write_text(json.dumps(_snapshot_dict(n)))
    return path


def _challenger_report(path: Path, n: int = N) -> Path:
    """The challenger is a full evaluation report (the format of reports/*/ranking_evaluation.json)."""
    s = _snapshot_dict(n)
    rep = {"fold": s["fold"],
           "summary": {"LambdaMART": {k: s[k] for k in ("map_12", "map_12_ci", "recall_200", "lists_complete")}
                       | {"n_customers": n}, "popularity": {"map_12": s["best_baseline_map_12"]}},
           "exposure": {"LambdaMART": {"catalog_coverage": 0.5, "stale_slot_share": 0.0}},
           "segments": {"LambdaMART": {}}}  # fmt: skip
    path.write_text(json.dumps(rep))
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = yaml.safe_load((ROOT / "configs" / "gate.yaml").read_text())
    cfg["paired"] |= {"n_boot": 300, "rerun_boot": 900, "min_customers_per_comparison": 300,
                      "min_customers_per_segment": 150, "expected_candidates": CAND}  # fmt: skip
    cfg_path = tmp_path / "gate.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    root = tmp_path / "exp"
    base = {s: _ap(s) for s in at.SEEDS}
    _write(root, "v1-full", base)
    _write(root, "none", {s: a.copy() for s, a in base.items()})
    targets = tmp_path / "target_customers.parquet"
    pl.DataFrame({"customer_idx": np.arange(2 * N)}).write_parquet(targets)  # even and odd customers
    snap = _challenger_report(tmp_path / "challenger_report.json")
    champ = _champion_file(tmp_path / "champion_snapshot.json")
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(script, "PROJECT_ROOT", tmp_path)
    return {
        "tmp": tmp_path,
        "root": root,
        "cfg": cfg_path,
        "targets": targets,
        "snap": snap,
        "champ": champ,
        "base": base,
    }


def argv(env, *extra, snapshots=True, out=None):
    a = [
        "--paired", "--experiment-root", str(env["root"]), "--targets", str(env["targets"]),
        "--config", str(env["cfg"]), "--waivers", str(env["tmp"] / "none.yaml"),
        "--output", str(out or env["tmp"] / "out.json"), "--today", "2026-12-03",
    ]  # fmt: skip
    if snapshots:
        a += ["--challenger", str(env["snap"]), "--champion-report", str(env["champ"])]
    return a + list(extra)


def load(env, out=None):
    return json.loads((out or env["tmp"] / "out.json").read_text())


def test_pass_exit_zero_writes_a_serializable_report_and_never_promotes(env, capsys):
    guard = {p: p.read_bytes() for p in (ROOT / "configs" / "champion.json", ROOT / "reports" / "gate_report.json")}
    champ_before = env["champ"].read_bytes()
    assert script.main(argv(env)) == 0
    res = load(env)
    assert res["mode"] == "paired" and res["decision"] == "PASS" and res["statistically_accepted"] is True
    assert res["candidate"] == "none" and res["champion"] == "v1-full"
    assert res["promotion"]["automatic"] is False and res["promotion"]["performed"] is False
    assert {"checks", "waivers", "paired", "completeness", "coverage", "parameters"} <= set(res)
    assert all({"id", "status", "detail", "blocking", "waivable"} <= set(c) for c in res["checks"])
    assert "DECISION: PASS" in capsys.readouterr().out
    assert env["champ"].read_bytes() == champ_before  # the champion snapshot given on the command line is untouched
    assert all(p.read_bytes() == b for p, b in guard.items())  # repository champion and legacy report untouched


def test_challenger_may_be_a_ready_snapshot_with_the_same_decision(env):
    assert script.main(argv(env)) == 0
    from_report = load(env)
    snap_file = env["tmp"] / "challenger_snapshot.json"
    snap_file.write_text(env["champ"].read_text())  # snapshot format (the fixtures describe the same numbers)
    a = argv(env, out=env["tmp"] / "out_snap.json")
    a[a.index("--challenger") + 1] = str(snap_file)
    assert script.main(a) == 0
    from_snapshot = load(env, env["tmp"] / "out_snap.json")
    assert from_snapshot["decision"] == from_report["decision"] == "PASS"
    assert [c["status"] for c in from_snapshot["checks"]] == [c["status"] for c in from_report["checks"]]


def test_default_output_is_the_paired_report_never_the_legacy_one(env):
    a = [x for x in argv(env) if x not in ("--output", str(env["tmp"] / "out.json"))]
    assert script.main(a) == 0
    assert (env["tmp"] / "reports" / "gate_report_paired.json").exists()
    assert not (env["tmp"] / "reports" / "gate_report.json").exists()


def test_fail_exit_one_when_a_large_segment_is_confidently_worse(env):
    worse = {s: a.copy() for s, a in env["base"].items()}
    for a in worse.values():
        a[SEGS == "lapsed"] = np.clip(a[SEGS == "lapsed"] - 0.04, 0, 1)
    shutil_root = env["tmp"] / "exp2"
    _write(shutil_root, "v1-full", env["base"])
    _write(shutil_root, "none", worse)
    env["root"] = shutil_root
    assert script.main(argv(env)) == 1
    res = load(env)
    assert res["decision"] == "FAIL"
    assert next(c for c in res["checks"] if c["id"] == "segment_noninferiority:lapsed")["status"] == "FAIL"


def test_inconclusive_exit_two_is_never_a_pass(env):
    assert script.main(argv(env, snapshots=False)) == 2  # report snapshots missing: metric rules are INCONCLUSIVE
    res = load(env)
    assert res["decision"] == "INCONCLUSIVE" and res["statistically_accepted"] is False and res["passed"] is False


def test_variant_selection_and_unknown_variant(env):
    _write(env["root"], "age-only", {s: a.copy() for s, a in env["base"].items()})
    assert script.main(argv(env, "--candidate-variant", "age-only")) == 0
    assert load(env)["candidate"] == "age-only"
    with pytest.raises(at.ArtifactError):  # artifacts of this variant do not exist: refuse, never fall back
        script.main(argv(env, "--candidate-variant", "no-age"))


def test_population_digest_of_the_artifacts_must_match_the_registered_population(env):
    root = env["tmp"] / "exp_bad"
    _write(root, "v1-full", env["base"])
    _write(root, "none", env["base"], digest="0000000000000000")
    env["root"] = root
    with pytest.raises(SystemExit, match="population digest"):
        script.main(argv(env))


def test_alignment_failure_is_a_fail_with_exit_one(env):
    root = env["tmp"] / "exp_short"
    _write(root, "v1-full", env["base"])
    short = {s: a.copy() for s, a in env["base"].items()}
    # the artifact claims the full population but its metrics and lists lack 10 customers (tampered or incomplete)
    for seed, ap in short.items():
        name = at.run_name("none", seed)
        sc = _scores(IDS[:-10])
        at.write_artifact(root, "scores", name, lambda d, sc=sc: sc.write_parquet(d / "scores.parquet"),
                          {"population_digest": DIGEST}, )  # fmt: skip
        m = pl.DataFrame({"customer_idx": IDS[:-10], "history_segment": SEGS[:-10], "ap": ap[:-10]})
        at.write_artifact(root, "metrics", name, lambda d, m=m: m.write_parquet(d / "metrics.parquet"), {})
    env["root"] = root
    assert script.main(argv(env)) == 1
    c = {x["id"]: x for x in load(env)["checks"]}
    assert c["population_alignment"]["status"] == "FAIL" and c["lists_complete:candidate"]["status"] == "FAIL"
    assert "overall_noninferiority" not in c


def test_a_corrupted_artifact_is_refused(env):
    f = env["root"] / "metrics" / at.run_name("none", 43) / "metrics.parquet"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(at.ArtifactError):
        script.main(argv(env))


def test_waiver_file_is_applied_and_reported_but_never_rewrites_the_measurement(env):
    noisy = {s: a + np.random.default_rng(s).normal(0, 0.05, N) for s, a in env["base"].items()}
    root = env["tmp"] / "exp_noisy"
    _write(root, "v1-full", env["base"])
    _write(root, "none", noisy)
    env["root"] = root
    assert script.main(argv(env)) == 2  # noisy candidate: INCONCLUSIVE without waivers
    plain = load(env)
    base_w = {"candidate": "none", "approver": "synthetic-test", "reason": "test fixture", "decision": "waive",
              "expires": "2026-12-31"}  # fmt: skip
    w = [{**base_w, "id": "W1", "check": "overall_noninferiority"},
         {**base_w, "id": "W2", "check": "segment_noninferiority:lapsed"}]  # fmt: skip
    wf = env["tmp"] / "waivers.yaml"
    wf.write_text(yaml.safe_dump({"waivers": w}))
    a = argv(env)
    a[a.index("--waivers") + 1] = str(wf)
    assert script.main(a) == 0
    res = load(env)
    assert res["decision"] == "WAIVED" and res["statistically_accepted"] is True and res["passed"] is False
    assert res["paired"]["overall"] == plain["paired"]["overall"]
    assert [x["outcome"] for x in res["waivers"]] == ["applied to INCONCLUSIVE", "unused: the check passed"]
    assert res["promotion"]["performed"] is False


def test_write_champion_cannot_be_combined_with_paired(env):
    with pytest.raises(SystemExit):
        script.main(argv(env, "--write-champion"))


@pytest.mark.data  # reads the local pipeline output reports/ranking_evaluation.json (not published)
def test_legacy_mode_is_untouched_by_the_paired_options(tmp_path, capsys):
    out = tmp_path / "legacy.json"
    assert script.main(["--output", str(out)]) == 0
    assert json.loads(out.read_text())["passed"] is True
    assert "legacy mode" in capsys.readouterr().err
