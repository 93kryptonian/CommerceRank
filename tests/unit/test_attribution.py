"""P0-1 attribution infrastructure: artifact safety, fit guards, placebo, bootstrap, analysis.

Synthetic data only. No LightGBM model is trained or loaded from disk: training and model loading are replaced by stubs,
and the placebo/scoring tests use a fake model whose prediction is a feature column.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import polars as pl
import pytest

from commercerank.evaluation.protocol import ProtocolViolation, load_protocol
from commercerank.evaluation.stats import paired_bootstrap
from commercerank.ranking import attribution as at
from commercerank.ranking.dataset import STATIC_COLS
from commercerank.ranking.registry import load_registry

PLAN = {
    "params": {"n_estimators": 5, "n_jobs": 1, "seed": 42},
    "train": {"customer_pct": 20, "negative_pct": 15, "seed": 7},
}


# ------------------------------------------------------------------------------------------------ artifact safety
def put(name: str, text: str = "x"):
    def writer(d: Path):
        (d / name).write_text(text)

    return writer


def test_write_artifact_certifies_files_and_hashes(tmp_path):
    final = at.write_artifact(tmp_path, "models", "m1", put("model.txt", "abc"), {"seed": 42})
    assert at.artifact_status(final) == "complete"
    done = at.read_done(final)
    assert done["seed"] == 42 and done["complete"] is True
    assert (
        done["files"]["model.txt"]["sha256"] == at.sha256_file(final / "model.txt")
        and done["files"]["model.txt"]["size"] == 3
    )
    assert not list((tmp_path / ".staging").iterdir())  # staging was renamed into place


def test_done_marker_is_written_last_and_incomplete_runs_are_distinguishable(tmp_path):
    seen = {}

    def writer(d: Path):
        (d / "a.txt").write_text("1")
        seen["done_yet"] = (d / "DONE.json").exists()
        raise RuntimeError("crash mid-write")

    with pytest.raises(RuntimeError):
        at.write_artifact(tmp_path, "models", "m1", writer, {})
    assert seen["done_yet"] is False
    assert at.artifact_status(tmp_path / "models" / "m1") == "absent"  # nothing final
    stale = at.incomplete_runs(tmp_path)
    assert len(stale) == 1 and not (stale[0] / "DONE.json").exists()


def test_a_completed_artifact_is_never_replaced(tmp_path):
    final = at.write_artifact(tmp_path, "models", "m1", put("model.txt", "original"), {})
    with pytest.raises(at.ArtifactExists):
        at.write_artifact(tmp_path, "models", "m1", put("model.txt", "replacement"), {})
    assert (final / "model.txt").read_text() == "original" and at.artifact_status(final) == "complete"


def test_an_existing_directory_without_done_is_refused_not_overwritten(tmp_path):
    d = tmp_path / "models" / "m1"
    d.mkdir(parents=True)
    (d / "model.txt").write_text("precious")
    assert at.artifact_status(d) == "incomplete"
    with pytest.raises(at.ArtifactExists):
        at.write_artifact(tmp_path, "models", "m1", put("model.txt", "new"), {})
    assert (d / "model.txt").read_text() == "precious"


def test_tampering_is_detected_and_untrusted(tmp_path):
    final = at.write_artifact(tmp_path, "models", "m1", put("model.txt", "abc"), {})
    (final / "model.txt").write_text("abd")  # same size, different content
    assert at.artifact_status(final) == "corrupt"
    with pytest.raises(at.ArtifactError):
        at.read_done(final)
    with pytest.raises(at.ArtifactExists):  # a corrupt artifact is not silently rebuilt either
        at.write_artifact(tmp_path, "models", "m1", put("model.txt", "abc"), {})
    final2 = at.write_artifact(tmp_path, "models", "m2", put("a", "1"), {})
    (final2 / "extra.txt").write_text("surprise")
    assert at.artifact_status(final2) == "corrupt"


def test_rename_failure_leaves_no_final_artifact(tmp_path, monkeypatch):
    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "rename", boom)
    with pytest.raises(OSError):
        at.write_artifact(tmp_path, "models", "m1", put("model.txt"), {})
    assert at.artifact_status(tmp_path / "models" / "m1") == "absent"
    assert len(at.incomplete_runs(tmp_path)) == 1


def test_clean_staging_removes_only_leftovers_of_that_artifact(tmp_path):
    final = at.write_artifact(tmp_path, "models", "keep", put("model.txt"), {})
    for name in ("m1", "m2"):
        with pytest.raises(RuntimeError):
            at.write_artifact(tmp_path, "models", name, lambda d: (_ for _ in ()).throw(RuntimeError()), {})
    assert len(at.incomplete_runs(tmp_path)) == 2
    assert len(at.clean_staging(tmp_path, "models", "m1")) == 1
    assert [p.name.split("__")[1] for p in at.incomplete_runs(tmp_path)] == ["m2"]
    assert at.artifact_status(final) == "complete"


def test_output_root_is_separate_from_v1_and_v2_and_names_are_validated(tmp_path):
    root = at.experiment_root(tmp_path / "artifacts")
    assert root == tmp_path / "artifacts" / "experiments" / "p0_1_attribution"
    assert "ranker" not in root.parts
    assert at.all_run_names()[0] == "v1-full_s42" and len(at.all_run_names()) == 12
    with pytest.raises(ValueError):
        at.run_name("v1", 42)
    with pytest.raises(ValueError):
        at.run_name("none", 7)


def test_cli_has_no_force_option_and_runs_nothing_by_default():
    spec = importlib.util.spec_from_file_location(
        "run_p0_1", Path(__file__).parents[2] / "scripts" / "run_p0_1_attribution.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parser = mod.build_parser()
    flags = {
        o
        for sp in parser._subparsers._group_actions
        for c in sp.choices.values()
        for a in c._actions
        for o in a.option_strings
    }
    assert not {f for f in flags if "force" in f or "overwrite" in f or "parallel" in f or "jobs" in f}
    assert parser.parse_args(["train", "--variant", "none", "--seed", "42"]).command == "train"
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--variant", "v2", "--seed", "42"])
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--variant", "none", "--seed", "7"])


# ----------------------------------------------------------------------------------------------------- fit guards
class Calls:
    def __init__(self):
        self.loads, self.trained, self.saved = [], [], 0


def stub_training(monkeypatch, valid_customers=(0, 2, 4), fail_save=False):
    calls = Calls()

    def load_dataset(paths, features, label="label", population=None):
        calls.loads.append({"paths": paths, "population": population, "features": list(features)})
        idx = np.array(valid_customers if population == "selection" else [0, 1, 2], dtype=np.int32)
        return SimpleNamespace(y=np.zeros(len(idx)), groups=[1] * len(idx), customer_idx=idx)

    def train_ranker(train, valid, features, params):
        calls.trained.append(params)
        return SimpleNamespace(best_iteration=7)

    def save_model(model, d, meta):
        if fail_save:
            raise RuntimeError("crash while saving")
        (d / "model.txt").write_text("fake model")
        (d / "meta.json").write_text(json.dumps(meta, default=str))
        calls.saved += 1

    monkeypatch.setattr(at, "load_dataset", load_dataset)
    monkeypatch.setattr(at, "train_ranker", train_ranker)
    monkeypatch.setattr(at, "save_model", save_model)
    monkeypatch.setattr(at, "feature_importance", lambda m: [{"feature": "final_rank", "gain": 1.0}])
    return calls


def files(tmp_path: Path, folds=("w02_train", "w03_train")) -> list[Path]:
    return [tmp_path / "ranking" / f / "train.parquet" for f in folds]


def fit(tmp_path, variant="none", seed=43, **kw):
    return at.fit_variant(
        variant, seed, root=tmp_path / "root", train_files=kw.pop("train_files", files(tmp_path)),
        valid_path=tmp_path / "ranking" / "w01_validation" / "eval_sample.parquet", plan=PLAN, **kw,
    )  # fmt: skip


def test_fit_uses_selection_early_stopping_the_variant_features_and_the_seed(tmp_path, monkeypatch):
    calls = stub_training(monkeypatch)
    out = fit(tmp_path, "age-only", 44)
    reg = load_registry()
    assert [c["population"] for c in calls.loads] == [
        None,
        "selection",
    ]  # early stopping set is the selection population
    assert calls.loads[0]["features"] == calls.loads[1]["features"] == reg.variant_features("age-only")
    assert calls.trained[0].seed == 44 and calls.trained[0].n_jobs == 1
    done = at.read_done(out)
    assert out == tmp_path / "root" / "models" / "age-only_s44"
    assert done["n_features"] == 124 and done["snapshot_features"] == ["s_age", "s_age_missing"]
    assert (
        done["feature_hash"] and done["early_stopping_population"] == "selection" and done["protocol_version"] == "1.0"
    )
    assert done["peak_rss_mb"] > 0 and done["elapsed_seconds_fit"] >= 0 and "git" in done and done["seed"] == 44
    assert set(done["files"]) == {"model.txt", "meta.json", "importance.json"}


def test_a_completed_fit_is_not_repeated_or_replaced(tmp_path, monkeypatch):
    calls = stub_training(monkeypatch)
    out = fit(tmp_path)
    before = (out / "model.txt").read_text()
    n_loads = len(calls.loads)
    with pytest.raises(at.ArtifactExists):
        fit(tmp_path)
    assert len(calls.loads) == n_loads and (out / "model.txt").read_text() == before  # refused before any work


def test_a_crashed_fit_leaves_no_final_artifact_and_a_retry_completes(tmp_path, monkeypatch):
    stub_training(monkeypatch, fail_save=True)
    with pytest.raises(RuntimeError):
        fit(tmp_path)
    assert at.artifact_status(tmp_path / "root" / "models" / "none_s43") == "absent"
    assert len(at.incomplete_runs(tmp_path / "root")) == 1
    stub_training(monkeypatch)
    out = fit(tmp_path)
    assert at.artifact_status(out) == "complete" and len(at.read_done(out)["removed_stale_staging"]) == 1
    assert at.incomplete_runs(tmp_path / "root") == []


def test_reporting_customers_in_the_early_stopping_set_are_refused_before_training(tmp_path, monkeypatch):
    calls = stub_training(monkeypatch, valid_customers=(0, 2, 5))  # 5 is odd = reporting
    with pytest.raises(ProtocolViolation, match="reporting population"):
        fit(tmp_path)
    assert calls.trained == [] and at.artifact_status(tmp_path / "root" / "models" / "none_s43") == "absent"


def test_the_spent_test_week_and_non_training_folds_are_refused(tmp_path, monkeypatch):
    calls = stub_training(monkeypatch)
    for bad in ("w00_test", "w01_validation"):
        with pytest.raises(ProtocolViolation):
            fit(tmp_path, train_files=files(tmp_path, ("w02_train", bad)))
    assert calls.loads == [] and calls.trained == []


def test_fits_write_only_under_their_root(tmp_path, monkeypatch):
    stub_training(monkeypatch)
    fit(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"root"}  # no write beside the root (v1/v2 live elsewhere)


# ------------------------------------------------------------------------------------------------------ placebo
def snapshot_frame(n=40):
    idx = np.arange(1, 2 * n, 2)  # odd customer_idx; s_age encodes the customer so a donor can be identified
    snap = pl.DataFrame(
        {
            "customer_idx": idx,
            "s_age": idx,
            "s_age_missing": idx % 2,
            "s_club": idx % 4,
            "s_news": idx % 3,
            "s_fn": idx % 5,
            "s_active": idx % 7,
        }
    )
    segment = np.array(["active", "recent", "lapsed", "cold_start"])[(idx // 2) % 4]
    return snap, pl.DataFrame({"customer_idx": idx, "history_segment": segment})


def test_placebo_permutes_within_segments_jointly_and_reproducibly():
    snap, seg = snapshot_frame()
    snap0, seg0 = snap.clone(), seg.clone()
    t1, prov = at.build_placebo_table(snap, seg, seed=42)
    t2, prov2 = at.build_placebo_table(snap, seg, seed=42)
    t3, _ = at.build_placebo_table(snap, seg, seed=43)
    assert t1.equals(t2) and prov == prov2  # reproducible
    assert not t1.equals(t3)  # another seed gives another permutation
    assert snap.equals(snap0) and seg.equals(seg0)  # inputs untouched
    m = t1.join(seg, on="customer_idx")
    seg_of = dict(zip(seg["customer_idx"], seg["history_segment"], strict=True))
    for r in m.iter_rows(named=True):  # s_age encodes the donor: donor must be in the same segment
        assert seg_of[r["s_age"]] == r["history_segment"]
    for g, part in m.group_by("history_segment"):  # multiset of rows preserved within every segment
        orig = snap.join(seg.filter(pl.col("history_segment") == g[0]), on="customer_idx")
        assert sorted(part.select(STATIC_COLS).rows()) == sorted(orig.select(STATIC_COLS).rows())
    # the six columns move together (joint row), so within-row relations survive: s_club == s_age % 4 etc.
    assert (t1["s_club"] == t1["s_age"] % 4).all() and (t1["s_active"] == t1["s_age"] % 7).all()
    assert prov["customers_per_segment"] == {"active": 10, "cold_start": 10, "lapsed": 10, "recent": 10}
    assert prov["seed"] == 42 and prov["columns"] == STATIC_COLS and len(prov["mapping_sha256"]) == 64
    assert t1.height == snap.height and t1["customer_idx"].to_list() == sorted(snap["customer_idx"].to_list())


def test_placebo_rejects_missing_or_extra_segments_and_duplicate_customers():
    snap, seg = snapshot_frame()
    with pytest.raises(ValueError, match="history segment"):
        at.build_placebo_table(snap, seg.head(10), 1)
    with pytest.raises(ValueError, match="history segment"):
        at.build_placebo_table(snap.head(10), seg, 1)
    with pytest.raises(ValueError, match="one row per customer"):
        at.build_placebo_table(pl.concat([snap, snap.head(1)]), seg, 1)


def test_apply_placebo_changes_only_snapshot_columns_and_needs_full_coverage():
    snap, seg = snapshot_frame()
    table, _ = at.build_placebo_table(snap, seg, 5)
    df = snap.join(seg, on="customer_idx").with_columns(
        pl.lit(1.5).alias("c_x"), (pl.col("customer_idx") * 10).alias("article_idx")
    )
    out = at.apply_placebo(df, table)
    assert out.height == df.height and out["customer_idx"].to_list() == df["customer_idx"].to_list()
    assert out["c_x"].to_list() == df["c_x"].to_list() and out["article_idx"].to_list() == df["article_idx"].to_list()
    assert out["s_age"].to_list() != df["s_age"].to_list()
    with pytest.raises(ValueError, match="cover"):
        at.apply_placebo(df, table.head(5))


def write_eval(path: Path, n=20, rows=4, vary=False):
    cust = np.repeat(np.arange(n), rows)
    art = np.tile(np.arange(rows), n) + 100
    d = {"customer_idx": cust, "article_idx": art, "c_x": cust.astype(float)}
    for c in STATIC_COLS:
        d[c] = cust.copy()
    if vary:
        d["s_age"] = np.arange(len(cust))
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(d).write_parquet(path)
    return path


class FakeModel:
    best_iteration = 3

    def __init__(self, col):
        self.col = col

    def predict(self, X, num_iteration=None, num_threads=None):
        return X[:, self.col]


def fake_load(feats, col_name):
    return lambda d: (FakeModel(feats.index(col_name)), {})


def test_scoring_covers_the_reporting_population_only_and_the_placebo_changes_scores_not_rows(tmp_path, monkeypatch):
    eval_path = write_eval(tmp_path / "eval.parquet")
    protocol = load_protocol()
    feats = ["c_x", *STATIC_COLS]  # the placebo needs all six snapshot columns, as v1-full has
    monkeypatch.setattr(at, "load_model", fake_load(feats, "s_age"))
    base = at.score_reporting(tmp_path, eval_path, feats, protocol=protocol, chunk_customers=3)
    assert sorted(base["customer_idx"].unique().to_list()) == list(range(1, 20, 2))  # odd customers only
    assert base.height == 10 * 4 and base.columns == ["customer_idx", "article_idx", "score"]
    assert (base["score"].cast(pl.Float64) == base["customer_idx"].cast(pl.Float64)).all()  # s_age = customer_idx
    cust = np.arange(1, 20, 2)
    seg = pl.DataFrame({"customer_idx": cust, "history_segment": np.where(cust < 10, "a", "b")})
    snap = pl.read_parquet(eval_path).unique(subset="customer_idx").filter(pl.col("customer_idx") % 2 == 1)
    snap = snap.select("customer_idx", *STATIC_COLS).sort("customer_idx")
    table, _ = at.build_placebo_table(snap, seg, 42)
    pl_scores = at.score_reporting(
        tmp_path, eval_path, feats, protocol=protocol, transform=lambda df: at.apply_placebo(df, table)
    )
    assert pl_scores["customer_idx"].to_list() == base["customer_idx"].to_list()  # same rows, same order
    assert pl_scores["article_idx"].to_list() == base["article_idx"].to_list()
    assert pl_scores["score"].to_list() != base["score"].to_list()
    assert at.row_key_digest(
        pl_scores["customer_idx"].to_numpy(), pl_scores["article_idx"].to_numpy()
    ) == at.row_key_digest(base["customer_idx"].to_numpy(), base["article_idx"].to_numpy())
    got = dict(zip(pl_scores["customer_idx"].to_list(), pl_scores["score"].to_list(), strict=True))
    seg_of = dict(zip(seg["customer_idx"].to_list(), seg["history_segment"].to_list(), strict=True))
    assert all(seg_of[int(v)] == seg_of[c] for c, v in got.items())  # permuted value comes from the same segment


def test_placebo_inputs_reject_snapshot_values_that_vary_within_a_customer(tmp_path):
    ok = write_eval(tmp_path / "ok.parquet")
    tgt = tmp_path / "t.parquet"
    pl.DataFrame({"customer_idx": np.arange(20), "history_segment": ["a"] * 20}).write_parquet(tgt)
    snap, seg = at.load_placebo_inputs(ok, tgt, load_protocol())
    assert snap.height == seg.height == 10 and (snap["customer_idx"] % 2 == 1).all()
    with pytest.raises(ValueError, match="vary across rows"):
        at.load_placebo_inputs(write_eval(tmp_path / "bad.parquet", vary=True), tgt, load_protocol())


# ------------------------------------------------------------------------------------------------------ metrics
def make_con(customers=(1, 3)):
    c = duckdb.connect()
    c.execute("CREATE TABLE fold_targets(customer_idx INT, n_target_articles INT, history_segment VARCHAR)")
    c.executemany("INSERT INTO fold_targets VALUES (?, 1, 'active')", [(x,) for x in customers])
    c.execute("CREATE TABLE fold_labels(customer_idx INT, article_idx INT)")
    c.executemany("INSERT INTO fold_labels VALUES (?, ?)", [(x, 10) for x in customers])
    return c


def test_customer_metrics_requires_exactly_the_evaluation_population():
    scores = pl.DataFrame(
        {"customer_idx": [1, 1, 3, 3], "article_idx": [10, 11, 11, 10], "score": [2.0, 1.0, 2.0, 1.0]}
    )
    m = at.customer_metrics(make_con(), scores)
    assert m["customer_idx"].to_list() == [1, 3] and m["ap"].to_list() == [1.0, 0.5]
    with pytest.raises(ValueError, match="evaluation population"):
        at.customer_metrics(make_con((1, 3, 5)), scores)


def stub_model_artifact(root: Path, variant: str, seed: int):
    reg = load_registry()
    feats = reg.variant_features(variant)

    def writer(d):
        (d / "model.txt").write_text("fake")
        (d / "meta.json").write_text("{}")

    meta = {"variant": variant, "seed": seed, "features": feats}
    return at.write_artifact(root, "models", at.run_name(variant, seed), writer, meta)


def test_score_and_measure_writes_certified_scores_and_metrics_and_reuses_them(tmp_path, monkeypatch):
    root = tmp_path / "root"
    reg = load_registry()
    feats = reg.variant_features("none")
    stub_model_artifact(root, "none", 42)
    cust = np.repeat(np.arange(20), 3)
    d = {"customer_idx": cust, "article_idx": np.tile([10, 11, 12], 20)}
    for f in feats:
        d[f] = np.zeros(len(cust))
    d["final_rank"] = np.tile([3.0, 2.0, 1.0], 20)  # model predicts final_rank: article 10 is best
    eval_path = tmp_path / "eval.parquet"
    pl.DataFrame(d).write_parquet(eval_path)
    monkeypatch.setattr(at, "load_model", fake_load(feats, "final_rank"))
    reporting = list(range(1, 20, 2))
    kw = dict(
        root=root, model_name="none_s42", variant="none", eval_path=eval_path, con=make_con(reporting), registry=reg
    )
    s1 = at.score_and_measure("none_s42", **kw)
    assert s1 == {"scores": "written", "metrics": "written"}
    sdone = at.read_done(root / "scores" / "none_s42")
    assert (
        sdone["population"] == "reporting"
        and sdone["customers"] == 10
        and sdone["rows"] == 30
        and sdone["placebo"] is None
    )
    assert at.read_done(root / "metrics" / "none_s42")["map_12"] == 1.0
    hashes = {p: at.sha256_file(root / "scores" / "none_s42" / "scores.parquet") for p in ("a",)}
    kw["con"] = make_con(reporting)
    s2 = at.score_and_measure("none_s42", **kw)
    assert s2 == {"scores": "reused (verified)", "metrics": "reused (verified)"}
    assert at.sha256_file(root / "scores" / "none_s42" / "scores.parquet") == hashes["a"]  # not rewritten


def test_the_placebo_applies_to_v1_full_only_and_needs_a_complete_model(tmp_path):
    root = tmp_path / "root"
    stub_model_artifact(root, "none", 42)
    with pytest.raises(ValueError, match="v1-full"):
        at.score_and_measure("placebo_s42", root=root, model_name="none_s42", variant="none", eval_path=tmp_path / "e",
                             con=make_con(), placebo_seed=42, targets_path=tmp_path / "t")  # fmt: skip
    with pytest.raises(at.ArtifactError):  # model missing / not complete
        at.score_and_measure(
            "x", root=root, model_name="age-only_s42", variant="age-only", eval_path=tmp_path / "e", con=make_con()
        )


# --------------------------------------------------------------------------------------------------- statistics
def test_bootstrap_means_matches_the_existing_paired_bootstrap_and_is_chunk_invariant():
    rng = np.random.default_rng(1)
    a, b = rng.random(300), rng.random(300)
    ref = paired_bootstrap(a, b, n_boot=1000, seed=0)
    means = at.bootstrap_means({"d": a - b}, 1000, seed=0)["d"]
    lo, hi, _ = at.interval(means)
    assert lo == pytest.approx(ref["ci_low"], abs=1e-12) and hi == pytest.approx(ref["ci_high"], abs=1e-12)
    x = at.bootstrap_means({"d": a - b}, 1000, seed=0, chunk=37)["d"]
    assert np.array_equal(x, means) and np.array_equal(means, at.bootstrap_means({"d": a - b}, 1000, seed=0)["d"])
    two = at.bootstrap_means({"d": a - b, "e": b - a}, 1000, seed=0)  # shared resample indices
    assert np.allclose(two["d"], -two["e"])
    with pytest.raises(ValueError):
        at.bootstrap_means({"d": a, "e": b[:10]}, 10)


def test_equivalence_classification_follows_the_approved_interval():
    m = 0.0005
    assert at.classify_equivalence(-0.0003, 0.0004, m) == "practically_negligible"
    assert at.classify_equivalence(-0.0012, -0.0007, m) == "potentially_practically_meaningful"
    assert at.classify_equivalence(0.0006, 0.0011, m) == "potentially_practically_meaningful"
    assert at.classify_equivalence(-0.0007, 0.0001, m) == "inconclusive"  # overlaps the boundary
    assert at.classify_equivalence(-0.0005, 0.0005, m) == "practically_negligible"  # boundary values are inside
    assert at.MARGIN == 0.0005


def test_decide_keeps_significance_separate_from_practical_significance():
    rng = np.random.default_rng(3)
    tiny = rng.normal(0.00005, 0.002, 4000)  # mean tiny, CI narrow vs margin? sd/sqrt(n) = 3e-5
    r = at.decide(tiny, 400, 800)
    assert r["practical"] == "practically_negligible" and r["rerun_performed"] is False and r["resamples"] == 400
    big = rng.normal(-0.01, 0.002, 4000)
    r = at.decide(big, 400, 800)
    assert r["practical"] == "potentially_practically_meaningful" and r["excludes_zero"] is True
    wide = rng.normal(0.0, 0.05, 400)
    assert at.decide(wide, 400, 800)["practical"] == "inconclusive"


def test_a_persistent_borderline_is_rerun_once_and_never_a_pass(monkeypatch):
    delta = np.random.default_rng(4).normal(0.0, 0.002, 2000)
    monkeypatch.setattr(at, "near_threshold", lambda *a, **k: True)
    r = at.decide(delta, 200, 600)
    assert r["practical"] == "BORDERLINE" and r["rerun_performed"] is True and r["resamples"] == 600
    assert r["practical"] not in ("practically_negligible", "potentially_practically_meaningful")


def test_near_threshold_uses_three_monte_carlo_errors():
    sd = 0.0002
    tol = 3 * at.mc_error_of_bound(sd, 10_000)
    assert at.mc_error_of_bound(sd, 100_000) < at.mc_error_of_bound(sd, 10_000)
    assert at.near_threshold(-0.0005 + tol / 2, 0.0001, sd, 10_000)
    assert not at.near_threshold(-0.0005 + tol * 3, 0.0001, sd, 10_000)


# ----------------------------------------------------------------------------------------------------- analysis
def build_synthetic_experiment(root: Path, n=90, digest_override: dict[str, str] | None = None):
    rng = np.random.default_rng(0)
    seg = np.array(["active", "recent", "lapsed"])[np.arange(n) % 3]
    base = rng.random(n) * 0.05
    effects = {"v1-full": 0.0, "age-only": 0.0, "no-age": -0.01, "none": -0.011, "placebo": -0.009}
    for v in at.VARIANT_ORDER:
        for s in at.SEEDS:
            name = at.placebo_name(s) if v == "placebo" else at.run_name(v, s)
            ap = np.clip(base + effects[v] + rng.normal(0, 0.003, n), 0, 1)
            frame = pl.DataFrame({"customer_idx": np.arange(n) * 2 + 1, "history_segment": seg, "ap": ap})
            at.write_artifact(root, "metrics", name, lambda d, f=frame: f.write_parquet(d / "metrics.parquet"), {})
            dg = (digest_override or {}).get(name, "rowkeys")
            at.write_artifact(
                root, "scores", name, put("scores.parquet"), {"row_key_digest": dg, "population_digest": "pop"}
            )


def test_analysis_builds_the_attribution_table_from_certified_artifacts_and_never_overwrites(tmp_path):
    root = tmp_path / "root"
    build_synthetic_experiment(root)
    out = at.run_analysis(root, n_boot=300, rerun=600)
    assert at.artifact_status(out) == "complete"
    res = json.loads((out / "attribution.json").read_text())
    assert res["customers"] == 90 and res["customers_per_segment"] == {"active": 30, "lapsed": 30, "recent": 30}
    assert res["practical_margin"] == 0.0005 and res["protocol_version"] == "1.0"
    assert res["variants"]["v1-full"]["features"] == 128 and res["variants"]["none"]["features"] == 122
    assert len(res["variants"]["no-age"]["map_12_per_seed"]) == 3 and "sd" in res["variants"]["no-age"]["map_12_spread"]
    c = res["comparisons"]["no-age|mean"]
    assert c["mean_diff"] < -0.005 and c["primary"]["practical"] == "potentially_practically_meaningful"
    assert res["comparisons"]["age-only|mean"]["primary"]["practical"] in (
        "practically_negligible",
        "inconclusive",
        "BORDERLINE",
    )
    assert {f"no-age|s{s}" for s in (42, 43, 44)} <= set(res["comparisons"])
    seg = res["segments"]["active"]
    assert seg["customers"] == 30 and {"ci_low", "ci_high", "delta_seed_spread"} <= set(seg["variants"]["none"])
    assert "primary" not in seg["variants"]["none"]  # the equivalence interval is not turned into a segment rule
    text = (out / "attribution.md").read_text()
    assert "NOT an untouched holdout" in text and "held-out" not in text.lower() and "proved nor excluded" in text
    with pytest.raises(at.ArtifactExists):
        at.run_analysis(root, n_boot=300, rerun=600)


def test_analysis_refuses_mismatched_scored_rows_and_missing_artifacts(tmp_path):
    bad = tmp_path / "bad"
    build_synthetic_experiment(bad, digest_override={"none_s43": "different-rows"})
    with pytest.raises(at.ArtifactError, match="differ"):
        at.run_analysis(bad, n_boot=100, rerun=200)
    assert at.artifact_status(at.artifact_dir(bad, "analysis", "attribution")) == "absent"
    empty = tmp_path / "empty"
    with pytest.raises(at.ArtifactError):
        at.run_analysis(empty, n_boot=100, rerun=200)
