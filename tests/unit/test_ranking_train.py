from __future__ import annotations

import duckdb
import numpy as np
import polars as pl
import pytest

from commercerank.ranking.train import (
    RankerParams,
    group_sizes,
    load_dataset,
    load_model,
    predict_parquet,
    ranked_metrics,
    save_model,
    train_ranker,
)

FEATURES = ["signal", "noise", "p_product_type_no"]
SMALL = RankerParams(
    n_estimators=60, learning_rate=0.1, num_leaves=15, min_child_samples=10, n_jobs=1, early_stopping_rounds=20
)


def make_file(path, n_customers: int = 400, per: int = 20, seed: int = 0, id0: int = 0):
    """Relevance depends on `signal` (plus noise); one relevant candidate in ~6 per customer."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_customers):
        signal = rng.normal(size=per)
        label = ((signal + rng.normal(0, 0.7, per)) > 1.2).astype(int)
        for a in range(per):
            rows.append(
                (
                    id0 + c,
                    a,
                    float(signal[a]),
                    float(rng.normal()),
                    float(rng.integers(0, 5)) if rng.random() > 0.1 else None,
                    int(label[a]),
                    int(label[a]),
                )
            )
    pl.DataFrame(
        rows, schema=["customer_idx", "article_idx", *FEATURES, "label", "label_qty"], orient="row"
    ).write_parquet(path)
    return path


def test_group_sizes_and_validation():
    assert group_sizes(np.array([5, 5, 5, 2, 2, 9])) == [3, 2, 1]
    assert group_sizes(np.array([], dtype=int)) == []
    with pytest.raises(ValueError):
        group_sizes(np.array([1, 1, 2, 1]))  # customer 1 appears in two separate runs


def test_load_dataset_concatenates_files_and_keeps_group_alignment(tmp_path):
    a, b = (
        make_file(tmp_path / "a.parquet", 30, seed=1),
        make_file(tmp_path / "b.parquet", 20, seed=2),
    )  # same customer ids in both
    ds = load_dataset([a, b], FEATURES)
    assert (
        ds.X.shape == (50 * 20, 3) and ds.X.dtype == np.float32 and sum(ds.groups) == len(ds.y) and len(ds.groups) == 50
    )
    assert np.isnan(ds.X[:, 2]).any()  # nulls become NaN
    graded = load_dataset([a], FEATURES, label="label_graded")
    assert set(np.unique(graded.y)) <= {0, 1}  # toy data has no quantities above 1
    with pytest.raises(ValueError):
        load_dataset([a], FEATURES, label="oops")


def test_model_learns_the_signal_and_beats_random_ordering(tmp_path):
    tr, va = make_file(tmp_path / "tr.parquet", 400, seed=1), make_file(tmp_path / "va.parquet", 200, seed=2)
    train, valid = load_dataset([tr], FEATURES), load_dataset([va], FEATURES, population="selection")
    model = train_ranker(train, valid, FEATURES, SMALL, log_every=1000)
    imp = dict(zip(model.feature_name(), model.feature_importance("gain"), strict=True))
    assert (
        imp["signal"] > 3 * imp["noise"]
    )  # boosted trees always spend some splits on noise; the signal must clearly dominate

    con = duckdb.connect()
    labels = pl.read_parquet(va).filter(pl.col("label") == 1)
    con.register("_l", labels.select("customer_idx", "article_idx", pl.col("label_qty").alias("quantity")).to_arrow())
    con.execute("CREATE TABLE fold_labels AS SELECT * FROM _l")
    con.execute(
        "CREATE TABLE fold_targets AS SELECT customer_idx, count(*) AS n_target_articles, 'active' AS history_segment FROM fold_labels GROUP BY 1"
    )
    scores = predict_parquet(model, va, FEATURES, chunk_customers=37)
    assert len(scores) == 200 * 20
    rng = np.random.default_rng(0)
    random_scores = scores.with_columns(pl.Series("score", rng.random(len(scores)), dtype=pl.Float32))
    model_map = ranked_metrics(con, scores, (5,))[5]["map"]
    random_map = ranked_metrics(con, random_scores, (5,))[5]["map"]
    assert model_map > 2 * random_map and model_map > 0.5


def test_chunked_prediction_equals_one_shot_and_survives_save_load(tmp_path):
    tr, va = make_file(tmp_path / "tr.parquet", 200, seed=3), make_file(tmp_path / "va.parquet", 60, seed=4)
    model = train_ranker(
        load_dataset([tr], FEATURES),
        load_dataset([va], FEATURES, population="selection"),
        FEATURES,
        SMALL,
        log_every=1000,
    )
    chunked = predict_parquet(model, va, FEATURES, chunk_customers=7).sort("customer_idx", "article_idx")
    whole = predict_parquet(model, va, FEATURES, chunk_customers=10_000).sort("customer_idx", "article_idx")
    assert chunked["score"].to_list() == whole["score"].to_list()
    save_model(model, tmp_path / "m", {"features": FEATURES})
    loaded, meta = load_model(tmp_path / "m")
    reloaded = predict_parquet(loaded, va, FEATURES).sort("customer_idx", "article_idx")
    assert meta["features"] == FEATURES
    assert np.allclose(reloaded["score"].to_numpy(), whole["score"].to_numpy(), atol=1e-6)


def test_training_is_deterministic_for_a_seed(tmp_path):
    tr, va = make_file(tmp_path / "tr.parquet", 150, seed=5), make_file(tmp_path / "va.parquet", 50, seed=6)
    scores = []
    for _ in range(2):
        model = train_ranker(
            load_dataset([tr], FEATURES),
            load_dataset([va], FEATURES, population="selection"),
            FEATURES,
            SMALL,
            log_every=1000,
        )
        scores.append(predict_parquet(model, va, FEATURES).sort("customer_idx", "article_idx")["score"].to_list())
    assert scores[0] == scores[1]
