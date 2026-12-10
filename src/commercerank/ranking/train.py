"""LightGBM LambdaMART ranker: loading, training, chunked prediction and evaluation.

Group = customer within a fold (a customer appearing in several folds forms one group per fold). Rows of every dataset
file are ordered by customer, which LightGBM needs for its ``group`` array; ``group_sizes`` verifies this.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from commercerank.evaluation.protocol import Population, load_protocol
from commercerank.ranking.dataset import CATEGORICAL


@dataclass(frozen=True)
class RankerParams:
    n_estimators: int = 1000
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 100
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    lambdarank_truncation_level: int = 20
    eval_at: int = 12
    early_stopping_rounds: int = 50
    seed: int = 42
    n_jobs: int = 8
    label: str = "label"  # "label" (bought or not) or "label_graded" (min(quantity, 3), see load_dataset)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Dataset:
    X: np.ndarray  # float32 [rows, features]
    y: np.ndarray  # int8 [rows]
    groups: list[int]  # rows per group, in order
    customer_idx: np.ndarray  # int32 [rows]
    article_idx: np.ndarray  # int32 [rows]
    population: Population | None = None  # evaluation-protocol population the rows were restricted to, if any


def group_sizes(customer_idx: np.ndarray) -> list[int]:
    """Run lengths of consecutive equal customer ids. Raises if a customer appears in two separate runs."""
    if len(customer_idx) == 0:
        return []
    change = np.flatnonzero(np.diff(customer_idx) != 0) + 1
    bounds = np.concatenate([[0], change, [len(customer_idx)]])
    if len(np.unique(customer_idx)) != len(bounds) - 1:
        raise ValueError("rows are not grouped by customer")
    return np.diff(bounds).tolist()


def _label_expr(label: str) -> pl.Expr:
    if label == "label":
        return pl.col("label").cast(pl.Int8)
    if label == "label_graded":  # graded relevance from the target-window quantity: 0, 1, 2, 3+ items
        return pl.col("label_qty").clip(0, 3).cast(pl.Int8) * pl.col("label").cast(pl.Int8)
    raise ValueError(label)


def load_dataset(
    paths: list[Path], features: list[str], label: str = "label", population: Population | None = None
) -> Dataset:
    """Read ranking Parquet files (each ordered by customer) into one in-memory training/evaluation set.

    ``population`` ("selection" or "reporting") keeps only the customers of that evaluation-protocol population
    (customer_idx parity, see ``evaluation/protocol.py``); whole customers are kept, so groups stay intact.
    """
    protocol = load_protocol() if population else None
    Xs, ys, cs, as_, groups = [], [], [], [], []
    for p in paths:
        df = pl.read_parquet(p, columns=["customer_idx", "article_idx", "label", "label_qty", *features])
        if protocol is not None and population is not None:
            df = df.filter(pl.Series(protocol.mask(df["customer_idx"].to_numpy(), population)))
        g = group_sizes(df["customer_idx"].to_numpy())
        Xs.append(df.select([pl.col(f).cast(pl.Float32) for f in features]).to_numpy())
        ys.append(df.select(_label_expr(label)).to_numpy().ravel())
        cs.append(df["customer_idx"].to_numpy().astype(np.int32))
        as_.append(df["article_idx"].to_numpy().astype(np.int32))
        groups += g
    return Dataset(
        np.vstack(Xs).astype(np.float32, copy=False),
        np.concatenate(ys),
        groups,
        np.concatenate(cs),
        np.concatenate(as_),
        population,
    )


def lgb_params(p: RankerParams) -> dict[str, Any]:
    return {
        "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [p.eval_at],
        "learning_rate": p.learning_rate, "num_leaves": p.num_leaves, "min_data_in_leaf": p.min_child_samples,
        "bagging_fraction": p.subsample, "bagging_freq": 1, "feature_fraction": p.colsample_bytree, "lambda_l2": p.reg_lambda,
        "lambdarank_truncation_level": p.lambdarank_truncation_level, "seed": p.seed, "num_threads": p.n_jobs,
        "deterministic": True, "force_row_wise": True, "verbose": -1,
    }  # fmt: skip


def train_ranker(
    train: Dataset, valid: Dataset | None, features: list[str], params: RankerParams, log_every: int = 50
) -> lgb.Booster:
    """Train LambdaMART. The early-stopping set must contain selection-population customers only (P0-4)."""
    if valid is not None:
        load_protocol().assert_selection_only(valid.customer_idx, "ranker early stopping")
    cat_idx = [features.index(c) for c in CATEGORICAL if c in features]
    dtrain = lgb.Dataset(
        train.X,
        label=train.y,
        group=train.groups,
        feature_name=features,
        categorical_feature=cat_idx or "auto",
        free_raw_data=False,
    )
    sets, names, callbacks = [dtrain], ["train"], [lgb.log_evaluation(log_every)]
    if valid is not None:
        sets.append(lgb.Dataset(valid.X, label=valid.y, group=valid.groups, reference=dtrain, free_raw_data=False))
        names.append("valid")
        callbacks.append(lgb.early_stopping(params.early_stopping_rounds, first_metric_only=True, verbose=True))
    return lgb.train(
        lgb_params(params),
        dtrain,
        num_boost_round=params.n_estimators,
        valid_sets=sets,
        valid_names=names,
        callbacks=callbacks,
    )


def predict_parquet(
    model: lgb.Booster, path: Path, features: list[str], chunk_customers: int = 10_000, n_jobs: int = 8
) -> pl.DataFrame:
    """Scores for every row of a ranking file, computed in chunks of whole customers (bounded memory)."""
    ids = pl.read_parquet(path, columns=["customer_idx"])["customer_idx"].unique(maintain_order=True).to_numpy()
    out = []
    best = model.best_iteration if model.best_iteration > 0 else None
    for s in range(0, len(ids), chunk_customers):
        lo, hi = ids[s], ids[min(s + chunk_customers, len(ids)) - 1]
        df = (
            pl.scan_parquet(path)
            .filter(pl.col("customer_idx").is_between(lo, hi))
            .select(["customer_idx", "article_idx", *features])
            .collect()
        )
        X = df.select([pl.col(f).cast(pl.Float32) for f in features]).to_numpy()
        out.append(
            df.select("customer_idx", "article_idx").with_columns(
                pl.Series("score", model.predict(X, num_iteration=best, num_threads=n_jobs), dtype=pl.Float32)
            )
        )
    return pl.concat(out) if out else pl.DataFrame({"customer_idx": [], "article_idx": [], "score": []})


def ranked_metrics(con, scores: pl.DataFrame, ks: tuple[int, ...] = (12,)) -> dict[int, dict[str, float]]:
    """MAP / recall / NDCG at each K for the ordering induced by ``scores`` (needs ``fold_labels`` / ``fold_targets``)."""
    from commercerank.retrieval.als import metrics_at

    kmax = max(ks)
    con.register("_scores_arrow", scores.to_arrow())
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE _ranked AS
            SELECT customer_idx, article_idx, rank FROM (
                SELECT customer_idx, article_idx,
                       row_number() OVER (PARTITION BY customer_idx ORDER BY score DESC, article_idx)::INTEGER AS rank
                FROM _scores_arrow) WHERE rank <= {int(kmax)}"""
    )
    con.unregister("_scores_arrow")
    return metrics_at(con, "_ranked", ks)


def feature_importance(model: lgb.Booster) -> list[dict[str, Any]]:
    gain = model.feature_importance(importance_type="gain")
    split = model.feature_importance(importance_type="split")
    total = float(gain.sum()) or 1.0
    rows = [
        {"feature": n, "gain": float(g), "gain_share": float(g) / total, "splits": int(s)}
        for n, g, s in zip(model.feature_name(), gain, split, strict=True)
    ]
    return sorted(rows, key=lambda r: -r["gain"])


def save_model(model: lgb.Booster, directory: Path, meta: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    model.save_model(
        str(directory / "model.txt"), num_iteration=model.best_iteration if model.best_iteration > 0 else None
    )
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return directory / "model.txt"


def load_model(directory: Path) -> tuple[lgb.Booster, dict[str, Any]]:
    return lgb.Booster(model_file=str(directory / "model.txt")), json.loads((directory / "meta.json").read_text())
