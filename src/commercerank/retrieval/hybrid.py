"""Hybrid candidate generation: union of retrieval sources with provenance.

Sources (each a table ``(customer_idx, article_idx, rank, score)``, rank 1 = best):

    repurchase   the customer's own past articles ranked by decayed quantity
    als          ALS recommendations (new-to-customer articles from the active catalogue)
    content      articles similar to the customer's recent purchases
    popularity   globally popular recent articles (same list for everybody)

Fusion keeps at most ``list_length`` candidates per customer.

    rrf    score(c, a) = sum_s w_s / (rrf_k + rank_s(c, a)); keep the top ``list_length``
    quota  every source first contributes its top ``quota_s`` candidates (so no source is crowded out), then the rest
           of the list is filled by RRF score; the order inside the list is picked-first, then RRF.

Output ``candidates`` keeps provenance: ``src_mask`` (bit 1 repurchase, 2 ALS, 4 content, 8 popularity), ``n_sources``,
and rank/score per source (NULL when the source did not return the article). These are ranking features.
Customers without history only receive popularity candidates (the other sources have nothing to say about them).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import duckdb
import numpy as np

SOURCES = ("repurchase", "als", "content", "popularity")
SHORT = {"repurchase": "rep", "als": "als", "content": "content", "popularity": "pop"}
BIT = {"repurchase": 1, "als": 2, "content": 4, "popularity": 8}


@dataclass(frozen=True)
class FusionConfig:
    method: str = "quota"  # "quota" | "rrf"
    list_length: int = 200
    rrf_k: int = 60
    weights: dict[str, float] = field(default_factory=lambda: dict.fromkeys(SOURCES, 1.0))
    quotas: dict[str, int] = field(
        default_factory=lambda: {"repurchase": 50, "als": 50, "content": 40, "popularity": 40}
    )

    def __post_init__(self) -> None:
        if self.method not in ("quota", "rrf"):
            raise ValueError("method must be 'quota' or 'rrf'")
        for d in (self.weights, self.quotas):
            if set(d) - set(SOURCES):
                raise ValueError(f"unknown sources: {set(d) - set(SOURCES)}")

    @property
    def name(self) -> str:
        w = ",".join(f"{SHORT[s]}={self.weights.get(s, 1.0):g}" for s in SOURCES)
        if self.method == "rrf":
            return f"rrf[{w}]"
        q = ",".join(f"{SHORT[s]}={self.quotas.get(s, 0)}" for s in SOURCES)
        return f"quota[{q}|{w}]"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fuse(
    con: duckdb.DuckDBPyConnection,
    cfg: FusionConfig,
    tables: dict[str, str] | None = None,
    out: str = "candidates",
) -> None:
    """Create TEMP TABLE ``out`` from the source tables (default names ``src_<source>``; missing sources are skipped)."""
    tables = tables or {s: f"src_{s}" for s in SOURCES}
    present = [s for s in SOURCES if s in tables]
    union = "\n            UNION ALL\n            ".join(
        f"SELECT customer_idx, article_idx, '{s}' AS src, rank, score FROM {tables[s]}" for s in present
    )
    wide_cols = []
    for s in SOURCES:
        sh = SHORT[s]
        if s in present:
            wide_cols += [
                f"min(rank) FILTER (WHERE src = '{s}')::INTEGER AS {sh}_rank",
                f"max(score) FILTER (WHERE src = '{s}')::FLOAT AS {sh}_score",
            ]
        else:
            wide_cols += [f"NULL::INTEGER AS {sh}_rank", f"NULL::FLOAT AS {sh}_score"]
    rrf = " + ".join(
        f"coalesce({float(cfg.weights.get(s, 1.0))} / ({int(cfg.rrf_k)} + {SHORT[s]}_rank), 0)" for s in SOURCES
    )
    mask = " + ".join(f"CASE WHEN {SHORT[s]}_rank IS NOT NULL THEN {BIT[s]} ELSE 0 END" for s in SOURCES)
    nsrc = " + ".join(f"CASE WHEN {SHORT[s]}_rank IS NOT NULL THEN 1 ELSE 0 END" for s in SOURCES)
    picked = " OR ".join(f"{SHORT[s]}_rank <= {int(cfg.quotas.get(s, 0))}" for s in SOURCES if cfg.quotas.get(s, 0) > 0)
    picked_expr = f"({picked})" if (cfg.method == "quota" and picked) else "FALSE"
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {out} AS
        WITH allsrc AS (
            {union}),
        wide AS (
            SELECT customer_idx, article_idx, {", ".join(wide_cols)} FROM allsrc GROUP BY 1, 2),
        scored AS (
            SELECT *, ({rrf})::DOUBLE AS rrf_score, ({mask})::TINYINT AS src_mask, ({nsrc})::TINYINT AS n_sources,
                   {picked_expr} AS picked
            FROM wide)
        SELECT customer_idx, article_idx,
               row_number() OVER (PARTITION BY customer_idx ORDER BY picked DESC, rrf_score DESC, article_idx)::INTEGER
                   AS final_rank,
               rrf_score, src_mask, n_sources, {", ".join(f"{SHORT[s]}_rank, {SHORT[s]}_score" for s in SOURCES)}
        FROM scored
        QUALIFY final_rank <= {int(cfg.list_length)}
        """
    )


def als_affinity(
    user_factors: np.ndarray, item_factors: np.ndarray, users: np.ndarray, items: np.ndarray, chunk: int = 2_000_000
) -> np.ndarray:
    """Dot product of customer and article factors for each (user, item) pair, in chunks (float32)."""
    out = np.empty(len(users), dtype=np.float32)
    for s in range(0, len(users), chunk):
        e = s + chunk
        out[s:e] = np.einsum("ij,ij->i", user_factors[users[s:e]], item_factors[items[s:e]])
    return out


def add_als_affinity(
    con: duckdb.DuckDBPyConnection,
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    table: str = "candidates",
    out: str = "candidates_aff",
) -> None:
    """Create ``out`` = ``table`` plus ``als_affinity`` for every candidate pair (also those not found by ALS)."""
    import pyarrow as pa

    tbl = con.sql(f"SELECT customer_idx, article_idx FROM {table} ORDER BY customer_idx, article_idx").to_arrow_table()
    u, a = tbl["customer_idx"].to_numpy(), tbl["article_idx"].to_numpy()
    aff = als_affinity(user_factors, item_factors, u, a)
    con.register("_aff_arrow", pa.table({"customer_idx": u, "article_idx": a, "als_affinity": aff}))
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE {out} AS
            SELECT c.*, f.als_affinity FROM {table} c JOIN _aff_arrow f USING (customer_idx, article_idx)"""
    )
    con.unregister("_aff_arrow")


def provenance_report(con: duckdb.DuckDBPyConnection, table: str = "candidates") -> dict[str, Any]:
    """Which sources retrieve the (standard) label pairs? Needs ``fold_labels`` / ``fold_targets`` views.

    Returns hits by source (a pair counts for every source that returned it), exclusive hits and overlap.
    """
    total = con.execute("SELECT count(*) FROM fold_labels").fetchall()[0][0]
    rows = con.execute(
        f"""SELECT coalesce(c.src_mask, 0) AS mask, count(*) FROM fold_labels l
            LEFT JOIN {table} c USING (customer_idx, article_idx) GROUP BY 1 ORDER BY 1"""
    ).fetchall()
    by_mask = {int(m): int(n) for m, n in rows}
    reached = sum(n for m, n in by_mask.items() if m > 0)
    per_source = {s: sum(n for m, n in by_mask.items() if m & BIT[s]) / total for s in SOURCES}
    exclusive = {s: by_mask.get(BIT[s], 0) / total for s in SOURCES}
    return {
        "label_pairs": total,
        "recall_pairs": reached / total,
        "unreached": by_mask.get(0, 0) / total,
        "hit_by_source": per_source,
        "hit_only_by_source": exclusive,
        "hit_by_multiple": sum(n for m, n in by_mask.items() if bin(m).count("1") > 1) / total,
    }


# --------------------------------------------------------------------------- per-fold job (runs in worker processes)
REPURCHASE = {"half_life": 3.0, "lookback_days": 365}  # Sprint 1 best (plateau between 3 and 14 days)
POPULARITY = {"window_days": 90, "half_life": 7.0}  # Sprint 1 best decayed popularity


def build_sources(con, fold, als_cfg, content_cfg, feat, n: int = 200) -> dict[str, Any]:
    """Create ``src_repurchase`` / ``src_als`` / ``src_content`` / ``src_popularity`` for the current fold views.

    Needs processed views, ``register_fold_eval_views`` (cutoff-filtered history and ``fold_targets``). Returns the fitted
    ALS model (for affinity scores) and timings.
    """
    import time

    from commercerank.retrieval.als import (
        active_articles,
        build_liked,
        build_matrix,
        fit_als,
        recommend,
        recs_table,
    )
    from commercerank.retrieval.baselines import popularity_table, repurchase_candidates
    from commercerank.retrieval.content import recommend_content

    timings: dict[str, float] = {}
    # popularity: one list for everybody
    t0 = time.time()
    popularity_table(con, fold, "pop_list", n, window_days=POPULARITY["window_days"], half_life=POPULARITY["half_life"])
    con.execute(
        """CREATE OR REPLACE TEMP TABLE src_popularity AS
           SELECT t.customer_idx, p.article_idx, p.rank::INTEGER AS rank, p.score
           FROM fold_targets t CROSS JOIN pop_list p"""
    )
    # repurchase: own past articles by decayed quantity
    repurchase_candidates(con, fold, REPURCHASE["half_life"], REPURCHASE["lookback_days"])
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE src_repurchase AS
            SELECT customer_idx, article_idx, score,
                   row_number() OVER (PARTITION BY customer_idx ORDER BY round(ln(score), 9) DESC, article_idx)::INTEGER AS rank
            FROM cands QUALIFY rank <= {int(n)}"""
    )
    timings["popularity_repurchase_s"] = time.time() - t0
    # content
    t0 = time.time()
    recommend_content(con, fold.cutoff, content_cfg, feat, n=n, filter_liked=True, out_table="src_content")
    timings["content_s"] = time.time() - t0
    # ALS
    t0 = time.time()
    shape = (
        con.execute("SELECT count(*) FROM customers").fetchall()[0][0],
        con.execute("SELECT count(*) FROM articles").fetchall()[0][0],
    )
    model = fit_als(build_matrix(con, fold.cutoff, als_cfg, shape), als_cfg)
    liked = build_liked(con, shape)
    targets = np.array(
        [r[0] for r in con.execute("SELECT customer_idx FROM fold_targets ORDER BY 1").fetchall()], dtype=np.int32
    )
    users, ids, scores = recommend(
        model, liked, targets, n, items=active_articles(con, fold.cutoff, 28), filter_liked=True
    )
    recs_table(con, "src_als", users, ids, scores)
    timings["als_s"] = time.time() - t0
    return {"model": model, "timings": {k: round(v, 1) for k, v in timings.items()}}


def fold_job(
    fold_name: str,
    als_cfg: dict[str, Any],
    content_cfg: dict[str, Any],
    fusions: list[dict[str, Any]],
    out_path: str | None = None,
    analyze: bool = False,
    threads: int = 2,
) -> dict[str, Any]:
    """Build the sources for one fold, evaluate every fusion config, optionally write ``candidates`` (first config).

    Picklable top-level function. Metrics: standard and new-to-customer labels at K in (12, 100, 200) plus provenance.
    """
    import json
    import time
    from pathlib import Path

    from commercerank.config import get_settings
    from commercerank.data.db import connect
    from commercerank.data.ingest import register_processed_views
    from commercerank.evaluation.split import load_fold, register_fold_eval_views
    from commercerank.retrieval.als import ALSConfig, metrics_at, use_new_item_labels
    from commercerank.retrieval.content import ContentConfig, load_item_features

    s = get_settings()
    splits = s.paths.features_dir / "splits"
    fold = load_fold(splits, fold_name)
    con = connect()
    con.execute(f"SET threads = {int(threads)}")
    register_processed_views(con, s)
    register_fold_eval_views(con, splits, fold)
    feat = load_item_features(con, with_text=True, text_dim=64, cache_dir=s.paths.artifacts_dir / "content")

    t0 = time.time()
    built = build_sources(con, fold, ALSConfig(**als_cfg), ContentConfig(**content_cfg), feat)
    out: dict[str, Any] = {
        "fold": fold_name,
        "role": fold.role,
        "sources_s": round(time.time() - t0, 1),
        "timings": built["timings"],
    }
    ks = (12, 100, 200)

    def both(table: str) -> dict[str, Any]:
        register_fold_eval_views(con, splits, fold)
        std = metrics_at(con, table, ks)
        use_new_item_labels(con, splits, fold)
        new = metrics_at(con, table, ks)
        register_fold_eval_views(con, splits, fold)
        return {"std": {str(k): v for k, v in std.items()}, "new": {str(k): v for k, v in new.items()}}

    out["sources"] = {s_: both(f"src_{s_}") for s_ in SOURCES}
    out["fusions"] = {}
    for i, fd in enumerate(fusions):
        cfg = FusionConfig(**fd)
        fuse(con, cfg)
        con.execute(
            "CREATE OR REPLACE TEMP TABLE fused AS SELECT customer_idx, article_idx, final_rank AS rank FROM candidates"
        )
        res = both("fused")
        res["provenance"] = provenance_report(con)
        res["candidates_per_customer"] = con.execute(
            "SELECT avg(n) FROM (SELECT count(*) n FROM candidates GROUP BY customer_idx)"
        ).fetchall()[0][0]
        res["customers_with_candidates"] = (
            con.execute("SELECT count(DISTINCT customer_idx) FROM candidates").fetchall()[0][0]
            / out["sources"]["popularity"]["std"]["12"]["n_customers"]
        )
        if analyze:
            res["segments"] = segment_report(con, splits, fold, "fused")
        out["fusions"][cfg.name] = {"config": fd, **res}
        if i == 0 and out_path:
            add_als_affinity(con, built["model"].user_factors, built["model"].item_factors)
            path = Path(out_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            con.execute(
                f"""COPY (SELECT * FROM candidates_aff ORDER BY customer_idx, final_rank)
                    TO '{path}' (FORMAT parquet, COMPRESSION zstd)"""
            )
            out["written"] = {
                "path": str(path),
                "rows": con.execute(f"SELECT count(*) FROM read_parquet('{path}')").fetchall()[0][0],
                "mb": round(path.stat().st_size / 2**20, 1),
            }
            (path.parent / "meta.json").write_text(
                json.dumps(
                    {
                        "fold": fold_name,
                        "cutoff": fold.cutoff.isoformat(),
                        "fusion": fd,
                        "als": als_cfg,
                        "content": content_cfg,
                    },
                    indent=2,
                )
            )
    return out


def segment_report(con, splits, fold, table: str) -> dict[str, Any]:
    """Recall@200 by customer history segment (customer-level) and by article age (label-pair level), standard labels."""
    from commercerank.config import get_settings
    from commercerank.evaluation.metrics import per_customer_metrics

    s = get_settings()
    per_customer_metrics(con, table, 200)
    seg = con.execute(
        "SELECT history_segment, count(*), avg(recall), avg(ndcg) FROM cust_metrics GROUP BY 1 ORDER BY 1"
    ).fetchall()
    pf = s.paths.features_dir / "product_features" / fold.name / "product_features.parquet"
    age = con.execute(
        f"""WITH hit AS (SELECT l.article_idx, (r.article_idx IS NOT NULL) AS hit
                         FROM fold_labels l LEFT JOIN {table} r USING (customer_idx, article_idx)),
            b AS (SELECT h.hit, CASE WHEN p.article_idx IS NULL THEN '0 unseen before cutoff'
                                     WHEN p.days_since_first_sale < 28 THEN '1 new (<4 weeks)'
                                     WHEN p.days_since_first_sale < 84 THEN '2 4-12 weeks'
                                     ELSE '3 established (12+ weeks)' END AS bucket
                  FROM hit h LEFT JOIN read_parquet('{pf}') p USING (article_idx))
            SELECT bucket, count(*), avg(hit::INT) FROM b GROUP BY 1 ORDER BY 1"""
    ).fetchall()
    return {
        "by_history_segment": {g: {"customers": n, "recall_200": r, "ndcg_200": nd} for g, n, r, nd in seg},
        "by_article_age": {b: {"label_pairs": n, "recall_200": r} for b, n, r in age},
    }
