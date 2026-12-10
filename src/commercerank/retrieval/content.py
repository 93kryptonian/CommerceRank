"""Content-based retrieval: article-to-article similarity from catalogue metadata (and optional text).

Similarity of articles i, j (both in the same department; neighbours are never searched across departments):

    sim(i, j) = [ sum_b w_b * 1(attr_b(i) == attr_b(j))  +  w_text * cos(text_i, text_j) ] / (sum_b w_b + w_text)

over the attributes product_code (same product, other colour), product_type, product_group, garment_group,
index_group, section, colour_group, perceived_colour_master and graphical_appearance. ``cos`` is the cosine of
64-dimensional TruncatedSVD embeddings of the TF-IDF of name + description (static catalogue text, so no leakage).

Candidates: articles sold in the last ``candidate_days`` before the cutoff (point-in-time catalogue). Customer profile:
the customer's most recent distinct articles weighted by decayed quantity. Score of a candidate j for customer c:

    score(c, j) = sum_{i in profile(c)} weight(c, i) * sim(i, j)        (restricted to top-k neighbours of each i)

The same article is never recommended through itself; with ``filter_liked`` articles the customer already bought are
dropped as well. Only the customer's history up to the cutoff is used.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

LN2 = math.log(2)
ATTRS = {  # config field -> processed articles column
    "w_product": "product_code",
    "w_type": "product_type_no",
    "w_group": "product_group_name",
    "w_garment": "garment_group_no",
    "w_index": "index_group_no",
    "w_section": "section_no",
    "w_colour": "colour_group_code",
    "w_colour_master": "perceived_colour_master_id",
    "w_appearance": "graphical_appearance_no",
}


@dataclass(frozen=True)
class ContentConfig:
    # similarity weights
    w_product: float = 3.0
    w_type: float = 3.0
    w_group: float = 1.0
    w_garment: float = 1.5
    w_index: float = 0.5
    w_section: float = 0.5
    w_colour: float = 1.0
    w_colour_master: float = 0.5
    w_appearance: float = 0.5
    w_text: float = 0.0
    # neighbour search
    top_k: int = 30
    candidate_days: int = 28
    # customer profile
    profile_days: int = 90
    profile_items: int = 10
    half_life_days: float = 30.0
    quantity_cap: int = 10

    @property
    def name(self) -> str:
        w = ",".join(f"{k[2:]}={v:g}" for k, v in self.to_dict().items() if k.startswith("w_") and v)
        return f"{w}|k{self.top_k}|p{self.profile_days}x{self.profile_items}|hl{self.half_life_days:g}"

    def weights(self) -> dict[str, float]:
        return {k: v for k, v in self.to_dict().items() if k.startswith("w_") and v > 0}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ItemFeatures:
    """Static, article_idx-aligned arrays."""

    codes: dict[str, np.ndarray]  # field -> int32 [n_items]
    department: np.ndarray  # int32 [n_items], the neighbour-search block
    text: np.ndarray | None  # float32 [n_items, d], L2-normalised rows (None if not built)

    @property
    def n_items(self) -> int:
        return len(self.department)


def _factorize(values: np.ndarray) -> np.ndarray:
    return np.unique(values, return_inverse=True)[1].astype(np.int32)


def text_embeddings(texts: list[str], dim: int = 64, seed: int = 0, min_df: int = 3) -> np.ndarray:
    """TF-IDF -> TruncatedSVD -> L2-normalised rows. Deterministic for a given seed."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    tfidf = TfidfVectorizer(
        sublinear_tf=True, min_df=min_df, stop_words="english", max_features=30_000, dtype=np.float32
    )
    x = tfidf.fit_transform(texts)
    k = max(1, min(dim, x.shape[1] - 1))
    z = TruncatedSVD(n_components=k, random_state=seed, algorithm="randomized").fit_transform(x).astype(np.float32)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.maximum(norm, 1e-12)


def load_item_features(con, with_text: bool = True, text_dim: int = 64, cache_dir: Path | None = None) -> ItemFeatures:
    """Read the processed ``articles`` view. Text embeddings are cached in ``cache_dir`` (static catalogue text)."""
    cols = [
        "article_idx",
        "department_no",
        *ATTRS.values(),
        "prod_name",
        "detail_desc",
        "product_type_name",
        "colour_group_name",
    ]
    tbl = con.sql(f"SELECT {', '.join(dict.fromkeys(cols))} FROM articles ORDER BY article_idx").to_arrow_table()
    idx = tbl["article_idx"].to_numpy()
    if not np.array_equal(idx, np.arange(len(idx))):
        raise ValueError("article_idx must be dense and ordered")
    codes = {field: _factorize(np.asarray(tbl[col].to_pylist())) for field, col in ATTRS.items()}
    text = None
    if with_text:
        cache = cache_dir / f"text_svd_{text_dim}.npy" if cache_dir else None
        if cache and cache.exists():
            text = np.load(cache)
        else:
            docs = [
                f"{n or ''} {t or ''} {c or ''} {d or ''}"
                for n, t, c, d in zip(
                    tbl["prod_name"].to_pylist(),
                    tbl["product_type_name"].to_pylist(),
                    tbl["colour_group_name"].to_pylist(),
                    tbl["detail_desc"].to_pylist(),
                    strict=True,
                )
            ]
            text = text_embeddings(docs, dim=text_dim)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, text)
    return ItemFeatures(codes=codes, department=tbl["department_no"].to_numpy().astype(np.int32), text=text)


# --------------------------------------------------------------------------- neighbours
def neighbours(
    feat: ItemFeatures, cfg: ContentConfig, query: np.ndarray, cand: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-``cfg.top_k`` candidates per query article within the same department.

    Returns flat arrays (query_article, candidate_article, sim) sorted by (query, -sim, candidate). The article itself
    is never its own neighbour. Deterministic.
    """
    weights = cfg.weights()
    text_w = weights.pop("w_text", 0.0)
    if text_w and feat.text is None:
        raise ValueError("w_text > 0 needs text embeddings")
    total = sum(weights.values()) + text_w
    if total <= 0:
        raise ValueError("at least one similarity weight must be positive")

    query, cand = np.unique(query), np.unique(cand)
    out_q, out_c, out_s = [], [], []
    for dept in np.unique(feat.department[query]):
        q = query[feat.department[query] == dept]
        c = cand[feat.department[cand] == dept]
        if len(c) == 0:
            continue
        sim = np.zeros((len(q), len(c)), dtype=np.float32)
        for field, w in weights.items():
            codes = feat.codes[field]
            sim += np.float32(w) * (codes[q][:, None] == codes[c][None, :])
        if text_w:
            sim += np.float32(text_w) * (feat.text[q] @ feat.text[c].T)
        sim /= np.float32(total)
        sim[q[:, None] == c[None, :]] = -1.0  # never recommend an article through itself
        k = min(cfg.top_k, len(c))
        # stable sort of -sim: equal similarities stay in ascending candidate order (c is sorted), so ties go to the
        # lower article id, also at the cut-off boundary
        top = np.argsort(-sim, axis=1, kind="stable")[:, :k]
        s_top = np.take_along_axis(sim, top, axis=1)
        c_top = c[top]
        keep = s_top > 0  # a candidate sharing nothing with the query is not a neighbour
        out_q.append(np.repeat(q, k)[keep.ravel()])
        out_c.append(c_top.ravel()[keep.ravel()])
        out_s.append(s_top.ravel()[keep.ravel()])
    if not out_q:
        e = np.empty(0, dtype=np.int32)
        return e, e, np.empty(0, dtype=np.float32)
    q_all, c_all, s_all = np.concatenate(out_q), np.concatenate(out_c), np.concatenate(out_s)
    order = np.lexsort((c_all, -s_all, q_all))
    return q_all[order].astype(np.int32), c_all[order].astype(np.int32), s_all[order]


# --------------------------------------------------------------------------- recommendations
def _skey(expr: str) -> str:
    return f"round(ln({expr}), 9)"


def customer_profile_sql(cutoff: date, cfg: ContentConfig) -> str:
    c = f"DATE '{cutoff.isoformat()}'"
    return f"""
        SELECT customer_idx, article_idx, w FROM (
            SELECT customer_idx, article_idx,
                   sum(least(quantity, {int(cfg.quantity_cap)}) * exp(-{LN2} * ({c} - t_dat) / {float(cfg.half_life_days)})) AS w
            FROM hist_interactions
            WHERE customer_idx IN (SELECT customer_idx FROM fold_targets) AND t_dat <= {c}
              AND ({c} - t_dat) < {int(cfg.profile_days)}
            GROUP BY 1, 2)
        QUALIFY row_number() OVER (PARTITION BY customer_idx ORDER BY {_skey("w")} DESC, article_idx) <= {int(cfg.profile_items)}
    """


def recommend_content(
    con,
    cutoff: date,
    cfg: ContentConfig,
    feat: ItemFeatures,
    n: int = 200,
    filter_liked: bool = True,
    out_table: str = "content_recs",
    neighbour_cache: dict | None = None,
) -> dict[str, Any]:
    """Create TEMP TABLE ``out_table(customer_idx, article_idx, rank, score)`` for the current ``fold_targets``.

    Needs ``hist_interactions`` (cutoff) and ``fold_targets`` registered. Returns timing / size info.
    """
    import pyarrow as pa

    t0 = time.time()
    con.execute(f"CREATE OR REPLACE TEMP TABLE _profile AS {customer_profile_sql(cutoff, cfg)}")
    # Neighbours are searched for a stable superset of the profile articles (everything the target customers bought in the
    # last max(profile_days, 365) days), so one neighbour computation serves every profile setting of this fold.
    qdays = max(int(cfg.profile_days), 365)
    query = np.array(
        [
            r[0]
            for r in con.execute(
                f"""SELECT DISTINCT article_idx FROM hist_interactions
                    WHERE customer_idx IN (SELECT customer_idx FROM fold_targets) AND t_dat <= DATE '{cutoff.isoformat()}'
                      AND (DATE '{cutoff.isoformat()}' - t_dat) < {qdays} ORDER BY 1"""
            ).fetchall()
        ],
        dtype=np.int32,
    )
    cand = np.array(
        [
            r[0]
            for r in con.execute(
                f"""SELECT DISTINCT article_idx FROM hist_interactions
                    WHERE t_dat <= DATE '{cutoff.isoformat()}'
                      AND (DATE '{cutoff.isoformat()}' - t_dat) < {int(cfg.candidate_days)} ORDER BY 1"""
            ).fetchall()
        ],
        dtype=np.int32,
    )
    key = (cutoff, tuple(sorted(cfg.weights().items())), cfg.candidate_days, qdays)
    if neighbour_cache is not None and key in neighbour_cache and neighbour_cache[key][0] >= cfg.top_k:
        _, (nq, nc, ns) = neighbour_cache[key]
        # cached with a larger top_k: slice to the requested k per query
        rank = np.arange(len(nq)) - np.searchsorted(nq, nq, side="left")
        keep = rank < cfg.top_k
        nq, nc, ns = nq[keep], nc[keep], ns[keep]
    else:
        nq, nc, ns = neighbours(feat, cfg, query, cand)
        if neighbour_cache is not None:
            neighbour_cache[key] = (cfg.top_k, (nq, nc, ns))
    t_neigh = time.time() - t0

    con.register("_neigh_arrow", pa.table({"qi": nq, "cj": nc, "sim": ns}))
    con.execute("CREATE OR REPLACE TEMP TABLE _neigh AS SELECT * FROM _neigh_arrow")
    con.unregister("_neigh_arrow")
    liked = (
        f"ANTI JOIN (SELECT DISTINCT customer_idx, article_idx FROM hist_interactions WHERE t_dat <= DATE '{cutoff.isoformat()}') h "
        "USING (customer_idx, article_idx)"
        if filter_liked
        else ""
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {out_table} AS
        WITH s AS (
            SELECT p.customer_idx, n.cj AS article_idx, sum(p.w * n.sim) AS score
            FROM _profile p JOIN _neigh n ON n.qi = p.article_idx GROUP BY 1, 2),
        f AS (SELECT * FROM s {liked})
        SELECT customer_idx, article_idx,
               row_number() OVER (PARTITION BY customer_idx ORDER BY {_skey("score")} DESC, article_idx)::INTEGER AS rank,
               score
        FROM f QUALIFY rank <= {int(n)}
        """
    )
    users, rows = con.execute(f"SELECT count(DISTINCT customer_idx), count(*) FROM {out_table}").fetchall()[0]
    return {
        "neighbour_s": round(t_neigh, 1),
        "total_s": round(time.time() - t0, 1),
        "query_articles": int(len(query)),
        "candidate_articles": int(len(cand)),
        "users_with_recs": int(users),
        "rows": int(rows),
    }
