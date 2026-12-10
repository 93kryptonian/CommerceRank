"""Ranking dataset: one row per (customer, candidate article) of a fold, with features and labels.

Row sources (all point-in-time, i.e. computed as of the fold's cutoff; only labels come from the target window):

    candidate columns   final_rank, rrf_score, src_mask, n_sources, {rep,als,content,pop}_{rank,score}, als_affinity
    c_*                 customer features (Day 8)                  p_*  product features (Day 9)
    pair features       customer x article history, see below       s_*  customer snapshot attributes (age, club status)
    label, label_qty    bought in the target window / items bought (only for training and evaluation)

Pair features (history <= cutoff; ``q`` = min(quantity, cap); shares are of the customer's capped items):
    n_prev_days_article, prev_qty_article, days_since_last_article     the customer's purchases of this very article
    n_prev_days_product, days_since_last_product                      ... of any colour variant (same product_code)
    cust_share_type / _dept / _colour / _group                         share of the customer's items in this article's
                                                                       product type / department / colour group / product group
    cust_share_type_84d                                                same for product type over the last 84 days
    price_vs_cust_avg                                                  article median price / the customer's mean price

Sampling for training is deterministic and RNG-free: customers by ``hash(customer_idx, seed) % 100 < customer_pct``;
negatives by ``hash(customer_idx, article_idx, seed) % 100 < negative_pct`` (all positives are kept).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb

from commercerank.features.customer import FeatureConfig, load_feature_config
from commercerank.features.customer import feature_columns as customer_columns
from commercerank.features.product import feature_columns as product_columns

CAND_COLS = [
    "final_rank", "rrf_score", "src_mask", "n_sources",
    "rep_rank", "rep_score", "als_rank", "als_score", "content_rank", "content_score", "pop_rank", "pop_score",
    "als_affinity",
]  # fmt: skip
PAIR_COLS = [
    "n_prev_days_article", "prev_qty_article", "days_since_last_article", "n_prev_days_product", "days_since_last_product",
    "cust_share_type", "cust_share_dept", "cust_share_colour", "cust_share_group", "cust_share_type_84d", "price_vs_cust_avg",
]  # fmt: skip
STATIC_COLS = ["s_age", "s_age_missing", "s_club", "s_news", "s_fn", "s_active"]
ID_COLS = ["customer_idx", "article_idx"]
LABEL_COLS = ["label", "label_qty"]
CLUB = {"ACTIVE": 0, "PRE-CREATE": 1, "LEFT CLUB": 2, "UNKNOWN": 3}
NEWS = {"NONE": 0, "REGULARLY": 1, "MONTHLY": 2, "UNKNOWN": 3}
# product columns LightGBM should treat as categorical (integer catalogue codes)
CATEGORICAL = [
    "p_product_type_no", "p_department_no", "p_index_group_no", "p_section_no", "p_garment_group_no",
    "p_colour_group_code", "p_perceived_colour_master_id", "p_graphical_appearance_no", "c_top_product_type_no",
]  # fmt: skip


@dataclass(frozen=True)
class AssembleConfig:
    customer_pct: int = 100  # keep customers with hash % 100 < customer_pct
    negative_pct: int = 100  # keep negatives with hash % 100 < negative_pct (positives always kept)
    seed: int = 7
    quantity_cap: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def feature_names(cfg: FeatureConfig | None = None, include_static: bool = True) -> list[str]:
    """Ordered model feature columns (everything except ids and labels)."""
    cfg = cfg or load_feature_config()
    c = [f"c_{x}" for x in customer_columns(cfg.customer) if x not in ("customer_idx", "asof_date")]
    p = [f"p_{x}" for x in product_columns(cfg.product) if x not in ("article_idx", "asof_date")]
    return [*CAND_COLS, *c, *p, *PAIR_COLS, *(STATIC_COLS if include_static else [])]


def _lit(p: Path | str) -> str:
    return "'" + str(p).replace("'", "''") + "'"


# --------------------------------------------------------------------------- pair features
def build_pair_features(
    con: duckdb.DuckDBPyConnection, cutoff: date, pairs: str = "cand_pairs", out: str = "pair_feats", cap: int = 10
) -> None:
    """TEMP TABLE ``out`` with the pair features for every (customer, article) in ``pairs``.

    Needs ``hist_interactions`` (cutoff-filtered), ``articles`` and, for ``price_vs_cust_avg``, ``hist_transactions``.
    """
    c = f"DATE '{cutoff.isoformat()}'"
    con.execute(f"CREATE OR REPLACE TEMP TABLE _pc AS SELECT DISTINCT customer_idx FROM {pairs}")
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE _h AS
            SELECT i.customer_idx, i.article_idx, i.t_dat, i.quantity, least(i.quantity, {int(cap)}) AS q, ({c} - i.t_dat) AS age,
                   a.product_type_no AS ptype, a.department_no AS dept, a.colour_group_code AS colour,
                   a.product_group_name AS pgroup, a.product_code
            FROM hist_interactions i JOIN articles a USING (article_idx)
            WHERE i.t_dat <= {c} AND i.customer_idx IN (SELECT customer_idx FROM _pc)"""
    )
    con.execute(
        """CREATE OR REPLACE TEMP TABLE _tot AS
           SELECT customer_idx, sum(q) AS tot, sum(q) FILTER (WHERE age < 84) AS tot84 FROM _h GROUP BY 1"""
    )
    con.execute(
        """CREATE OR REPLACE TEMP TABLE _gs AS
           SELECT customer_idx, ptype, dept, colour, pgroup, grouping(ptype, dept, colour, pgroup) AS gid,
                  sum(q) AS s, sum(q) FILTER (WHERE age < 84) AS s84
           FROM _h GROUP BY GROUPING SETS ((customer_idx, ptype), (customer_idx, dept), (customer_idx, colour), (customer_idx, pgroup))"""
    )
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE _prev AS
            SELECT p.customer_idx, p.article_idx, count(*) AS n_days, sum(h.quantity) AS qty, min(h.age) AS last_age
            FROM {pairs} p JOIN _h h USING (customer_idx, article_idx) GROUP BY 1, 2"""
    )
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE _prevprod AS
            SELECT p.customer_idx, p.article_idx, count(DISTINCT h.t_dat) AS n_days, min(h.age) AS last_age
            FROM {pairs} p JOIN articles a ON a.article_idx = p.article_idx
            JOIN _h h ON h.customer_idx = p.customer_idx AND h.product_code = a.product_code GROUP BY 1, 2"""
    )
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE _avgprice AS
            SELECT customer_idx, sum(revenue) / sum(quantity) AS avg_price
            FROM hist_interactions WHERE t_dat <= {c} AND customer_idx IN (SELECT customer_idx FROM _pc) GROUP BY 1"""
    )
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE _artmed AS
            SELECT article_idx, median(price) AS med FROM hist_transactions WHERE t_dat <= {c} GROUP BY 1"""
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {out} AS
        SELECT p.customer_idx, p.article_idx,
               coalesce(pr.n_days, 0)::SMALLINT AS n_prev_days_article,
               coalesce(pr.qty, 0)::INTEGER AS prev_qty_article,
               pr.last_age::SMALLINT AS days_since_last_article,
               coalesce(pp.n_days, 0)::SMALLINT AS n_prev_days_product,
               pp.last_age::SMALLINT AS days_since_last_product,
               (CASE WHEN tot.tot IS NULL THEN NULL ELSE coalesce(gt.s, 0)::DOUBLE / tot.tot END)::FLOAT AS cust_share_type,
               (CASE WHEN tot.tot IS NULL THEN NULL ELSE coalesce(gd.s, 0)::DOUBLE / tot.tot END)::FLOAT AS cust_share_dept,
               (CASE WHEN tot.tot IS NULL THEN NULL ELSE coalesce(gc.s, 0)::DOUBLE / tot.tot END)::FLOAT AS cust_share_colour,
               (CASE WHEN tot.tot IS NULL THEN NULL ELSE coalesce(gg.s, 0)::DOUBLE / tot.tot END)::FLOAT AS cust_share_group,
               (coalesce(gt.s84, 0)::DOUBLE / nullif(tot.tot84, 0))::FLOAT AS cust_share_type_84d,
               (am.med / ap.avg_price)::FLOAT AS price_vs_cust_avg
        FROM {pairs} p
        JOIN articles a ON a.article_idx = p.article_idx
        LEFT JOIN _tot tot ON tot.customer_idx = p.customer_idx
        LEFT JOIN _gs gt ON gt.customer_idx = p.customer_idx AND gt.gid = 7 AND gt.ptype = a.product_type_no
        LEFT JOIN _gs gd ON gd.customer_idx = p.customer_idx AND gd.gid = 11 AND gd.dept = a.department_no
        LEFT JOIN _gs gc ON gc.customer_idx = p.customer_idx AND gc.gid = 13 AND gc.colour = a.colour_group_code
        LEFT JOIN _gs gg ON gg.customer_idx = p.customer_idx AND gg.gid = 14 AND gg.pgroup = a.product_group_name
        LEFT JOIN _prev pr ON pr.customer_idx = p.customer_idx AND pr.article_idx = p.article_idx
        LEFT JOIN _prevprod pp ON pp.customer_idx = p.customer_idx AND pp.article_idx = p.article_idx
        LEFT JOIN _avgprice ap ON ap.customer_idx = p.customer_idx
        LEFT JOIN _artmed am ON am.article_idx = p.article_idx
        """
    )


# --------------------------------------------------------------------------- assembly
def assemble_fold(
    con: duckdb.DuckDBPyConnection,
    fold,
    features_dir: Path,
    out_path: Path,
    cfg: AssembleConfig,
    cfeat: FeatureConfig | None = None,
    compression: str = "zstd",
) -> dict[str, Any]:
    """Write the ranking dataset for ``fold`` to ``out_path``.

    Needs processed views, ``register_fold_eval_views`` for ``fold`` (history views and ``fold_labels``), the fold's
    candidate / customer-feature / product-feature Parquet files under ``features_dir`` and ``customers`` (static).
    """
    cfeat = cfeat or load_feature_config()
    cand = features_dir / "candidates" / fold.name / "candidates.parquet"
    cf = features_dir / "customer_features" / fold.name / "customer_features.parquet"
    pf = features_dir / "product_features" / fold.name / "product_features.parquet"
    for p in (cand, cf, pf):
        if not p.exists():
            raise FileNotFoundError(p)

    cust_hash = f"hash(customer_idx, {int(cfg.seed)}) % 100 < {int(cfg.customer_pct)}"
    neg_hash = f"hash(customer_idx, article_idx, {int(cfg.seed) + 1}) % 100 < {int(cfg.negative_pct)}"
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE _cand AS
            SELECT c.*, (l.customer_idx IS NOT NULL) AS _pos, coalesce(l.quantity, 0) AS _qty
            FROM read_parquet({_lit(cand)}) c
            LEFT JOIN fold_labels l USING (customer_idx, article_idx)
            WHERE {cust_hash}"""
    )
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE cand_pairs AS SELECT customer_idx, article_idx FROM _cand WHERE _pos OR ({neg_hash})"
    )
    build_pair_features(con, fold.cutoff, "cand_pairs", "pair_feats", cfg.quantity_cap)

    cust_cols = ", ".join(
        f"cf.{x} AS c_{x}" for x in customer_columns(cfeat.customer) if x not in ("customer_idx", "asof_date")
    )
    prod_cols = ", ".join(
        f"pf.{x}{'::TINYINT' if x in ('is_unknown_category', 'first_sale_near_data_start') else ''} AS p_{x}"
        for x in product_columns(cfeat.product)
        if x not in ("article_idx", "asof_date")
    )
    cand_cols = ", ".join(f"c.{x}" for x in CAND_COLS)
    pair_cols = ", ".join(f"ip.{x}" for x in PAIR_COLS)
    club = " ".join(f"WHEN '{k}' THEN {v}" for k, v in CLUB.items())
    news = " ".join(f"WHEN '{k}' THEN {v}" for k, v in NEWS.items())
    con.execute(
        f"""
        COPY (
            SELECT c.customer_idx, c.article_idx, {cand_cols}, {cust_cols}, {prod_cols}, {pair_cols},
                   s.age::SMALLINT AS s_age, s.age_missing::TINYINT AS s_age_missing,
                   (CASE s.club_member_status {club} END)::TINYINT AS s_club,
                   (CASE s.fashion_news_frequency {news} END)::TINYINT AS s_news,
                   s.fn_subscribed::TINYINT AS s_fn, s.is_active::TINYINT AS s_active,
                   c._pos::TINYINT AS label, c._qty::SMALLINT AS label_qty
            FROM _cand c
            JOIN cand_pairs k USING (customer_idx, article_idx)
            LEFT JOIN read_parquet({_lit(cf)}) cf USING (customer_idx)
            LEFT JOIN read_parquet({_lit(pf)}) pf USING (article_idx)
            LEFT JOIN pair_feats ip USING (customer_idx, article_idx)
            LEFT JOIN customers s USING (customer_idx)
            ORDER BY c.customer_idx, c.final_rank
        ) TO {_lit(out_path)} (FORMAT parquet, COMPRESSION {compression})
        """
    )
    rows, custs, pos = con.execute(
        f"SELECT count(*), count(DISTINCT customer_idx), sum(label) FROM read_parquet({_lit(out_path)})"
    ).fetchall()[0]
    return {
        "rows": rows, "customers": custs, "positives": int(pos or 0), "positive_rate": (pos or 0) / max(rows, 1),
        "mb": round(out_path.stat().st_size / 2**20, 1), "config": cfg.to_dict(),
    }  # fmt: skip
