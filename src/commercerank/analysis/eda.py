"""Business EDA queries in DuckDB SQL.

Every function takes a connection with ``transactions`` / ``customers`` / ``articles``
views registered and returns a Polars DataFrame of aggregates. No function returns
customer identifiers.

Week convention (used throughout the project): ``week = (ref_date - t_dat) // 7``, so
week 0 is the final 7 days of data, week 1 the 7 days before, etc. ``ref_date``
defaults to the last transaction date.
"""

from __future__ import annotations

import duckdb
import polars as pl

CATEGORY_LEVELS = {
    "product_group": "product_group_name",
    "product_type": "product_type_name",
    "index_group": "index_group_name",
    "garment_group": "garment_group_name",
    "department": "department_name",
}


def _pl(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pl.DataFrame:
    return con.sql(sql, params=params).pl()


def ref_date(con: duckdb.DuckDBPyConnection) -> str:
    return con.execute("SELECT max(t_dat)::VARCHAR FROM transactions").fetchall()[0][0]


def create_weekly_view(con: duckdb.DuckDBPyConnection, ref: str | None = None) -> None:
    """``tx_w``: transactions with a ``week`` index relative to ``ref`` (0 = last 7 days)."""
    ref = ref or ref_date(con)
    con.execute(
        f"""CREATE OR REPLACE VIEW tx_w AS
            SELECT *, (DATE '{ref}' - t_dat) // 7 AS week FROM transactions WHERE t_dat <= DATE '{ref}'"""
    )


# --------------------------------------------------------------------------- Q1 categories
def category_share(con: duckdb.DuckDBPyConnection, level: str = "product_group") -> pl.DataFrame:
    col = CATEGORY_LEVELS[level]
    return _pl(
        con,
        f"""
        SELECT a.{col} AS category,
               count(*) AS transactions,
               count(*) / sum(count(*)) OVER () AS tx_share,
               sum(t.price) / sum(sum(t.price)) OVER () AS revenue_share,
               count(DISTINCT t.article_id) AS articles_sold,
               median(t.price) AS median_price
        FROM transactions t JOIN articles a USING (article_id)
        GROUP BY 1 ORDER BY transactions DESC
        """,
    )


# --------------------------------------------------------------------------- Q2 concentration
def article_concentration(con: duckdb.DuckDBPyConnection, last_days: int | None = None) -> pl.DataFrame:
    """Lorenz-style curve: cumulative share of transactions vs share of (sold) articles, top-down."""
    where = f"WHERE t_dat > (SELECT max(t_dat) FROM transactions) - INTERVAL {int(last_days)} DAY" if last_days else ""
    return _pl(
        con,
        f"""
        WITH c AS (SELECT article_id, count(*) AS n FROM transactions {where} GROUP BY 1)
        SELECT row_number() OVER (ORDER BY n DESC) / count(*) OVER () AS article_share,
               sum(n) OVER (ORDER BY n DESC ROWS UNBOUNDED PRECEDING) / sum(n) OVER () AS tx_share
        FROM c ORDER BY article_share
        """,
    )


def concentration_summary(curve: pl.DataFrame) -> dict[str, float]:
    """Top-k% shares and Gini coefficient from an ``article_concentration`` curve."""

    def at(p: float) -> float:
        return float(curve.filter(pl.col("article_share") <= p)["tx_share"].max() or 0.0)

    # Gini via trapezoid area under the (top-down) concentration curve: G = 2*A - 1.
    x = [0.0, *curve["article_share"].to_list()]
    y = [0.0, *curve["tx_share"].to_list()]
    area = sum((x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2 for i in range(1, len(x)))
    return {
        "n_articles": curve.height,
        "top_1pct": at(0.01),
        "top_10pct": at(0.10),
        "top_20pct": at(0.20),
        "gini": 2 * area - 1,
    }


# --------------------------------------------------------------------------- Q3/Q4 customers
def customer_activity(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """Purchase frequency and repeat-buyer statistics (basket = customer x day)."""
    row = con.execute(
        """
        WITH b AS (SELECT customer_id, t_dat, count(*) AS items FROM transactions GROUP BY 1, 2),
             c AS (SELECT customer_id, count(*) AS baskets, sum(items) AS items,
                          max(t_dat) - min(t_dat) AS tenure_days FROM b GROUP BY 1),
             gaps AS (SELECT t_dat - lag(t_dat) OVER (PARTITION BY customer_id ORDER BY t_dat) AS gap FROM b)
        SELECT (SELECT count(*) FROM c)                                AS active_customers,
               (SELECT median(items) FROM c)                           AS median_items,
               (SELECT avg(items) FROM c)                              AS mean_items,
               (SELECT median(baskets) FROM c)                         AS median_baskets,
               (SELECT avg((baskets >= 2)::INT) FROM c)                AS repeat_buyer_share,
               (SELECT avg((baskets >= 5)::INT) FROM c)                AS loyal_share_5plus,
               (SELECT median(items) FROM b)                           AS median_basket_size,
               (SELECT avg(items) FROM b)                              AS mean_basket_size,
               (SELECT median(gap) FROM gaps WHERE gap IS NOT NULL)    AS median_days_between_baskets
        """
    ).fetchall()[0]
    cols = [
        "active_customers",
        "median_items",
        "mean_items",
        "median_baskets",
        "repeat_buyer_share",
        "loyal_share_5plus",
        "median_basket_size",
        "mean_basket_size",
        "median_days_between_baskets",
    ]
    return {k: float("nan") if v is None else float(v) for k, v in zip(cols, row, strict=True)}


def basket_count_distribution(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    return _pl(
        con,
        """
        WITH c AS (SELECT customer_id, count(DISTINCT t_dat) AS baskets FROM transactions GROUP BY 1)
        SELECT CASE WHEN baskets >= 20 THEN '20+'
                    WHEN baskets >= 10 THEN '10–19'
                    WHEN baskets >= 5 THEN '5–9'
                    ELSE baskets::VARCHAR END AS bucket,
               min(baskets) AS ord, count(*) AS customers,
               count(*) / sum(count(*)) OVER () AS share
        FROM c GROUP BY 1 ORDER BY ord
        """,
    )


def repurchase_rate(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """Share of purchases where the customer had bought the same article on an earlier day."""
    row = con.execute(
        """
        WITH first_buy AS (SELECT customer_id, article_id, min(t_dat) AS first_day FROM transactions GROUP BY 1, 2)
        SELECT avg((t.t_dat > f.first_day)::INT) AS repurchase_share,
               avg((t.t_dat > f.first_day AND t.t_dat - f.first_day <= 28)::INT) AS repurchase_within_28d_share
        FROM transactions t JOIN first_buy f USING (customer_id, article_id)
        """
    ).fetchall()[0]
    return {"repurchase_share": float(row[0]), "repurchase_within_28d_share": float(row[1])}


def segment_rfm(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Recency x frequency segments at the reference date, including never-purchased customers."""
    return _pl(
        con,
        """
        WITH ref AS (SELECT max(t_dat) AS d FROM transactions),
             c AS (SELECT customer_id, max(t_dat) AS last_day, count(DISTINCT t_dat) AS baskets,
                          sum(price) AS spend FROM transactions GROUP BY 1),
             s AS (
               SELECT CASE WHEN c.customer_id IS NULL THEN '5 never purchased'
                           WHEN ref.d - c.last_day < 28 THEN '1 active (<4w)'
                           WHEN ref.d - c.last_day < 84 THEN '2 recent (4–12w)'
                           WHEN ref.d - c.last_day < 364 THEN '3 lapsing (12–52w)'
                           ELSE '4 dormant (>52w)' END AS recency_segment,
                      CASE WHEN c.baskets IS NULL THEN 'none'
                           WHEN c.baskets = 1 THEN 'one-time'
                           WHEN c.baskets < 5 THEN '2–4 baskets'
                           ELSE '5+ baskets' END AS frequency_segment,
                      c.spend
               FROM customers cu LEFT JOIN c USING (customer_id), ref)
        SELECT recency_segment, frequency_segment, count(*) AS customers,
               count(*) / sum(count(*)) OVER () AS share,
               coalesce(sum(spend) / sum(sum(spend)) OVER (), 0) AS spend_share
        FROM s GROUP BY 1, 2 ORDER BY 1, 2
        """,
    )


def age_profile(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    return _pl(
        con,
        """
        WITH c AS (SELECT customer_id, count(*) AS items, sum(price) AS spend FROM transactions GROUP BY 1)
        SELECT CASE WHEN cu.age IS NULL THEN 'unknown' ELSE lpad(((cu.age // 10) * 10)::VARCHAR, 2, '0') || 's' END
                 AS age_bucket,
               count(*) AS customers,
               count(*) / sum(count(*)) OVER () AS customer_share,
               avg(coalesce(c.items, 0)) AS items_per_customer,
               coalesce(sum(c.spend), 0) / sum(coalesce(sum(c.spend), 0)) OVER () AS spend_share
        FROM customers cu LEFT JOIN c USING (customer_id)
        GROUP BY 1 ORDER BY 1
        """,
    )


# --------------------------------------------------------------------------- Q5 time
def weekly_volume(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    return _pl(
        con,
        """
        SELECT date_trunc('week', t_dat)::DATE AS week_start, count(*) AS transactions,
               count(DISTINCT customer_id) AS customers, sum(price) AS revenue_proxy
        FROM transactions GROUP BY 1
        HAVING count(DISTINCT t_dat) = 7  -- drop partial first/last calendar weeks
        ORDER BY 1
        """,
    )


def monthly_category_share(con: duckdb.DuckDBPyConnection, level: str = "index_group") -> pl.DataFrame:
    col = CATEGORY_LEVELS[level]
    return _pl(
        con,
        f"""
        WITH m AS (
            SELECT date_trunc('month', t.t_dat)::DATE AS month, a.{col} AS category, count(*) AS transactions
            FROM transactions t JOIN articles a USING (article_id)
            GROUP BY 1, 2)
        SELECT month, category, transactions,
               transactions / sum(transactions) OVER (PARTITION BY month) AS share
        FROM m ORDER BY 1, 2
        """,
    )


def popularity_drift(con: duckdb.DuckDBPyConnection, top_n: int = 100, weeks: int = 26) -> pl.DataFrame:
    """Week-over-week overlap of the top-N articles (needs ``tx_w``). Low overlap = fast-moving catalogue."""
    return _pl(
        con,
        f"""
        WITH r AS (SELECT week, article_id, row_number() OVER (PARTITION BY week ORDER BY count(*) DESC, article_id) AS rk
                   FROM tx_w WHERE week <= {int(weeks)} GROUP BY 1, 2 QUALIFY rk <= {int(top_n)})
        SELECT a.week, count(b.article_id) / {int(top_n)} AS overlap_with_prev_week
        FROM r a LEFT JOIN r b ON a.article_id = b.article_id AND b.week = a.week + 1
        WHERE a.week < {int(weeks)}
        GROUP BY 1 ORDER BY 1
        """,
    )


def article_newness(con: duckdb.DuckDBPyConnection, weeks: int = 52) -> pl.DataFrame:
    """Share of each week's purchases on articles whose first-ever sale was within the prior 4 weeks."""
    return _pl(
        con,
        f"""
        WITH first_sale AS (SELECT article_id, min(t_dat) AS first_day FROM transactions GROUP BY 1)
        SELECT w.week, min(w.t_dat) AS week_start,
               avg((w.t_dat - f.first_day < 28)::INT) AS new_article_tx_share
        FROM tx_w w JOIN first_sale f USING (article_id)
        WHERE w.week < {int(weeks)}
        GROUP BY 1 ORDER BY 1
        """,
    )


def target_week_signal(con: duckdb.DuckDBPyConnection, target_week: int = 0) -> dict[str, float]:
    """How predictable is a target week from history? (needs ``tx_w``)

    - customer history coverage: share of target-week buyers with any earlier purchase / within 4 / 12 weeks
    - repurchase hit: share of target-week (customer, article) pairs bought by that customer before
    - popularity hit: share of target-week purchases on the previous week's top-12 articles
    """
    tw = int(target_week)
    row = con.execute(
        f"""
        WITH tgt AS (SELECT DISTINCT customer_id, article_id FROM tx_w WHERE week = {tw}),
             tgt_c AS (SELECT DISTINCT customer_id FROM tgt),
             hist AS (SELECT customer_id, min(week) AS last_week_ago FROM tx_w WHERE week > {tw} GROUP BY 1),
             prev_pairs AS (SELECT DISTINCT customer_id, article_id FROM tx_w WHERE week > {tw}),
             top12 AS (SELECT article_id FROM tx_w WHERE week = {tw + 1} GROUP BY 1 ORDER BY count(*) DESC, article_id LIMIT 12),
             top12_4w AS (SELECT article_id FROM tx_w WHERE week BETWEEN {tw + 1} AND {tw + 4}
                          GROUP BY 1 ORDER BY count(*) DESC, article_id LIMIT 12)
        SELECT
          (SELECT count(*) FROM tgt_c) AS target_customers,
          (SELECT count(*) FROM tgt) AS target_pairs,
          (SELECT avg((h.customer_id IS NOT NULL)::INT) FROM tgt_c LEFT JOIN hist h USING (customer_id))
              AS buyers_with_any_history,
          (SELECT avg(coalesce(h.last_week_ago - {tw} <= 4, false)::INT) FROM tgt_c LEFT JOIN hist h USING (customer_id))
              AS buyers_active_prev_4w,
          (SELECT avg(coalesce(h.last_week_ago - {tw} <= 12, false)::INT) FROM tgt_c LEFT JOIN hist h USING (customer_id))
              AS buyers_active_prev_12w,
          (SELECT avg((p.customer_id IS NOT NULL)::INT) FROM tgt LEFT JOIN prev_pairs p USING (customer_id, article_id))
              AS pair_repurchase_share,
          (SELECT avg((article_id IN (SELECT article_id FROM top12))::INT) FROM tgt) AS pair_in_prev_week_top12,
          (SELECT avg((article_id IN (SELECT article_id FROM top12_4w))::INT) FROM tgt) AS pair_in_prev_4w_top12
        """
    ).fetchall()[0]
    cols = [
        "target_customers",
        "target_pairs",
        "buyers_with_any_history",
        "buyers_active_prev_4w",
        "buyers_active_prev_12w",
        "pair_repurchase_share",
        "pair_in_prev_week_top12",
        "pair_in_prev_4w_top12",
    ]
    return {k: float("nan") if v is None else float(v) for k, v in zip(cols, row, strict=True)}


# --------------------------------------------------------------------------- Q6 co-purchase
def create_recent_baskets(con: duckdb.DuckDBPyConnection, weeks: int = 12, max_basket: int = 30) -> None:
    """``baskets``: distinct (basket_id, article_id) for the last ``weeks`` weeks (needs ``tx_w``).

    basket = customer x day. Very large baskets (> ``max_basket`` distinct items) are excluded
    as likely bulk/reseller behaviour.
    """
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE baskets AS
        WITH b AS (SELECT DISTINCT customer_id, t_dat, article_id FROM tx_w WHERE week < {int(weeks)}),
             ids AS (SELECT customer_id, t_dat, row_number() OVER () AS basket_id, count(*) AS size
                     FROM b GROUP BY 1, 2)
        SELECT ids.basket_id, b.article_id
        FROM b JOIN ids USING (customer_id, t_dat)
        WHERE ids.size BETWEEN 2 AND {int(max_basket)}
        """
    )


def copurchase_category_pairs(con: duckdb.DuckDBPyConnection, top: int = 15, min_support: int = 500) -> pl.DataFrame:
    """Product-type pairs co-occurring in the same basket, with lift (needs ``baskets``)."""
    return _pl(
        con,
        f"""
        WITH bt AS (SELECT DISTINCT b.basket_id, a.product_type_name AS pt
                    FROM baskets b JOIN articles a USING (article_id)),
             n AS (SELECT count(DISTINCT basket_id) AS nb FROM bt),
             single AS (SELECT pt, count(*) AS cnt FROM bt GROUP BY 1),
             pairs AS (SELECT x.pt AS a, y.pt AS b, count(*) AS together
                       FROM bt x JOIN bt y ON x.basket_id = y.basket_id AND x.pt < y.pt GROUP BY 1, 2)
        SELECT p.a AS type_a, p.b AS type_b, p.together AS baskets,
               p.together / sa.cnt AS conf_a_to_b,
               p.together * n.nb / (sa.cnt * sb.cnt) AS lift
        FROM pairs p JOIN single sa ON sa.pt = p.a JOIN single sb ON sb.pt = p.b, n
        WHERE p.together >= {int(min_support)}
        ORDER BY p.together DESC LIMIT {int(top)}
        """,
    )


def copurchase_article_pairs(con: duckdb.DuckDBPyConnection, top: int = 15, min_support: int = 200) -> pl.DataFrame:
    """Article pairs bought together, ranked by lift among pairs with enough support (needs ``baskets``)."""
    return _pl(
        con,
        f"""
        WITH n AS (SELECT count(DISTINCT basket_id) AS nb FROM baskets),
             single AS (SELECT article_id, count(*) AS cnt FROM baskets GROUP BY 1),
             pairs AS (SELECT x.article_id AS a, y.article_id AS b, count(*) AS together
                       FROM baskets x JOIN baskets y ON x.basket_id = y.basket_id AND x.article_id < y.article_id
                       GROUP BY 1, 2 HAVING count(*) >= {int(min_support)})
        SELECT p.a AS article_a, aa.prod_name AS name_a, aa.colour_group_name AS colour_a,
               p.b AS article_b, ab.prod_name AS name_b, ab.colour_group_name AS colour_b,
               p.together AS baskets, p.together * n.nb / (sa.cnt * sb.cnt) AS lift,
               aa.product_code = ab.product_code AS same_product
        FROM pairs p
        JOIN single sa ON sa.article_id = p.a JOIN single sb ON sb.article_id = p.b
        JOIN articles aa ON aa.article_id = p.a JOIN articles ab ON ab.article_id = p.b, n
        ORDER BY p.together DESC LIMIT {int(top)}
        """,
    )


def basket_same_product_share(con: duckdb.DuckDBPyConnection) -> float:
    """Share of multi-item baskets containing >= 2 colour/size variants of the same product (needs ``baskets``)."""
    return float(
        con.execute(
            """
            WITH x AS (SELECT b.basket_id, count(*) > count(DISTINCT a.product_code) AS has_variant
                       FROM baskets b JOIN articles a USING (article_id) GROUP BY 1)
            SELECT avg(has_variant::INT) FROM x
            """
        ).fetchall()[0][0]
    )


# --------------------------------------------------------------------------- Q7 channels
def channel_monthly(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    return _pl(
        con,
        """
        SELECT date_trunc('month', t_dat)::DATE AS month,
               avg((sales_channel_id = 2)::INT) AS channel2_share,
               count(*) AS transactions
        FROM transactions GROUP BY 1 ORDER BY 1
        """,
    )


def channel_summary(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    return _pl(
        con,
        """
        WITH b AS (SELECT customer_id, t_dat, sales_channel_id, count(*) AS items, sum(price) AS value
                   FROM transactions GROUP BY 1, 2, 3)
        SELECT sales_channel_id,
               sum(items) AS transactions,
               sum(items) / sum(sum(items)) OVER () AS tx_share,
               sum(value) / sum(items) AS avg_item_price,
               avg(items) AS avg_basket_items,
               avg(value) AS avg_basket_value
        FROM b GROUP BY 1 ORDER BY 1
        """,
    )


def channel_customer_mix(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    return _pl(
        con,
        """
        WITH c AS (SELECT customer_id, bool_or(sales_channel_id = 1) AS c1, bool_or(sales_channel_id = 2) AS c2
                   FROM transactions GROUP BY 1)
        SELECT CASE WHEN c1 AND c2 THEN 'both channels' WHEN c1 THEN 'channel 1 only' ELSE 'channel 2 only' END AS mix,
               count(*) AS customers, count(*) / sum(count(*)) OVER () AS share
        FROM c GROUP BY 1 ORDER BY customers DESC
        """,
    )


def channel_category_mix(con: duckdb.DuckDBPyConnection, level: str = "index_group") -> pl.DataFrame:
    col = CATEGORY_LEVELS[level]
    return _pl(
        con,
        f"""
        SELECT a.{col} AS category, t.sales_channel_id,
               count(*) / sum(count(*)) OVER (PARTITION BY t.sales_channel_id) AS share_within_channel
        FROM transactions t JOIN articles a USING (article_id)
        GROUP BY 1, 2 ORDER BY 1, 2
        """,
    )


# --------------------------------------------------------------------------- price
def price_by_category(
    con: duckdb.DuckDBPyConnection, level: str = "product_group", min_tx: int = 100_000
) -> pl.DataFrame:
    col = CATEGORY_LEVELS[level]
    return _pl(
        con,
        f"""
        SELECT a.{col} AS category, count(*) AS transactions,
               quantile_cont(t.price, 0.1) AS p10, quantile_cont(t.price, 0.25) AS p25,
               median(t.price) AS p50, quantile_cont(t.price, 0.75) AS p75, quantile_cont(t.price, 0.9) AS p90
        FROM transactions t JOIN articles a USING (article_id)
        GROUP BY 1 HAVING count(*) >= {int(min_tx)} ORDER BY p50 DESC
        """,
    )
