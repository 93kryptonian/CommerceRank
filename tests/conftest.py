from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from commercerank.data.ingest import register_raw_views

# Synthetic fixtures only — no real customer data in the test suite.
TX = """t_dat,customer_id,article_id,price,sales_channel_id
2019-12-30,c1,0108775015,0.05,2
2019-12-30,c1,0108775015,0.05,2
2020-01-02,c2,0108775044,0.03,1
2020-01-15,c3,0999999999,0.02,2
"""
CUST = """customer_id,FN,Active,club_member_status,fashion_news_frequency,age,postal_code
c1,1.0,1.0,ACTIVE,Regularly,25,p1
c2,,,ACTIVE,NONE,,p2
c4,,,PRE-CREATE,NONE,61,p3
"""
ART_HEADER = (
    "article_id,product_code,prod_name,product_type_no,product_type_name,product_group_name,"
    "graphical_appearance_no,graphical_appearance_name,colour_group_code,colour_group_name,"
    "perceived_colour_value_id,perceived_colour_value_name,perceived_colour_master_id,"
    "perceived_colour_master_name,department_no,department_name,index_code,index_name,"
    "index_group_no,index_group_name,section_no,section_name,garment_group_no,garment_group_name,"
    "detail_desc"
)
ART_ROWS = [
    "0108775015,0108775,Strap top,253,Vest top,Garment Upper body,1010016,Solid,09,Black,4,Dark,5,"
    "Black,1676,Jersey Basic,A,Ladieswear,1,Ladieswear,16,Womens Everyday Basics,1002,Jersey Basic,"
    '"Jersey top, narrow straps."',
    "0108775044,0108775,Strap top,253,Vest top,Garment Upper body,1010016,Solid,10,White,3,Light,9,"
    "White,1676,Jersey Basic,A,Ladieswear,1,Ladieswear,16,Womens Everyday Basics,1002,Jersey Basic,",
]


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    (tmp_path / "transactions_train.csv").write_text(TX)
    (tmp_path / "customers.csv").write_text(CUST)
    (tmp_path / "articles.csv").write_text(ART_HEADER + "\n" + "\n".join(ART_ROWS) + "\n")
    return tmp_path


@pytest.fixture
def con(raw_dir: Path) -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    register_raw_views(
        c,
        {
            "transactions": raw_dir / "transactions_train.csv",
            "customers": raw_dir / "customers.csv",
            "articles": raw_dir / "articles.csv",
        },
    )
    return c


@pytest.fixture(scope="session")
def real_hmac_store():
    """The real HMAC-keyed store (data tests only): (directory, identity key, raw id -> store key for a 400-customer sample).

    Skipped unless ``COMMERCERANK_ID_KEY`` is set and ``artifacts/serving_hmac_none`` was built with that key. Raw ids stay in
    memory: tests never print them, and assertion messages carry counts only.
    """
    import json as _json

    import polars as pl

    from commercerank.config import get_settings
    from commercerank.serving.identity import IdentityKey

    s = get_settings()
    store = s.paths.artifacts_dir / "serving_hmac_none"
    ident = IdentityKey.from_env(required=False)
    if ident is None or not (store / "meta.json").exists():
        pytest.skip("HMAC store or COMMERCERANK_ID_KEY not available")
    if _json.loads((store / "meta.json").read_text()).get("key_id") != ident.key_id:
        pytest.skip("the HMAC store was built with a different key")
    keys = set(pl.read_parquet(store / "pool.parquet", columns=["customer_key"])["customer_key"].unique().to_list())
    ids = pl.read_parquet(s.processed_customers, columns=["customer_idx", "customer_id"]).filter(
        pl.col("customer_idx") % 2 == 1
    )
    pairs = sorted((k, c) for c in ids["customer_id"].to_list() if (k := ident.store_key(c)) in keys)
    sample = pairs[:: max(1, len(pairs) // 400)][:400]
    return store, ident, {c: k for k, c in sample}
