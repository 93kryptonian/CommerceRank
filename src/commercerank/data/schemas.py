"""Explicit raw CSV schemas (DuckDB types).

Identifiers are kept as VARCHAR on purpose:
- ``article_id`` / ``product_code`` have leading zeros ("0108775015") that integer
  parsing would silently destroy.
- ``customer_id`` / ``postal_code`` are 64-char hashes.
"""

from __future__ import annotations

TRANSACTIONS_SCHEMA: dict[str, str] = {
    "t_dat": "DATE",
    "customer_id": "VARCHAR",
    "article_id": "VARCHAR",
    "price": "DOUBLE",
    "sales_channel_id": "TINYINT",
}

CUSTOMERS_SCHEMA: dict[str, str] = {
    "customer_id": "VARCHAR",
    "FN": "DOUBLE",
    "Active": "DOUBLE",
    "club_member_status": "VARCHAR",
    "fashion_news_frequency": "VARCHAR",
    "age": "SMALLINT",
    "postal_code": "VARCHAR",
}

ARTICLES_SCHEMA: dict[str, str] = {
    "article_id": "VARCHAR",
    "product_code": "VARCHAR",
    "prod_name": "VARCHAR",
    "product_type_no": "INTEGER",
    "product_type_name": "VARCHAR",
    "product_group_name": "VARCHAR",
    "graphical_appearance_no": "INTEGER",
    "graphical_appearance_name": "VARCHAR",
    "colour_group_code": "INTEGER",
    "colour_group_name": "VARCHAR",
    "perceived_colour_value_id": "INTEGER",
    "perceived_colour_value_name": "VARCHAR",
    "perceived_colour_master_id": "INTEGER",
    "perceived_colour_master_name": "VARCHAR",
    "department_no": "INTEGER",
    "department_name": "VARCHAR",
    "index_code": "VARCHAR",
    "index_name": "VARCHAR",
    "index_group_no": "INTEGER",
    "index_group_name": "VARCHAR",
    "section_no": "INTEGER",
    "section_name": "VARCHAR",
    "garment_group_no": "INTEGER",
    "garment_group_name": "VARCHAR",
    "detail_desc": "VARCHAR",
}

RAW_SCHEMAS: dict[str, dict[str, str]] = {
    "transactions": TRANSACTIONS_SCHEMA,
    "customers": CUSTOMERS_SCHEMA,
    "articles": ARTICLES_SCHEMA,
}

# Primary keys used by integrity checks (transactions intentionally has none:
# identical customer/article/date rows are legitimate repeat purchases).
PRIMARY_KEYS: dict[str, str | None] = {
    "transactions": None,
    "customers": "customer_id",
    "articles": "article_id",
}
