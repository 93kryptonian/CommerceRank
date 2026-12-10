"""In-memory recommendation store loaded from the offline materialisation (``scripts/build_serving_store.py``).

Files in the artifacts directory:
    pool.parquet       per customer the top-N candidates by relevance (sorted by customer_key, rank): scores and business fields
    products.parquet   one row per article: name, type, colour, ... and the synthetic business fields
    fallback.parquet   ordered popularity fallback articles (in stock)
    meta.json          model/data version, policy defaults, counts

Pool rows are keyed by ``customer_key``, never by the raw customer id (P0-8): either ``hk_`` + HMAC-SHA256 of the id with a
secret held outside the store (key scheme ``hmac-sha256``), or an opaque demo id (``demo-opaque``). ``meta.json`` declares the
scheme; a store without one (the deprecated raw-id stores ``artifacts/serving`` and ``serving_v2``) is refused. When
``meta.json`` lists file hashes they are verified at load, and ``/ready`` reports the result.

``meta.json['recommendation_kind']`` is ``model`` (default: ranker scores and calibrated propensities) or ``illustrative``
(the public demo's synthetic personas: a documented rule over catalogue metadata and aggregate popularity, no model
prediction). An illustrative store must use opaque demo ids, carries no propensity, and keeps its rule score in [0, 1] in
``relevance_score``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from commercerank.serving.identity import DEMO_ID_RE, KEY_SCHEMES, SCHEME_HMAC, STORE_KEY_RE

CUSTOMER_ID_RE = re.compile(r"^[0-9a-f]{64}$")
ARTICLE_ID_RE = re.compile(r"^[0-9]{10}$")
KIND_MODEL = "model"
KIND_ILLUSTRATIVE = "illustrative"
STATUS = {"in_stock": 0, "low_stock": 1, "out_of_stock": 2}
POOL_COLUMNS = [
    "customer_key",
    "article_idx",
    "relevance_score",
    "propensity",
    "unit_margin",
    "promotion_flag",
    "inventory_status",
    "product_code_idx",
    "product_type_no",
]


@dataclass
class Store:
    meta: dict[str, Any]
    offsets: dict[str, tuple[int, int]]  # customer_key -> (start, end) rows in the pool arrays
    pool: dict[str, np.ndarray]
    article_ids: list[str]  # indexed by article_idx
    products: dict[str, dict[str, Any]]  # article_id -> record
    fallback: list[dict[str, Any]]
    key_scheme: str = SCHEME_HMAC
    manifest_verified: bool = False
    kind: str = KIND_MODEL

    @property
    def illustrative(self) -> bool:
        return self.kind == KIND_ILLUSTRATIVE

    @property
    def n_customers(self) -> int:
        return len(self.offsets)

    def has_customer(self, customer_key: str) -> bool:
        return customer_key in self.offsets

    def customer_pool(self, customer_key: str) -> dict[str, np.ndarray]:
        a, b = self.offsets[customer_key]
        return {k: v[a:b] for k, v in self.pool.items()}


def file_digest(path: Path) -> str:
    """Short content hash used in ``meta.json['files']`` (first 16 hex characters of SHA-256)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def verify_manifest(directory: Path, meta: dict[str, Any]) -> bool:
    """True when ``meta['files']`` lists hashes and every one matches; raises on a mismatch; False when none are listed."""
    files = meta.get("files") or {}
    for name, digest in files.items():
        if file_digest(directory / name) != digest:
            raise ValueError(f"store file {name} does not match the hash in meta.json")
    return bool(files)


def load_store(directory: Path) -> Store:
    meta = json.loads((directory / "meta.json").read_text())
    absent = {"model_version", "snapshot", "reference_margin"} - set(meta)
    if absent:
        raise ValueError(f"meta.json misses keys: {sorted(absent)}")
    scheme = meta.get("key_scheme")
    if scheme not in KEY_SCHEMES:
        raise ValueError(
            f"store at {directory.name} has key_scheme={scheme!r}; only {KEY_SCHEMES} are served "
            "(raw-id stores are deprecated, see DEPRECATED.md)"
        )
    kind = meta.get("recommendation_kind", KIND_MODEL)
    if kind not in (KIND_MODEL, KIND_ILLUSTRATIVE):
        raise ValueError(f"unknown recommendation_kind {kind!r}")
    if kind == KIND_ILLUSTRATIVE and scheme == SCHEME_HMAC:
        raise ValueError("an illustrative store must use opaque demo ids, not customer keys")
    verified = verify_manifest(directory, meta)
    df = pl.read_parquet(directory / "pool.parquet")
    missing = set(POOL_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"pool.parquet misses columns: {sorted(missing)}")
    key_re = STORE_KEY_RE if scheme == SCHEME_HMAC else DEMO_ID_RE
    if (
        df.height
        and not df["customer_key"].unique().map_elements(lambda k: bool(key_re.match(k)), return_dtype=pl.Boolean).all()
    ):
        raise ValueError(f"pool.parquet has customer keys that do not follow the {scheme} format")
    ids = df["customer_key"].to_numpy()
    if len(ids) and not (ids[:-1] <= ids[1:]).all():
        raise ValueError("pool.parquet must be sorted by customer_key")
    starts = (
        df.with_row_index("row")
        .group_by("customer_key", maintain_order=True)
        .agg(pl.col("row").first().alias("a"), pl.len().alias("n"))
    )
    offsets = {
        c: (int(a), int(a + n)) for c, a, n in zip(starts["customer_key"], starts["a"], starts["n"], strict=True)
    }
    if sum(b - a for a, b in offsets.values()) != df.height:
        raise ValueError("pool.parquet rows of one customer must be contiguous")
    bad_status = set(df["inventory_status"].unique().to_list()) - set(STATUS)
    if bad_status:
        raise ValueError(f"unknown inventory_status values in pool.parquet: {sorted(bad_status)}")
    code = {"inventory_status": df["inventory_status"].replace_strict(STATUS, return_dtype=pl.Int8).to_numpy()}
    pool = {
        "article_idx": df["article_idx"].to_numpy().astype(np.int32),
        "relevance_score": df["relevance_score"].to_numpy().astype(np.float32),
        "propensity": df["propensity"].to_numpy().astype(np.float64),
        "unit_margin": df["unit_margin"].to_numpy().astype(np.float64),
        "promo": df["promotion_flag"].to_numpy().astype(bool),
        "status": code["inventory_status"],
        "code": df["product_code_idx"].to_numpy().astype(np.int32),
        "type": df["product_type_no"].to_numpy().astype(np.int32),
    }
    prod = pl.read_parquet(directory / "products.parquet")
    unknown = set(df["article_idx"].unique().to_list()) - set(prod["article_idx"].to_list())
    if unknown:  # fail at start-up, not with a 500 on some later request
        raise ValueError(f"pool.parquet references {len(unknown)} articles that are missing from products.parquet")
    if df.group_by("customer_key", "article_idx").len()["len"].max() > 1:
        raise ValueError("pool.parquet contains duplicate candidates for a customer")
    if kind == KIND_ILLUSTRATIVE:
        if df["propensity"].is_not_null().any():
            raise ValueError("an illustrative store must not carry propensities (they would read as model predictions)")
        if len(df) and not ((df["relevance_score"] >= 0) & (df["relevance_score"] <= 1)).all():
            raise ValueError("illustrative scores must lie in [0, 1]")
    elif len(df) and not ((df["propensity"] >= 0) & (df["propensity"] <= 1)).all():
        raise ValueError("propensity must lie in [0, 1]")
    products = {r["article_id"]: r for r in prod.to_dicts()}
    article_ids = [""] * (int(prod["article_idx"].max()) + 1)
    for r in prod.select("article_idx", "article_id").iter_rows():
        article_ids[r[0]] = r[1]
    fallback = pl.read_parquet(directory / "fallback.parquet").sort("rank").to_dicts()
    return Store(meta=meta, offsets=offsets, pool=pool, article_ids=article_ids, products=products, fallback=fallback,
                 key_scheme=scheme, manifest_verified=verified, kind=kind)  # fmt: skip
