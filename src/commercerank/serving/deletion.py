"""Category A of the partial deletion procedure (docs/deployment.md): what the application itself can delete.

Covered here:
    - a customer's rows in an HMAC-keyed serving store (``pool.parquet``); ``meta.json`` counts and hashes are updated;
    - the customer's lines in application log files that carry the keyed ``customer_ref``.
A running API keeps its store in memory: restart or redeploy it after a deletion so the rows leave memory too.

Not covered (categories B to D, documented): raw and interim data, the processed id mapping, features, candidates,
scores, reports, deprecated stores, model weights, Docker-engine logs, OS backups. This is never a complete deletion.
The raw id is only used to derive the store key and log reference with the secret; it is never written or printed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from commercerank.serving.identity import SCHEME_HMAC, IdentityKey
from commercerank.serving.store import file_digest


@dataclass(frozen=True)
class DeletionResult:
    pool_rows_removed: int
    log_lines_removed: dict[str, int]

    @property
    def found(self) -> bool:
        return self.pool_rows_removed > 0 or any(self.log_lines_removed.values())


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def delete_from_store(store_dir: Path, customer_key: str, dry_run: bool = False) -> int:
    """Remove one customer's pool rows; returns the number of rows removed (0 if the key is absent)."""
    meta = json.loads((store_dir / "meta.json").read_text())
    if meta.get("key_scheme") != SCHEME_HMAC:
        raise ValueError("deletion runs only on HMAC-keyed stores; deprecated raw-id stores are category B")
    pool = pl.read_parquet(store_dir / "pool.parquet")
    keep = pool.filter(pl.col("customer_key") != customer_key)
    removed = pool.height - keep.height
    if removed == 0 or dry_run:
        return removed
    tmp = store_dir / "pool.parquet.tmp"
    keep.write_parquet(tmp, compression="zstd")
    os.replace(tmp, store_dir / "pool.parquet")
    meta["customers"] = int(keep["customer_key"].n_unique())
    meta["pool_rows"] = keep.height
    meta["files"] = {p.name: file_digest(p) for p in sorted(store_dir.glob("*.parquet"))}
    meta["deletions_applied"] = int(meta.get("deletions_applied", 0)) + 1  # a count only, no key or date per customer
    _atomic_write_text(store_dir / "meta.json", json.dumps(meta, indent=2) + "\n")
    return removed


def purge_log_lines(log_path: Path, customer_ref: str, dry_run: bool = False) -> int:
    """Remove every line that carries ``customer_ref=<ref>``; returns the number of lines removed."""
    needle = f"customer_ref={customer_ref}"
    lines = log_path.read_text().splitlines(keepends=True)
    keep = [ln for ln in lines if needle not in ln]
    removed = len(lines) - len(keep)
    if removed and not dry_run:
        _atomic_write_text(log_path, "".join(keep))
    return removed


def delete_customer(
    customer_id: str, ident: IdentityKey, stores: list[Path], logs: list[Path], dry_run: bool = False
) -> DeletionResult:
    key, ref = ident.store_key(customer_id), ident.log_ref(customer_id)
    rows = sum(delete_from_store(d, key, dry_run) for d in stores)
    return DeletionResult(rows, {str(p): purge_log_lines(p, ref, dry_run) for p in logs})
