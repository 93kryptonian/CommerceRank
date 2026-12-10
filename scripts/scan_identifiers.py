"""Leak scan (P0-8 / J7): look for real customer identifiers and secrets in files, directories, tar archives or stdin.

    uv run python scripts/scan_identifiers.py PATH [PATH ...] [--tar ARCHIVE] [--stdin-label LABEL] [--secret-env VAR ...]

What it looks for:
  raw-id      64-hex tokens that are a real customer_id (data/processed/customers.parquet) or a real postal code
              (data/interim customers). Exact set membership, so there are no false positives from other hashes.
  legacy-8hex 8-hex tokens equal to sha256(customer_id)[:8] for some real customer (the old unsalted log pseudonym).
              With 1.37M customers a random 8-hex token matches with probability ~0.03%, so every hit is listed by file for
              review in context. Hits inside installed third-party packages (site-packages, e.g. numeric test data
              shipped in the scipy wheel) or binary files are chance collisions with code we did not write: they are
              listed separately and do not fail the scan.
  secret      the exact value of each environment variable named with --secret-env (the value is never printed).

Output: counts and file paths only, never a token or a secret. Exit code 1 if any raw-id or secret is found, or a
legacy-8hex token is found in a text file; 0 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tarfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import polars as pl

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_interim_views

HEX64 = re.compile(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
HEX8 = re.compile(rb"(?<![0-9A-Za-z])[0-9a-f]{8}(?![0-9A-Za-z])")
MAX_BYTES = 300 * 1024 * 1024
BINARY_SUFFIXES = (
    ".so",
    ".pyc",
    ".dylib",
    ".a",
    ".o",
    ".whl",
    ".zip",
    ".gz",
    ".png",
    ".jpg",
    ".ttf",
    ".woff",
    ".woff2",
    ".parquet",
)


def reference_sets() -> tuple[set[bytes], set[bytes]]:
    s = get_settings()
    ids = pl.read_parquet(s.processed_customers, columns=["customer_id"])["customer_id"].to_list()
    con = connect()
    register_interim_views(con, s)
    postal = [
        r[0] for r in con.execute("SELECT DISTINCT postal_code FROM customers WHERE postal_code IS NOT NULL").fetchall()
    ]
    raw = {x.encode() for x in ids} | {x.encode() for x in postal}
    legacy = {hashlib.sha256(x.encode()).hexdigest()[:8].encode() for x in ids}
    return raw, legacy


def iter_paths(paths: list[Path]) -> Iterator[tuple[str, bytes]]:
    for p in paths:
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and not f.is_symlink())
        for f in files:
            if f.stat().st_size <= MAX_BYTES:
                yield str(f), f.read_bytes()


def iter_tar(archive: Path) -> Iterator[tuple[str, bytes]]:
    with tarfile.open(archive, "r:*") as tf:
        for m in tf:
            if m.isfile() and m.size <= MAX_BYTES:
                fh = tf.extractfile(m)
                if fh is not None:
                    yield f"{archive.name}:{m.name}", fh.read()


def is_binary(name: str, data: bytes) -> bool:
    return name.endswith(BINARY_SUFFIXES) or b"\x00" in data[:4096]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--tar", action="append", type=Path, default=[])
    ap.add_argument("--stdin-label", help="also scan standard input under this label (e.g. container logs)")
    ap.add_argument(
        "--secret-env", action="append", default=[], help="name of an environment variable whose value must not appear"
    )
    ap.add_argument("--label", default="scan")
    a = ap.parse_args(argv)
    raw, legacy = reference_sets()
    secrets = {name: os.environ[name].encode() for name in a.secret_env if os.environ.get(name)}
    sources: list[Iterator[tuple[str, bytes]]] = [iter_paths(a.paths), *(iter_tar(t) for t in a.tar)]
    if a.stdin_label:
        sources.append(iter([(a.stdin_label, sys.stdin.buffer.read())]))
    files = 0
    hits: dict[str, Counter[str]] = {"raw_id": Counter(), "legacy_8hex_text": Counter(), "legacy_8hex_third_party_or_binary": Counter(),
                                     "secret": Counter()}  # fmt: skip
    for src in sources:
        for name, data in src:
            files += 1
            for tok in HEX64.findall(data):
                if tok in raw:
                    hits["raw_id"][name] += 1
            leg = sum(1 for tok in HEX8.findall(data) if tok in legacy)
            if leg:
                third = is_binary(name, data) or "site-packages/" in name or "dist-packages/" in name
                hits["legacy_8hex_third_party_or_binary" if third else "legacy_8hex_text"][name] += leg
            for var, value in secrets.items():
                if value in data:
                    hits["secret"][f"{name} ({var})"] += 1
    summary = {
        "label": a.label, "files_scanned": files, "reference": {"customer_ids_and_postal_codes": len(raw), "legacy_pseudonyms": len(legacy)},
        "secrets_checked": sorted(secrets), **{k: {"total": sum(v.values()), "files": dict(v.most_common(50))} for k, v in hits.items()},
    }  # fmt: skip
    print(json.dumps(summary, indent=2))
    failed = bool(hits["raw_id"] or hits["secret"] or hits["legacy_8hex_text"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    sys.exit(main())
