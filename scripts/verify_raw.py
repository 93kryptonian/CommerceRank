"""Verify raw dataset integrity: presence, size, header, SHA-256 -> reports/raw_manifest.json."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from commercerank.config import get_settings
from commercerank.data.schemas import RAW_SCHEMAS
from commercerank.utils.logging import get_logger

log = get_logger()


def sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    s = get_settings()
    manifest: dict = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {}}
    ok = True
    for table, schema in RAW_SCHEMAS.items():
        path = s.raw_path(table)
        if not path.exists():
            log.error("missing raw file", table=table, path=str(path))
            ok = False
            continue
        with path.open() as f:
            header = f.readline().strip().split(",")
        header_ok = header == list(schema)
        ok &= header_ok
        t0 = time.time()
        digest = sha256(path)
        manifest["files"][table] = {
            "file": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": digest,
            "header_matches_schema": header_ok,
        }
        log.info(
            "verified",
            table=table,
            size_mb=round(path.stat().st_size / 2**20, 1),
            header_ok=header_ok,
            secs=round(time.time() - t0, 1),
        )
    out = s.paths.reports_dir / "raw_manifest.json"
    out.write_text(json.dumps(manifest, indent=2))
    log.info("manifest written", path=str(out))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
