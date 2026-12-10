"""Write content fingerprints of all pipeline outputs -> reports/data_fingerprint_v2.json (processed schema 2).

reports/data_fingerprint.json is the schema-1 record and is kept as history.
"""

from __future__ import annotations

import json

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.fingerprint import FINGERPRINT_FILE, compute_fingerprints, raw_checksums


def main() -> None:
    s = get_settings()
    out = compute_fingerprints(connect(), s)
    out["raw.sha256"] = raw_checksums(s)
    path = s.paths.reports_dir / FINGERPRINT_FILE
    path.write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"{len(out)} fingerprints -> {path}")


if __name__ == "__main__":
    main()
