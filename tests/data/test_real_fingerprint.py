"""The committed fingerprints must match the data currently on disk (pipeline drift guard)."""

from __future__ import annotations

import json

import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.fingerprint import FINGERPRINT_FILE, compute_fingerprints, raw_checksums

s = get_settings()
REF = s.paths.reports_dir / FINGERPRINT_FILE  # schema 2; data_fingerprint.json is the schema-1 history
V1 = s.paths.reports_dir / "data_fingerprint.json"
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not (REF.exists() and (s.paths.features_dir / "splits").exists()), reason="no built data"),
]


def test_outputs_match_committed_fingerprints():
    expected = json.loads(REF.read_text())
    got = compute_fingerprints(connect(), s)
    assert {k: v for k, v in expected.items() if k != "raw.sha256"} == got


def test_raw_files_unchanged():
    assert json.loads(REF.read_text())["raw.sha256"] == raw_checksums(s)


def test_only_processed_customers_changed_between_schema_1_and_2():
    """Dropping the postal columns must leave every other fingerprint identical to the schema-1 record."""
    v1, v2 = json.loads(V1.read_text()), json.loads(REF.read_text())
    changed = sorted(k for k in v1 if v1[k] != v2.get(k))
    assert changed == ["processed.customers"] and v1["processed.customers"]["rows"] == v2["processed.customers"]["rows"]
