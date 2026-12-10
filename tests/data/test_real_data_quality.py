"""Quality gate on the real processed dataset (skipped when data is absent, e.g. in CI)."""

from __future__ import annotations

import pytest

from commercerank.config import get_settings
from commercerank.data.db import connect
from commercerank.data.ingest import register_interim_views
from commercerank.data.quality import load_quality_config, run_checks

s = get_settings()
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not s.interim_articles.exists(), reason="interim dataset not available"),
]


def test_no_failing_quality_rules():
    con = connect()
    register_interim_views(con, s)
    failed = [
        r.id
        for r in run_checks(con, load_quality_config(), {t: t for t in ("transactions", "customers", "articles")})
        if r.status == "fail"
    ]
    assert failed == []
