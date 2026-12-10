"""Partial deletion procedure, CATEGORY A ONLY (fixture store and log): the application-deletable copies.

Categories B-D (raw/interim data, processed mapping, features, scores, reports, deprecated stores, model weights, Docker logs,
backups) are outside this test by design; docs/deployment.md documents them.
"""

from __future__ import annotations

import io
import json
import shutil

import pytest
from fastapi.testclient import TestClient
from test_api import CUST_A, CUST_C, IDENT, store_dir  # noqa: F401

from commercerank.serving.app import create_app
from commercerank.serving.deletion import delete_customer, delete_from_store
from commercerank.serving.store import load_store


def test_category_a_deletion_removes_pool_rows_and_log_lines_and_leaves_others(store_dir, tmp_path, capsys):  # noqa: F811
    # write an application log the way the API writes it (stdout captured to a file)
    with TestClient(create_app(store_dir, identity=IDENT)) as c:
        c.get(f"/recommendations/{CUST_A}")
        c.get(f"/recommendations/{CUST_C}")
    log = tmp_path / "app.log"
    log.write_text(capsys.readouterr().out)
    ref_a, ref_c = IDENT.log_ref(CUST_A), IDENT.log_ref(CUST_C)
    assert ref_a in log.read_text() and ref_c in log.read_text()
    before = load_store(store_dir)

    res = delete_customer(CUST_A, IDENT, [store_dir], [log])

    after = load_store(store_dir)  # still loads: manifest hashes were rewritten
    assert res.pool_rows_removed == 8 and res.log_lines_removed[str(log)] == 1
    assert not after.has_customer(IDENT.store_key(CUST_A)) and after.has_customer(IDENT.store_key(CUST_C))
    assert after.n_customers == before.n_customers - 1 and after.manifest_verified
    assert ref_a not in log.read_text() and ref_c in log.read_text()  # other customers' lines untouched
    meta = json.loads((store_dir / "meta.json").read_text())
    assert (
        meta["deletions_applied"] == 1
        and CUST_A not in json.dumps(meta)
        and IDENT.store_key(CUST_A) not in json.dumps(meta)
    )
    # after a restart the API serves the fallback for the deleted customer
    with TestClient(create_app(store_dir, identity=IDENT)) as c:
        assert c.get(f"/recommendations/{CUST_A}").json()["personalized"] is False


def test_dry_run_changes_nothing(store_dir, tmp_path):  # noqa: F811
    copy = tmp_path / "s"
    shutil.copytree(store_dir, copy)
    before = (copy / "pool.parquet").read_bytes()
    assert delete_from_store(copy, IDENT.store_key(CUST_A), dry_run=True) == 8
    assert (copy / "pool.parquet").read_bytes() == before


def test_deletion_refuses_a_store_without_the_hmac_scheme(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"model_version": "x"}))
    with pytest.raises(ValueError, match="HMAC-keyed"):
        delete_from_store(tmp_path, "hk_" + "0" * 64)


def test_cli_reads_the_id_from_stdin_and_prints_counts_only(store_dir, monkeypatch, capsys):  # noqa: F811
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import delete_customer as cli

    monkeypatch.setenv("COMMERCERANK_ID_KEY", "unit-test-secret-" + "0" * 32)
    monkeypatch.setattr("sys.stdin", io.StringIO(CUST_A + "\n"))
    assert cli.main(["--store", str(store_dir)]) == 0
    out = capsys.readouterr().out
    assert "removed: 8 pool rows" in out and CUST_A not in out and IDENT.store_key(CUST_A) not in out
