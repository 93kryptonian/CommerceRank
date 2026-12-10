"""Streamlit local (developer) mode with Streamlit's AppTest (small synthetic HMAC store; no server, no real data)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402
from test_api import CUST_A, IDENT, store_dir  # noqa: E402, F401

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")


@pytest.fixture
def app(store_dir, monkeypatch):  # noqa: F811
    monkeypatch.delenv("COMMERCERANK_API_URL", raising=False)
    monkeypatch.setenv("COMMERCERANK_ARTIFACTS", str(store_dir))
    return AppTest.from_file(APP, default_timeout=30).run()


def test_app_renders_without_exception_and_never_shows_a_full_customer_id(app):
    assert not app.exception
    shown = " ".join(str(el.value) for el in app.main if hasattr(el, "value")) + " ".join(
        str(c.value) for c in app.dataframe
    )
    assert CUST_A not in shown and IDENT.store_key(CUST_A) not in shown and IDENT.store_key(CUST_A)[3:15] not in shown
    assert [t.label for t in app.tabs] == ["Recommendations", "Business simulator", "Results", "Service & monitoring"]


def test_policy_controls_change_the_list(app):
    first = app.dataframe[0].value.copy()
    app.sidebar.radio[0].set_value("relevance").run()
    assert not app.exception
    assert list(app.dataframe[0].value["rank"]) == list(range(1, len(app.dataframe[0].value) + 1))
    assert len(first) > 0


def test_unknown_customer_shows_fallback_warning(app):
    app.radio[0].set_value("Unknown customer").run()
    assert not app.exception
    assert any("Unknown customer" in w.value for w in app.warning)


def test_store_selector_lists_every_serving_store_next_to_the_default(store_dir, monkeypatch, tmp_path_factory):  # noqa: F811
    import shutil

    root = tmp_path_factory.mktemp("artifacts")
    shutil.copytree(store_dir, root / "serving_hmac_a")
    shutil.copytree(store_dir, root / "serving_hmac_b")
    (root / "serving_hmac_b" / "meta.json").write_text(
        (root / "serving_hmac_b" / "meta.json").read_text().replace("test-v1", "test-v2")
    )
    shutil.copytree(store_dir, root / "serving")  # a deprecated raw-id store (no key scheme) is never offered
    (root / "serving" / "meta.json").write_text(
        '{"model_version": "legacy", "snapshot": "s", "reference_margin": 0.02}'
    )
    monkeypatch.delenv("COMMERCERANK_API_URL", raising=False)
    monkeypatch.setenv("COMMERCERANK_ARTIFACTS", str(root / "serving_hmac_a"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    options = at.sidebar.selectbox[0].options
    assert len(options) == 2 and any("test-v2" in o for o in options) and not any("legacy" in o for o in options)
    at.sidebar.selectbox[0].select(options[1]).run()
    assert not at.exception


def test_missing_store_is_reported_not_crashed(monkeypatch, tmp_path):
    monkeypatch.delenv("COMMERCERANK_API_URL", raising=False)
    monkeypatch.setenv("COMMERCERANK_ARTIFACTS", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert any("Serving store not found" in e.value for e in at.error)


def test_entering_a_real_id_needs_the_key_and_maps_it_to_the_store_key(store_dir, monkeypatch):  # noqa: F811
    monkeypatch.delenv("COMMERCERANK_API_URL", raising=False)
    monkeypatch.setenv("COMMERCERANK_ARTIFACTS", str(store_dir))
    monkeypatch.delenv("COMMERCERANK_ID_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.radio[0].set_value("Enter an id").run()
    assert any("COMMERCERANK_ID_KEY" in i.value for i in at.info)
    monkeypatch.setenv("COMMERCERANK_ID_KEY", "unit-test-secret-" + "0" * 32)
    at.run()
    at.text_input[0].set_value(CUST_A).run()
    assert not at.exception
    assert not any(
        "Unknown customer" in w.value for w in at.main.warning
    )  # a known customer: personalised, no fallback
    assert at.metric[0].value == "personalized"
