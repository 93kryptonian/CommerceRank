"""Streamlit CLIENT mode against a live FastAPI demo-mode server (uvicorn in a thread, synthetic demo store and extracts).

AppTest is not a browser: this is the in-process journey (identity -> API -> rendered list), the error path and hostile
metadata. The real-browser journey through Docker Compose is scripts/e2e_browser_smoke.py.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from pathlib import Path

import polars as pl
import pytest

pytest.importorskip("streamlit")
import uvicorn  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402
from test_api import COLS, POOL_A, article_id  # noqa: E402

from commercerank.serving.app import create_app  # noqa: E402
from commercerank.serving.identity import SCHEME_DEMO  # noqa: E402
from commercerank.serving.store import file_digest  # noqa: E402

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")
API_KEY = "client-test-key-" + "k" * 24
HOSTILE = "<script>alert(1)</script> **bold** [link](http://x)"
LONG = "Very long article name " * 12


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def demo_store(d: Path) -> Path:
    """A synthetic-persona store like the real public one: recommendation kind ``illustrative``, rule score in [0, 1], no propensity."""
    d.mkdir()
    rows = [("demo-01", rank, r[0], r[1] / 10, None, *r[3:]) for rank, r in enumerate(POOL_A, 1)]
    pl.DataFrame(rows, schema=["customer_key", *COLS], orient="row", schema_overrides={"propensity": pl.Float64}).write_parquet(
        d / "pool.parquet"
    )  # fmt: skip
    names = {1: HOSTILE, 2: LONG}
    prod = [
        {"article_idx": i, "article_id": article_id(i), "prod_name": names.get(i, f"Item {i}"), "product_type_name": None if i == 3 else "Trousers",
         "product_group_name": "Garment Lower body", "department_name": "D", "colour_group_name": None if i == 3 else "Black", "list_price": 0.03,
         "unit_margin": 0.02, "estimated_margin_rate": 0.5, "promotion_flag": False, "inventory_status": "in_stock", "business_priority": 2}
        for i in range(1, 10)
    ]  # fmt: skip
    pl.DataFrame(prod).write_parquet(d / "products.parquet")
    pl.DataFrame({"rank": [1, 2], "article_id": [article_id(9), article_id(8)], "name": ["Item 9", "Item 8"], "product_type": ["T", "T"], "colour": ["Black", None]}).write_parquet(
        d / "fallback.parquet"
    )  # fmt: skip
    meta = {"model_version": "persona-rule-test", "snapshot": "w01 (data as of 2020-09-08)", "reference_margin": 0.02, "key_scheme": SCHEME_DEMO,
            "recommendation_kind": "illustrative", "demo_ids": ["demo-01", "demo-new"], "built_at": "2026-12-03T00:00:00", "files": {p.name: file_digest(p) for p in sorted(d.glob("*.parquet"))}}  # fmt: skip
    (d / "meta.json").write_text(json.dumps(meta))
    return d


def extracts(d: Path) -> Path:
    """Synthetic extracts with the schema scripts/build_demo_bundle.py writes (values are made up for the test)."""
    d.mkdir()
    src = {"path": "reports/x.json", "sha256": "0" * 64}
    ci = {"relative": 0.01, "ci_low": 0.0, "ci_high": 0.02, "significant": True}
    docs = {
        "retrieval": {"values": {"recall_200": 0.2, "recall_100": 0.14, "candidates_per_customer": 200.0, "quotas": {"als": 25, "popularity": 100},
                                 "label_pairs": 10, "reachable_share": 0.18, "unreachable_share": 0.82, "hit_by_source": {"als": 0.07, "popularity": 0.12},
                                 "hit_only_by_source": {"als": 0.01, "popularity": 0.06}, "hit_by_multiple": 0.07, "recall_200_by_segment": {"active": 0.24}}},
        "ranking": {"values": {"decision": "INCONCLUSIVE", "promotion_performed": False,
                               "overall": {"n": 100, "mean_diff": -0.0003, "ci_low": -0.0006, "ci_high": -0.0001, "tolerance": 0.0005, "status": "INCONCLUSIVE"},
                               "segments": {"active": {"n": 50, "candidate_map": 0.05, "champion_map": 0.05, "ci_low": -0.001, "ci_high": 0.001, "status": "PASS"}},
                               "seed_map": {"candidate": [0.03, 0.03, 0.03], "champion": [0.03, 0.03, 0.03]}, "coverage_min_ratio": 0.99}},
        "attribution": {"values": {"map_12_mean": {"none": 0.034, "v1-full": 0.035}, "diff_vs_v1_full": {"none": {"mean_diff": -0.0003, "ci_low": -0.0005, "ci_high": -0.0001}}}},
        "business": {"synthetic": True, "values": {"availability_vs_relevance_only": {"map": ci, "hits": ci, "margin": ci},
                                                   "frontier_vs_fair_baseline": {"0.0": {"map": ci, "hits": ci, "margin": ci}, "0.5": {"map": ci, "hits": ci, "margin": ci}}}},
        "drift": {"values": {"counts": {"stable": 1, "moderate": 0, "major": 0, "unusual": 0}}},
        "protocol": {"values": {"version": "1.0", "selection_customers": 10, "reporting_customers": 10, "seeds": [42, 43, 44], "spent_folds": ["w00_test"]}},
    }  # fmt: skip
    for name, doc in docs.items():
        (d / f"{name}.json").write_text(
            json.dumps(
                {
                    "id": name,
                    "title": name,
                    "synthetic": False,
                    "population": "test",
                    "source": src,
                    "notes": ["note"],
                    **doc,
                }
            )
        )
    (d / "index.json").write_text(json.dumps({
        "extracts": sorted(docs), "measured_model": "none s42 (test)",
        "population": {"disclosure": "The 1 demo personas are synthetic (hand-written taste profiles, not customers), and their lists are illustrative."},
        "demo_profiles": {"demo-01": {"name": "Test persona", "description": "Trousers", "label": "Test persona (synthetic persona)"},
                          "demo-new": {"name": "New visitor", "description": "fallback", "label": "New visitor (popularity fallback)"}},
    }))  # fmt: skip
    return d


@pytest.fixture(scope="module")
def live_api(tmp_path_factory):
    root = tmp_path_factory.mktemp("client")
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(demo_store(root / "store"), mode="demo", api_key=API_KEY),
            host="127.0.0.1",
            port=port,
            log_level="error",
        )
    )
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5)
            break
        except OSError:
            time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", extracts(root / "analytics")
    server.should_exit = True
    t.join(timeout=5)


def run_app(monkeypatch, url: str, analytics: Path) -> AppTest:
    monkeypatch.setenv("COMMERCERANK_API_URL", url)
    monkeypatch.setenv("COMMERCERANK_API_KEY", API_KEY)
    monkeypatch.setenv("COMMERCERANK_ANALYTICS", str(analytics))
    return AppTest.from_file(APP, default_timeout=30).run()


def api_ids(url: str, demo_id: str) -> list[str]:
    req = urllib.request.Request(
        f"{url}/recommendations/{demo_id}?top_k=12&strategy=balanced&margin_weight=0.5", headers={"X-API-Key": API_KEY}
    )
    return [r["article_id"] for r in json.loads(urllib.request.urlopen(req).read())["recommendations"]]


def shown_text(at: AppTest) -> str:
    return " ".join(str(getattr(el, "value", "")) for el in at.main) + " ".join(
        str(e.value) for e in [*at.markdown, *at.caption]
    )


def test_journey_shows_exactly_the_api_list_in_order(live_api, monkeypatch):
    url, analytics = live_api
    at = run_app(monkeypatch, url, analytics)
    assert not at.exception
    table = next(d.value for d in at.dataframe if "article_id" in getattr(d.value, "columns", []))  # the ranked list
    assert list(table["article_id"]) == api_ids(url, "demo-01") and list(table["rank"]) == list(
        range(1, len(table) + 1)
    )


def visible_text(elements) -> str:
    """All user-visible strings of a group of elements (a tab or the sidebar), including widget labels and help texts."""
    parts: list[str] = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "subheader", "header", "title", "text"):
        parts += [str(e.value) for e in getattr(elements, kind, [])]
    for kind in ("selectbox", "radio", "slider", "button"):
        parts += [str(getattr(e, "label", "")) for e in getattr(elements, kind, [])]
    return " ".join(parts)


def test_one_shared_footer_carries_the_disclosure_and_the_product_screens_do_not_repeat_it(live_api, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(APP).parent))
    from ui_demo import FOOTER

    url, analytics = live_api
    at = run_app(monkeypatch, url, analytics)
    assert not at.exception
    assert [c.value for c in at.caption].count(FOOTER) == 1  # exactly one footer, shared by both tabs
    assert FOOTER.startswith("Portfolio demonstration") and "synthetic personas and rule-based logic" in FOOTER
    title_caption = at.caption[
        0
    ].value  # the line under the page title; later captions belong to the tabs or are the footer
    product = " ".join(
        [visible_text(at.tabs[0]), visible_text(at.sidebar), title_caption, *(e.value for e in at.title)]
    ).lower()
    for word in ("demo", "illustrative", "synthetic"):
        assert word not in product, f"{word!r} appears on the product screens"
    assert any(h.value == "Recommended for this profile" for h in at.subheader)
    assert not any(h.value.lower().startswith("illustrative") for h in at.subheader)


def test_persona_lists_show_no_propensity_and_no_ranker_claim(live_api, monkeypatch):
    url, analytics = live_api
    at = run_app(monkeypatch, url, analytics)
    table = next(d.value for d in at.dataframe if "article_id" in getattr(d.value, "columns", []))
    assert "rule position" in table.columns and "ranker position" not in table.columns
    why = next(d.value for d in at.dataframe if "signal" in getattr(d.value, "columns", []))
    rows = dict(zip(why["signal"], why["value"], strict=True))
    assert "Match score (0-1)" in rows and not any("ropensity" in k or "anker" in k for k in rows)
    selector = at.selectbox[0]  # the profile names are shown, not the opaque ids
    assert selector.label == "Customer profile" and selector.value == "demo-01"
    assert selector.options == ["Test persona", "New visitor"]


def test_the_technical_view_keeps_the_synthetic_and_measured_distinctions(live_api, monkeypatch):
    url, analytics = live_api
    at = run_app(monkeypatch, url, analytics)
    text = visible_text(at.tabs[1]).lower()
    assert "rule-based lists for synthetic personas" in text and "measured results below are the trained ranker" in text
    assert any("synthetic" in w.value for w in at.warning)  # section 6 keeps its warning
    assert any(h.value.startswith("6. Business trade-offs (synthetic)") for h in at.subheader)


def test_hostile_long_and_missing_metadata_are_shown_as_safe_text(live_api, monkeypatch):
    url, analytics = live_api
    at = run_app(monkeypatch, url, analytics)
    md = " ".join(m.value for m in at.markdown)
    assert not at.exception
    assert "<script>" not in md and "\\<script\\>" in md  # escaped Markdown; the app never enables raw HTML
    assert "**bold**" not in md and LONG.strip() not in md and "…" in md  # long names are cut
    assert "not available" in " ".join(c.value for c in at.caption) + md  # missing type/colour


def test_new_visitor_gets_the_labelled_fallback(live_api, monkeypatch):
    url, analytics = live_api
    at = run_app(monkeypatch, url, analytics)
    at.selectbox[0].set_value("demo-new").run()
    assert not at.exception and any("not personalised" in i.value for i in at.info)


def test_backend_down_shows_a_plain_message_and_a_retry_button(live_api, monkeypatch):
    _, analytics = live_api
    at = run_app(monkeypatch, f"http://127.0.0.1:{free_port()}", analytics)  # nothing listens there
    assert not at.exception
    errors = " ".join(e.value for e in at.error)
    assert "not reachable" in errors and "Traceback" not in shown_text(at) and "Errno" not in errors
    assert any(b.label == "Retry" for b in at.button)


def test_wrong_api_key_is_reported_as_configuration_problem(live_api, monkeypatch):
    url, analytics = live_api
    monkeypatch.setenv("COMMERCERANK_API_KEY", "wrong-key-" + "w" * 24)
    monkeypatch.setenv("COMMERCERANK_API_URL", url)
    monkeypatch.setenv("COMMERCERANK_ANALYTICS", str(analytics))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception and any("not authorised" in e.value for e in at.error)


def test_technical_view_reads_every_section_from_extracts_with_sources(live_api, monkeypatch):
    url, analytics = live_api
    at = run_app(monkeypatch, url, analytics)
    heads = [h.value for h in at.subheader]
    for section in ("1. Architecture", "2. Retrieval", "3. Ranking and re-ranking", "4. Metrics and evaluation limits",
                    "5. Coverage, segments and attribution", "6. Business trade-offs (synthetic)"):  # fmt: skip
        assert any(h.startswith(section) for h in heads), section
    sources = [c.value for c in at.caption if c.value.startswith("Source:")]
    assert len(sources) >= 6 and all("sha256" in s for s in sources)


def test_missing_analytics_bundle_is_reported(live_api, monkeypatch, tmp_path):
    url, _ = live_api
    at = run_app(monkeypatch, url, tmp_path / "absent")
    assert any("analytics bundle is missing" in e.value for e in at.error)


def test_a_fresh_session_opens_on_the_featured_profile_with_its_image_and_its_list(live_api, monkeypatch):
    url, analytics = live_api
    at = run_app(monkeypatch, url, analytics)
    assert not at.exception
    assert at.selectbox[0].value == "demo-01" and at.session_state["profile"] == "demo-01"
    assert len(at.image) == 1  # the featured profile's photo, shown beside its profile
    assert any(c.value.startswith("Photo: ") for c in at.caption)
    assert any(m.value.startswith("#### Test persona") for m in at.markdown)
    table = next(d.value for d in at.dataframe if "article_id" in getattr(d.value, "columns", []))
    assert list(table["article_id"]) == api_ids(url, "demo-01")  # the existing recommendation logic, unchanged


def test_switching_profiles_updates_the_list_and_the_selection_survives_reruns(live_api, monkeypatch):
    url, analytics = live_api
    at = run_app(monkeypatch, url, analytics)
    at.selectbox[0].set_value("demo-new").run()
    assert (
        not at.exception and at.selectbox[0].value == "demo-new" and len(at.image) == 0
    )  # no photo for the other profiles
    assert any("not personalised" in i.value for i in at.info)
    table = next(d.value for d in at.dataframe if "article_id" in getattr(d.value, "columns", []))
    assert list(table["article_id"]) == api_ids(url, "demo-new")
    at.radio[0].set_value("relevance").run()  # unrelated widgets rerun the script: the choice must not reset
    assert at.selectbox[0].value == "demo-new" and len(at.image) == 0
    at.run()
    assert at.selectbox[0].value == "demo-new"
    at.selectbox[0].set_value("demo-01").run()  # and the visitor can come back to the featured profile
    assert at.selectbox[0].value == "demo-01" and len(at.image) == 1
    fresh = run_app(monkeypatch, url, analytics)  # a new session starts on the featured profile again
    assert fresh.selectbox[0].value == "demo-01"


def test_the_ui_image_must_copy_the_persona_asset_and_it_is_not_loaded_from_the_internet():
    root = Path(__file__).resolve().parents[2]
    assert "COPY app/assets ./app/assets" in (root / "docker" / "ui.Dockerfile").read_text()
    source = (root / "app" / "ui_demo.py").read_text() + (root / "app" / "ui_cards.py").read_text()
    assert (
        "http://" not in source.replace("http://api:8000", "") and "https://" not in source
    )  # no remote image or script
