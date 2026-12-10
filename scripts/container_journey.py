"""Journey check that runs INSIDE the `ui` container (standard library + Streamlit only; no pytest, no project code).

    docker compose exec -T ui python - journey  < scripts/container_journey.py
    docker compose exec -T ui python - api_down < scripts/container_journey.py

It drives the real app file with Streamlit's AppTest (not a browser), so the UI code calls the real API container over the
compose network exactly as it does for a visitor. For each checked identity it compares the list the app shows with a
direct API call (same identity, same policy). Prints one JSON line; exit 1 on any failed check. No identifier other than
the opaque demo ids is involved.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

from streamlit.testing.v1 import AppTest

APP = "/app/app/streamlit_app.py"
URL, KEY = os.environ["COMMERCERANK_API_URL"], os.environ["COMMERCERANK_API_KEY"]
CHECK_IDS = ["demo-01", "demo-03", "demo-05", "demo-06", "demo-08", "demo-new"]  # synthetic personas + new visitor
SECTIONS = ("1. Architecture", "2. Retrieval", "3. Ranking", "4. Metrics", "5. Coverage", "6. Business")


def api_ids(demo_id: str) -> list[str]:
    q = f"{URL}/recommendations/{demo_id}?top_k=12&strategy=balanced&margin_weight=0.5"
    body = json.loads(urllib.request.urlopen(urllib.request.Request(q, headers={"X-API-Key": KEY}), timeout=10).read())
    return [r["article_id"] for r in body["recommendations"]]


FOOTER = (
    "Portfolio demonstration: recommendations use synthetic personas and rule-based logic; "
    "model evaluation results are reported separately."
)


def footer_count(at: AppTest) -> int:
    return [c.value for c in at.caption].count(FOOTER)


def shown_ids(at: AppTest) -> list[str]:
    table = next(d.value for d in at.dataframe if "article_id" in getattr(d.value, "columns", []))
    return list(table["article_id"])


def journey() -> dict:
    at = AppTest.from_file(APP, default_timeout=60).run()
    checks: dict[str, bool] = {"renders_without_exception": not at.exception}
    # a fresh session opens on the featured profile (Everyday womenswear) with its photo
    checks["featured_profile_default_with_image"] = at.selectbox[0].value == "demo-01" and len(at.image) == 1
    for d in CHECK_IDS:
        at.selectbox[0].set_value(d).run()
        checks[f"list_equals_api:{d}"] = (not at.exception) and shown_ids(at) == api_ids(d)
        # one shared footer, and no per-list notice: the disclosure is not repeated on every persona
        checks[f"no_repeated_notice:{d}"] = footer_count(at) == 1 and not any(
            "llustrative" in w.value for w in at.warning
        )
    checks["new_visitor_fallback_labelled"] = any("not personalised" in i.value for i in at.info)
    at.selectbox[0].set_value(
        "demo-03"
    ).run()  # only the featured profile has a photo; a rerun must not reset the choice
    at.radio[0].set_value("relevance").run()
    checks["selection_survives_reruns_and_other_profiles_have_no_image"] = (
        at.selectbox[0].value == "demo-03" and len(at.image) == 0 and not at.exception
    )
    at.radio[0].set_value("balanced").run()
    checks["footer_disclaimer_once"] = footer_count(at) == 1
    checks["technical_view_keeps_synthetic_business_warning"] = any("synthetic" in w.value for w in at.warning)
    heads = [h.value for h in at.subheader]
    checks["technical_view_sections"] = all(any(h.startswith(s) for h in heads) for s in SECTIONS)
    checks["every_section_has_a_source_hash"] = (
        sum(1 for c in at.caption if c.value.startswith("Source:") and "sha256" in c.value) >= 6
    )
    checks["system_panel_ready"] = any("Service ready" in s.value for s in at.sidebar.success)
    md = " ".join(m.value for m in at.markdown)
    checks["no_raw_html_rendered"] = "<script" not in md.lower()
    return checks


def api_down() -> dict:
    at = AppTest.from_file(APP, default_timeout=60).run()
    errors = " ".join(e.value for e in at.error)
    return {"renders_without_exception": not at.exception, "friendly_message": "not reachable" in errors or "took too long" in errors,
            "no_stack_trace": "Traceback" not in errors and "Errno" not in errors, "retry_button": any(b.label == "Retry" for b in at.button)}  # fmt: skip


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "journey"
    checks = journey() if mode == "journey" else api_down()
    print(json.dumps({"mode": mode, "passed": all(checks.values()), "checks": checks}))
    sys.exit(0 if all(checks.values()) else 1)
