"""Real-browser smoke test of the public demo (acceptance A9) with a screen recording saved as demo documentation.

    docker compose up -d                       # api + ui (demo mode, synthetic personas); UI on 127.0.0.1:8501
    uv run python scripts/e2e_browser_smoke.py [--url http://127.0.0.1:8501] [--out reports/batch3/browser_smoke.json]

Drives headless Chromium (Playwright, dev dependency) through the visitor journey: page load, the single shared footer disclosure
(and no repeated notices), several customer profiles (each list compared with a direct API call made from inside the `ui` container, because the API
is not published on the host), the new-visitor fallback and the technical view. Collects browser console errors. Writes a
video of the whole session and screenshots to docs/demo/ and a JSON summary to --out. Only synthetic demo personas are
involved; no customer data, no secret is printed. Exit code 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PERSONAS = ["demo-01", "demo-03", "demo-05", "demo-06"]
NAMES = {  # the select box shows profile names (configs/demo_personas.yaml), not the ids
    "demo-01": "Everyday womenswear", "demo-03": "Menswear essentials", "demo-05": "Parent of young children",
    "demo-06": "Accessories collector", "demo-new": "New visitor",
}  # fmt: skip
FOOTER = (
    "Portfolio demonstration: recommendations use synthetic personas and rule-based logic; "
    "model evaluation results are reported separately."
)
SECTIONS = ("1. Architecture", "2. Retrieval", "3. Ranking", "4. Metrics", "5. Coverage", "6. Business")
TITLE_RE = re.compile(r"^(\d+)\. (.+)$")
API_FETCH = """
import json, os, sys, urllib.request
u, k = os.environ["COMMERCERANK_API_URL"], os.environ["COMMERCERANK_API_KEY"]
q = u + "/recommendations/" + sys.argv[1] + "?top_k=12&strategy=balanced&margin_weight=0.5"
b = json.loads(urllib.request.urlopen(urllib.request.Request(q, headers={"X-API-Key": k}), timeout=10).read())
print(json.dumps([r["name"] for r in b["recommendations"]]))
"""


def shown_path(p: Path) -> str:
    """Repository-relative path when inside the repo (local runs), else the absolute path (CI temp directory)."""
    p = p.resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def public_api_checks(api_url: str) -> dict[str, bool]:
    """Unauthenticated requests to the public API: only /health answers, and it reveals nothing else."""
    import urllib.error
    import urllib.request

    def status(path: str) -> tuple[int, str]:
        try:
            with urllib.request.urlopen(
                urllib.request.Request(api_url.rstrip("/") + path), timeout=120
            ) as r:  # the first call may wake it
                return r.status, r.read(2000).decode(errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read(2000).decode(errors="replace")

    code, body = status("/health")
    return {
        "api_health_public_and_minimal": code == 200 and json.loads(body) == {"status": "ok"},
        "api_recommendations_need_key": status("/recommendations/demo-01")[0] == 401,
        "api_docs_and_metrics_not_public": all(
            status(p)[0] in (401, 404) for p in ("/docs", "/openapi.json", "/metrics", "/alerts")
        ),
    }


def clean(name: str, max_len: int = 60) -> str:  # mirrors app/ui_cards.clean
    text = "".join(ch for ch in " ".join(str(name).split()) if ch.isprintable())
    return text[: max_len - 1].rstrip() + "…" if len(text) > max_len else text


def api_names(persona: str) -> list[str]:
    out = subprocess.run(["docker", "compose", "exec", "-T", "ui", "python", "-c", API_FETCH, persona],
                         capture_output=True, text=True, check=True, cwd=ROOT).stdout  # fmt: skip
    return [clean(n) for n in json.loads(out)]


def shown_names(page: Page) -> list[str]:
    titles = [t.strip() for t in page.locator("[data-testid='stMarkdownContainer'] strong").all_inner_texts()]
    ranked = sorted((int(m.group(1)), m.group(2)) for t in titles if (m := TITLE_RE.match(t)))
    if [r for r, _ in ranked] != list(
        range(1, len(ranked) + 1)
    ):  # the grid is column-major in the DOM; ranks must be 1..n
        return []
    return [name for _, name in ranked]


def selected_profile(page: Page) -> str:
    """The profile name shown in the select box (Streamlit keeps the selected label in the combobox input)."""
    return page.get_by_test_id("stSelectbox").first.locator("input").input_value()


def choose(page: Page, persona: str) -> None:
    """Pick a profile the way a visitor can: open the select box, type its name, press Enter (the list is virtualised)."""
    page.get_by_test_id("stSelectbox").first.click()
    page.keyboard.type(NAMES[persona], delay=60)
    page.wait_for_timeout(400)
    page.keyboard.press("Enter")
    page.wait_for_timeout(800)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stSpinner\"]')", timeout=30_000)
    page.wait_for_timeout(1500)


def wait_for_list(page: Page, expected: list[str], timeout_s: float = 30) -> list[str]:
    """The rendered card titles once they match ``expected`` (or whatever is shown when the timeout ends)."""
    end = time.time() + timeout_s
    shown = shown_names(page)
    while shown != expected and time.time() < end:
        page.wait_for_timeout(500)
        shown = shown_names(page)
    return shown


def run(url: str, out: Path, video_dir: Path, remote: bool = False, api_url: str | None = None) -> dict:
    checks: dict[str, bool] = {}
    detail: dict[str, object] = {}
    console_errors: list[str] = []
    tmp_video = video_dir / "_raw"
    tmp_video.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(slow_mo=150)
        ctx = browser.new_context(viewport={"width": 1366, "height": 860}, record_video_dir=str(tmp_video),
                                  record_video_size={"width": 1366, "height": 860})  # fmt: skip
        page = ctx.new_page()
        page.on("console", lambda m: console_errors.append(m.text[:200]) if m.type == "error" else None)
        page.on("pageerror", lambda e: console_errors.append(str(e)[:200]))
        requested_hosts: set[str] = set()
        page.on("request", lambda r: requested_hosts.add(urlparse(r.url).netloc) if r.url.startswith("http") else None)
        t0 = time.time()
        page.goto(url, wait_until="domcontentloaded")
        page.get_by_text("Recommended for this profile").wait_for(
            timeout=180_000 if remote else 60_000
        )  # free tier wakes in ~1 min
        detail["first_list_seconds"] = round(time.time() - t0, 1)
        page.get_by_text("Portfolio demonstration").wait_for(
            timeout=60_000
        )  # the footer renders last; wait for the whole script run
        body = page.inner_text("body")
        checks["page_title"] = "CommerceRank" in body
        low = body.lower()
        checks["footer_disclaimer_once"] = body.count(FOOTER) == 1
        # the disclosure is not repeated on the product screen: "demo" occurs only inside the footer's "demonstration", and
        # "synthetic" only in the footer; "illustrative" nowhere
        checks["no_repeated_disclaimers"] = (
            low.count("demo") == 1 and low.count("synthetic") == 1 and "illustrative" not in low
        )
        checks["service_ready_in_sidebar"] = "Service ready" in body
        wait_for_list(page, [] if remote else api_names("demo-01"), timeout_s=8 if remote else 30)
        page.wait_for_timeout(1000)
        # fresh session: the featured profile is selected, its photo has loaded from the app itself, nothing external is requested
        checks["fresh_session_selects_featured_profile"] = NAMES["demo-01"] in selected_profile(page)
        img = page.locator("[data-testid='stImage'] img")
        checks["persona_image_rendered"] = img.count() == 1 and bool(
            img.first.evaluate("e => e.complete && e.naturalWidth > 0")
        )
        checks["no_external_requests"] = requested_hosts <= {urlparse(url).netloc}
        detail["requested_hosts"] = sorted(requested_hosts)
        choose(page, "demo-03")  # switch, then rerun the script through an unrelated widget: the choice must stay
        page.get_by_text("relevance", exact=True).click()
        page.wait_for_timeout(2500)
        checks["selection_survives_rerun"] = NAMES["demo-03"] in selected_profile(page)
        checks["other_profiles_have_no_image"] = page.locator("[data-testid='stImage'] img").count() == 0
        page.get_by_text("balanced", exact=True).click()
        choose(page, "demo-01")
        page.wait_for_timeout(1500)
        page.screenshot(path=str(video_dir / "01_persona_list.png"), full_page=False)
        for persona in PERSONAS:
            if persona != "demo-01":
                choose(page, persona)
            if (
                remote
            ):  # deployed: the API key is a Render secret the test does not hold, so lists are checked for completeness
                page.wait_for_timeout(3000)
                shown = shown_names(page)
                checks[f"list_complete_12:{persona}"] = len(shown) == 12
            else:
                api = api_names(persona)
                shown = wait_for_list(page, api)
                checks[f"list_equals_api:{persona}"] = bool(shown) and shown == api
            text = page.inner_text("body")
            checks[f"footer_once_no_notice:{persona}"] = text.count(FOOTER) == 1 and "illustrative" not in text.lower()
            detail[f"items:{persona}"] = len(shown)
        page.get_by_text("Why this rank").first.click()
        page.wait_for_timeout(1200)
        page.screenshot(path=str(video_dir / "02_why_this_rank.png"), full_page=False)
        choose(page, "demo-new")
        checks["new_visitor_fallback_labelled"] = "not personalised" in page.inner_text("body")
        page.get_by_role("tab", name="How it works (technical view)").click()
        page.wait_for_timeout(1500)
        tech = page.inner_text("body")
        checks["technical_view_sections"] = all(s in tech for s in SECTIONS)
        checks["technical_view_sources"] = tech.count("Source:") >= 6 and "sha256" in tech
        checks["gate_inconclusive_shown"] = "INCONCLUSIVE" in tech
        page.screenshot(path=str(video_dir / "03_technical_view.png"), full_page=False)
        for _ in range(9):  # scroll through the technical view for the recording
            page.mouse.wheel(0, 700)
            page.wait_for_timeout(450)
        html = page.content()
        checks["no_raw_script_injected"] = "<script>alert" not in html
        checks["no_browser_console_errors"] = not console_errors
        video = page.video
        ctx.close()
        browser.close()
        raw = Path(video.path()) if video else None
    final = video_dir / "commercerank_demo_walkthrough.webm"
    if raw and raw.exists():
        shutil.move(str(raw), final)
    shutil.rmtree(tmp_video, ignore_errors=True)
    if api_url:  # the Free-tier API is public: it must refuse everything but /health without the key
        checks.update(public_api_checks(api_url))
    checks["video_recorded"] = final.exists() and final.stat().st_size > 10_000
    res = {
        "test": "A9 real-browser smoke (Playwright Chromium, headless)", "url": url, "mode": "deployed" if remote else "local", "passed": all(checks.values()),
        "checks": checks, "detail": detail, "console_errors": console_errors[:20],
        "artifacts": {"video": shown_path(final), "screenshots": sorted(shown_path(p) for p in video_dir.glob("*.png"))},
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8501")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "batch3" / "browser_smoke.json")
    ap.add_argument("--video-dir", type=Path, default=ROOT / "docs" / "demo")
    ap.add_argument("--api-url", help="deployed API URL: also check that it answers only /health without the API key")
    ap.add_argument(
        "--remote",
        action="store_true",
        help="deployed URL: the private API cannot be called from outside, so lists are checked for completeness, not equality",
    )
    a = ap.parse_args(argv)
    res = run(a.url, a.out, a.video_dir, a.remote, a.api_url)
    print(
        json.dumps(
            {"passed": res["passed"], "failed": [k for k, v in res["checks"].items() if not v], **res["artifacts"]}
        )
    )
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
