"""Client mode of the Streamlit app: public demo + technical view, talking to FastAPI over HTTP only.

Environment:
    COMMERCERANK_API_URL        base URL of the API (for example http://api:8000 inside Docker Compose)
    COMMERCERANK_API_KEY        shared key sent as X-API-Key (a platform secret; never displayed)
    COMMERCERANK_ANALYTICS      directory of curated aggregate extracts (default: deploy_demo/analytics)

This mode has no store and no engine code path: recommendations, readiness and product data come from the API, and every
number in the technical view comes from an extract that names its source report and that report's SHA-256.
Margin, stock and promotion are SYNTHETIC, and the public profiles are SYNTHETIC personas (owner decision D-C) whose lists come from
a documented rule, not from the trained model (``recommendation_kind: illustrative`` in the API response). The recommendations tab carries
ONE shared footer disclosure (FOOTER) instead of repeated notices; the technical view states the details (synthetic business section,
measured model results, architecture), and the simulated margin and stock are explained in the sidebar help.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from ui_cards import ASSETS, FEATURED, PROFILE_VISUALS, card, explanation, md_escape
from ui_client import ApiClient, ApiError

ROOT = Path(__file__).resolve().parents[1]
ANALYTICS = Path(os.environ.get("COMMERCERANK_ANALYTICS", ROOT / "deploy_demo" / "analytics"))
FOOTER = ("Portfolio demonstration: recommendations use synthetic personas and rule-based logic; "
          "model evaluation results are reported separately.")  # fmt: skip
SYNTHETIC_BANNER = ("Margin, stock and promotion are **synthetic** (simulated; the H&M data has none). "
                    "Business numbers describe the method under assumptions, not a real commercial result.")  # fmt: skip


@st.cache_data
def load_extracts(directory: str) -> dict[str, Any]:
    d = Path(directory)
    index = json.loads((d / "index.json").read_text())
    return {"index": index, **{n: json.loads((d / f"{n}.json").read_text()) for n in index["extracts"]}}


def source_caption(ex: dict[str, Any]) -> None:
    s = ex["source"]
    st.caption(f"Source: `{s['path']}` · sha256 `{s['sha256'][:12]}…` · population: {ex['population']}")


def pct(x: float) -> str:
    return f"{x:+.2%}"


def sidebar(client: ApiClient, idx: dict[str, Any]) -> tuple[str, float, int]:
    st.sidebar.header("System")
    try:
        r = client.ready()
        ok = r.get("status") == "ready"
        (st.sidebar.success if ok else st.sidebar.warning)("Service ready" if ok else "Service not ready yet")
        if ok:
            label = "Persona rule" if r.get("recommendation_kind") == "illustrative" else "Model"
            st.sidebar.markdown(f"**{label}** {md_escape(str(r.get('model_version')))}  \n**Snapshot** {md_escape(str(r.get('snapshot')))}  \n"
                                f"**Store built** {md_escape(str(r.get('built_at')))}")  # fmt: skip
    except ApiError as e:
        st.sidebar.error(e.message)
    st.sidebar.header("Business policy")
    strategy = st.sidebar.radio("Ordering", ["balanced", "relevance"],
                                help="relevance = the base ordering; balanced = the base score scaled by a margin term (margin, stock and "
                                     "promotion are simulated), with out-of-stock articles excluded")  # fmt: skip
    weight = st.sidebar.slider("Margin weight", 0.0, 1.0, 0.5, 0.05, disabled=strategy == "relevance",
                               help="0 = base order, 1 = expected-value order (simulated margin)")  # fmt: skip
    top_k = st.sidebar.slider("List length", 4, 24, 12, 4)
    return strategy, weight, top_k


def profile_header(profile: dict[str, Any], demo_id: str) -> None:
    """The selected profile as an editorial block: photo (when the profile has one) beside its name, description and traits."""
    visual = PROFILE_VISUALS.get(demo_id)
    image = ASSETS / visual["image"] if visual else None
    text_col = st.container()
    if image is not None and image.is_file():
        img_col, text_col = st.columns([1, 3], gap="large", vertical_alignment="center")
        with img_col:
            st.image(str(image), width="stretch")
            st.caption(md_escape(visual["credit"]))
    with text_col:
        st.markdown(f"#### {md_escape(str(profile.get('name', demo_id)))}")
        if profile.get("description"):
            st.markdown(md_escape(str(profile["description"])))
        if visual:
            st.markdown("  \n".join(f"**{md_escape(k)}** {md_escape(v)}" for k, v in visual["traits"]))


def tab_demo(client: ApiClient, idx: dict[str, Any], strategy: str, weight: float, top_k: int) -> None:
    profiles = idx["demo_profiles"]
    # A fresh session starts on the featured profile; the widget key keeps the visitor's choice across reruns (sliders, radio, tabs)
    st.session_state.setdefault("profile", FEATURED if FEATURED in profiles else next(iter(profiles)))
    demo_id = st.selectbox(
        "Customer profile", list(profiles), key="profile", format_func=lambda d: str(profiles[d].get("name", d))
    )
    profile_header(profiles[demo_id], demo_id)
    try:
        with st.spinner("Loading recommendations..."):
            res = client.recommendations(demo_id, top_k, strategy, weight)
    except ApiError as e:
        st.error(e.message)
        st.button("Retry", key="retry")
        return
    items = res["recommendations"]
    illustrative = res.get("recommendation_kind") == "illustrative"
    if not res.get("personalized"):
        st.info("No purchase history yet, so popular in-stock articles are shown (not personalised).")
    if not items:
        st.warning("No article could be shown for this profile with the current settings.")
        return
    if res.get("relaxed_constraints"):
        st.caption("Some list rules had to be relaxed to fill the list.")
    st.subheader("Recommended for this profile")
    cols = st.columns(4)
    for i, it in enumerate(items):
        c = card(it)
        with cols[i % 4].container(border=True):
            st.markdown(f"**{it['rank']}. {c['title']}**")
            st.caption(f"{c['type']} · {c['group']}")
            st.markdown(f"{c['colour']}  \n{c['stock']} · {c['promo']}")
            with st.expander("Why this rank"):
                st.dataframe(
                    pd.DataFrame(explanation(it, illustrative), columns=["signal", "value"]),
                    hide_index=True,
                    width="stretch",
                )
    st.subheader("Ranked list")
    pos = "rule position" if illustrative else "ranker position"
    st.dataframe(pd.DataFrame([{"rank": it["rank"], "article_id": it["article_id"], pos: it.get("ranker_rank"),
                                "name": card(it)["title"].replace("\\", "")} for it in items]), hide_index=True, width="stretch")  # fmt: skip


def tab_technical(ex: dict[str, Any]) -> None:
    st.markdown("For technical reviewers: how the system works and how far each number can be trusted. Every number below is read "
                "from a curated extract of a validated report; nothing is typed by hand.")  # fmt: skip
    st.caption(
        "The recommendations tab shows rule-based lists for synthetic personas. The measured results below are the trained ranker's: "
        f"{md_escape(str(ex['index'].get('measured_model', 'not available')))}."
    )

    st.subheader("1. Architecture")
    st.code(
        "browser -> Streamlit (this app, client mode) -> FastAPI (private, API key, demo-id allowlist)\n"
        "        -> precomputed store -> request-time policy (re-ranking with synthetic margin/stock) -> ranked list\n"
        "public demo store: 8 synthetic personas, illustrative rule-based lists (no model scores, no customer data)\n"
        "full store (local only): per customer the top 60 candidates with ranker score and calibrated propensity\n"
        "offline: hybrid retrieval (repurchase, ALS, content, popularity) -> LightGBM LambdaMART ranker\n"
        "         -> isotonic-calibrated purchase propensity -> business-aware re-ranking",
        language=None,
    )

    r = ex["retrieval"]
    v = r["values"]
    st.subheader("2. Retrieval and candidate generation")
    c1, c2, c3 = st.columns(3)
    c1.metric("Recall@200 of the candidate set", f"{v['recall_200']:.3f}")
    c2.metric("Purchased pairs not in the candidates", f"{v['unreachable_share']:.1%}")
    c3.metric("Candidates per customer", f"{v['candidates_per_customer']:.0f}")
    st.dataframe(pd.DataFrame({"finds (share of purchased pairs)": v["hit_by_source"], "finds only this source": v["hit_only_by_source"],
                               "quota in the 200": v["quotas"]}), width="stretch")  # fmt: skip
    for n in r["notes"]:
        st.caption(n)
    source_caption(r)

    g = ex["ranking"]
    gv = g["values"]
    st.subheader("3. Ranking and re-ranking")
    o = gv["overall"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Gate decision (`none` vs `v1-full`)", gv["decision"])
    c2.metric(
        "Paired ΔMAP@12",
        f"{o['mean_diff']:+.5f}",
        help=f"95% CI [{o['ci_low']:+.5f}, {o['ci_high']:+.5f}]; bound −{o['tolerance']}",
    )
    c3.metric("Promotion performed", "no" if not gv["promotion_performed"] else "yes")
    st.caption(
        f"95% CI [{o['ci_low']:+.5f}, {o['ci_high']:+.5f}] against the −{o['tolerance']} non-inferiority bound; n = {o['n']:,}."
    )
    st.markdown("Re-ranking at request time: `score = propensity × (1 + w × (synthetic margin / reference − 1))`, out-of-stock articles excluded; "
                "w = 0 is propensity order, w = 1 expected-value order.")  # fmt: skip
    for n in g["notes"]:
        st.caption(n)
    source_caption(g)

    p = ex["protocol"]
    pv = p["values"]
    st.subheader("4. Metrics and evaluation limits")
    st.markdown(f"Protocol {pv['version']}: selection {pv['selection_customers']:,} customers (even index), reporting {pv['reporting_customers']:,} "
                f"(odd index); seeds {', '.join(map(str, pv['seeds']))}; spent folds: {', '.join(pv['spent_folds'])}.")  # fmt: skip
    st.dataframe(pd.DataFrame(gv["seed_map"], index=[f"seed {s}" for s in pv["seeds"]]), width="stretch")
    for n in p["notes"]:
        st.caption(n)
    source_caption(p)
    source_caption(g)

    a = ex["attribution"]
    st.subheader("5. Coverage, segments and attribution")
    seg = pd.DataFrame(gv["segments"]).T[["n", "candidate_map", "champion_map", "ci_low", "ci_high", "status"]]
    seg["recall@200 (all w01)"] = pd.Series(v["recall_200_by_segment"])
    st.dataframe(seg, width="stretch")
    st.caption(
        f"Top-12 catalogue coverage of `none` relative to `v1-full`: at least {gv['coverage_min_ratio']:.3f} (floor 0.9)."
    )
    att = pd.DataFrame({"MAP@12 (mean of 3 seeds)": a["values"]["map_12_mean"]})
    diff = pd.DataFrame(a["values"]["diff_vs_v1_full"]).T
    st.dataframe(att.join(diff, how="left"), width="stretch")
    for n in a["notes"]:
        st.caption(n)
    source_caption(a)

    b = ex["business"]
    st.subheader("6. Business trade-offs (synthetic)")
    st.warning(SYNTHETIC_BANNER)
    av = b["values"]["availability_vs_relevance_only"]
    st.markdown(f"Excluding out-of-stock articles vs relevance only: realizable purchases {pct(av['hits']['relative'])} "
                f"[{pct(av['hits']['ci_low'])}, {pct(av['hits']['ci_high'])}], synthetic margin {pct(av['margin']['relative'])}.")  # fmt: skip
    fr = pd.DataFrame([{"margin weight": float(w), "Δ realizable purchases": d["hits"]["relative"], "purchases CI low": d["hits"]["ci_low"],
                        "purchases CI high": d["hits"]["ci_high"], "Δ synthetic margin": d["margin"]["relative"],
                        "margin CI low": d["margin"]["ci_low"], "margin CI high": d["margin"]["ci_high"]}
                       for w, d in b["values"]["frontier_vs_fair_baseline"].items()]).sort_values("margin weight")  # fmt: skip
    st.line_chart(fr.set_index("margin weight")[["Δ realizable purchases", "Δ synthetic margin"]])
    st.dataframe(
        fr.style.format({c: "{:+.2%}" for c in fr.columns if c != "margin weight"}), hide_index=True, width="stretch"
    )
    for n in b["notes"]:
        st.caption(n)
    source_caption(b)

    d = ex["drift"]
    st.caption(
        "Feature drift (training weeks vs validation): "
        + ", ".join(f"{k} {n}" for k, n in d["values"]["counts"].items())
    )
    source_caption(d)


def main() -> None:
    st.title("CommerceRank")
    st.caption("Personalised fashion recommendations with business-aware ranking.")
    client = ApiClient(os.environ["COMMERCERANK_API_URL"], os.environ.get("COMMERCERANK_API_KEY"))
    analytics = Path(os.environ.get("COMMERCERANK_ANALYTICS", ANALYTICS))
    try:
        ex = load_extracts(str(analytics))
    except (OSError, ValueError, KeyError):
        st.error(
            "The analytics bundle is missing or unreadable, so the app cannot start. Build it with scripts/build_demo_bundle.py."
        )
        st.stop()
    idx = ex["index"]
    strategy, weight, top_k = sidebar(client, idx)
    t1, t2 = st.tabs(["Recommendations", "How it works (technical view)"])
    with t1:
        tab_demo(client, idx, strategy, weight, top_k)
    with t2:
        tab_technical(ex)
    st.caption(FOOTER)
