"""Local developer mode of the Streamlit app: the store is loaded in-process (no API needed).

Run:  make app      (uses artifacts/serving_hmac_none, or COMMERCERANK_ARTIFACTS)
The app reads the same HMAC-keyed serving store and calls the same policy code as the FastAPI service, so what you see here
is what the API returns. Customers are listed by a running number; neither ids nor store keys are displayed. Looking up a
real id needs COMMERCERANK_ID_KEY. Margin, stock and promotion are SYNTHETIC. The public demo uses client mode (ui_demo.py).
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from commercerank.monitoring.alerts import evaluate
from commercerank.serving.identity import KEY_SCHEMES, IdentityKey
from commercerank.serving.policy import NO_LIMIT, Policy, recommend, select_rows
from commercerank.serving.store import load_store

ROOT = Path(__file__).resolve().parents[1]
STORE_DIR = Path(os.environ.get("COMMERCERANK_ARTIFACTS", ROOT / "artifacts" / "serving_hmac_none"))
REPORTS = ROOT / "reports"
ABSENT_KEY = "hk_" + "0" * 64  # never a real store key: forces the popularity fallback


@st.cache_resource(show_spinner="Loading the serving store...")
def get_store(directory: str):
    return load_store(Path(directory))


@st.cache_data
def customer_menu(directory: str, n: int = 300) -> dict[str, str]:
    """Label -> store key for an evenly spread sample of customers (keys stay in memory; only running numbers are shown)."""
    keys = list(get_store(directory).offsets)
    step = max(1, len(keys) // n)
    return {f"Customer {i:03d}": k for i, k in enumerate(keys[::step][:n], 1)}


def available_stores() -> dict[str, Path]:
    """Label -> directory for every servable store next to the default one (HMAC-keyed or demo; deprecated raw-id stores are skipped)."""
    found: dict[str, Path] = {}
    for d in sorted({STORE_DIR, *STORE_DIR.parent.glob("serving*")}):
        meta = d / "meta.json"
        if meta.exists():
            m = json.loads(meta.read_text())
            if m.get("key_scheme") in KEY_SCHEMES:
                found[f"{m['model_version']}  ({d.name})"] = d
    return found


def read_json(name: str):
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


def to_frame(items: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(items)
    keep = [
        "rank",
        "name",
        "product_type",
        "colour",
        "inventory_status",
        "on_promotion",
        "propensity",
        "business_score",
    ]
    return df[[c for c in keep if c in df.columns]]


def policy_from_sidebar() -> tuple[Policy, int]:
    st.sidebar.header("Business policy")
    strategy = st.sidebar.radio(
        "Ordering",
        ["balanced", "relevance"],
        help="relevance = ranker order; balanced = calibrated purchase propensity scaled by a synthetic-margin term, "
        "then the stock and cap rules below",
    )
    weight = st.sidebar.slider(
        "Margin weight",
        0.0,
        1.0,
        0.5,
        0.05,
        disabled=strategy == "relevance",
        help="0 = pure propensity, 1 = expected-value order",
    )
    oos = st.sidebar.checkbox("Exclude out-of-stock", True)
    cap_type = st.sidebar.number_input("Max per product type (0 = off)", 0, 12, 0)
    cap_promo = st.sidebar.number_input("Max promoted (-1 = off)", -1, 12, -1)
    top_k = st.sidebar.slider("List length", 3, 24, 12)
    return Policy(strategy=strategy, margin_weight=weight, exclude_out_of_stock=oos, max_per_product_type=cap_type or NO_LIMIT,
                  max_promoted=NO_LIMIT if cap_promo < 0 else cap_promo), top_k  # fmt: skip


def tab_recommend(store, policy: Policy, top_k: int) -> None:
    menu = customer_menu(str(STORE_DIR))
    c1, c2 = st.columns([2, 3])
    mode = c1.radio("Customer", ["Sample customer", "Enter an id", "Unknown customer"], horizontal=True)
    if mode == "Sample customer":
        label = c1.selectbox("Customer", list(menu))
        cid = menu[label]
    elif mode == "Enter an id":
        ident = IdentityKey.from_env(required=False)
        if ident is None:
            st.info("Looking up an id needs COMMERCERANK_ID_KEY (the secret the store was built with).")
            return
        raw = c1.text_input(
            "64-character customer id", type="password", help="Hidden while typing and never displayed or logged"
        )
        if not raw:
            st.info("Enter a customer id.")
            return
        cid = ident.store_key(raw.strip())
    else:
        cid = ABSENT_KEY
    res = recommend(store, cid, top_k, policy)
    base = recommend(store, cid, top_k, Policy(strategy="relevance", exclude_out_of_stock=False))
    c2.metric("Source", res["source"].replace("_", " "))
    if not res["personalized"]:
        st.warning("Unknown customer: the popularity list is shown (no personalised pool exists for this id).")
    left, right = st.columns(2)
    left.subheader("Selected policy")
    left.dataframe(to_frame(res["items"]), hide_index=True, width="stretch")
    right.subheader("Ranker order (no business rules)")
    right.dataframe(to_frame(base["items"]), hide_index=True, width="stretch")
    if res["personalized"]:
        a, b = [i["article_id"] for i in res["items"]], [i["article_id"] for i in base["items"]]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Overlap with ranker order", f"{len(set(a) & set(b))}/{len(a)}")
        k2.metric("Distinct product types", len({i["product_type"] for i in res["items"]}))
        k3.metric("Promoted items", sum(i["on_promotion"] for i in res["items"]))
        k4.metric("Constraints relaxed", "yes" if res["relaxed_constraints"] else "no")
    st.caption(
        "Stock, promotion and the business score use SYNTHETIC margins (see docs/technical-overview.md). Propensity is model-based."
    )


@st.cache_data(show_spinner="Simulating the policy on a customer sample...")
def simulate(directory: str, n: int, policy: Policy, top_k: int) -> dict[str, dict[str, float]]:
    store = get_store(directory)
    ids = list(store.offsets)
    ids = ids[:: max(1, len(ids) // n)][:n]
    ref = float(store.meta["reference_margin"])
    arms = {
        "Ranker order (no rules)": Policy(strategy="relevance", exclude_out_of_stock=False),
        "Selected policy": policy,
    }
    out = {}
    for name, pol in arms.items():
        acc = {"hits": [], "margin": [], "oos": [], "promo": [], "types": []}
        for cid in ids:
            pool = store.customer_pool(cid)
            rows, _, _ = select_rows(pool, top_k, pol, ref)
            if not rows:
                continue
            r = np.asarray(rows)
            avail = pool["status"][r] != 2
            p = pool["propensity"][r]
            acc["hits"].append(float((p * avail).sum()))
            acc["margin"].append(float((p * avail * pool["unit_margin"][r]).sum()))
            acc["oos"].append(float((~avail).mean()))
            acc["promo"].append(float(pool["promo"][r].mean()))
            acc["types"].append(float(len(set(pool["type"][r].tolist()))))
        out[name] = {k: float(np.mean(v)) for k, v in acc.items()}
    return out


def tab_simulate(policy: Policy, top_k: int) -> None:
    st.markdown("Compare the selected policy with the plain ranker order over a sample of customers. "
                "Numbers are **model-expected** (calibrated propensity × synthetic margin), not realised purchases; "
                "the realised replay is in the *Results* tab.")  # fmt: skip
    n = st.slider("Customers in the sample", 200, 5000, 1500, 100)
    res = simulate(str(STORE_DIR), n, policy, top_k)
    a, b = res["Ranker order (no rules)"], res["Selected policy"]
    cols = st.columns(5)
    for col, (label, key, fmt, better) in zip(
        cols,
        [("Expected purchases / list", "hits", "{:.4f}", 1), ("Expected margin / list", "margin", "{:.5f}", 1), ("Out-of-stock share", "oos", "{:.1%}", -1),
         ("Promoted share", "promo", "{:.1%}", 0), ("Distinct product types", "types", "{:.2f}", 0)],
        strict=True,
    ):  # fmt: skip
        delta = (b[key] / a[key] - 1) if a[key] else 0.0
        col.metric(
            label,
            fmt.format(b[key]),
            f"{delta:+.1%} vs ranker order" if a[key] else "n/a",
            delta_color="normal" if better >= 0 else "inverse",
        )
    st.dataframe(
        pd.DataFrame(res).T.rename(
            columns={
                "hits": "exp. purchases",
                "margin": "exp. margin",
                "oos": "out-of-stock",
                "promo": "promoted",
                "types": "types",
            }
        )
    )
    st.caption(
        "Expected values over-state realised gains (see docs/model-evaluation.md): use them to compare settings, not as a forecast."
    )


def tab_results() -> None:
    ev = read_json("ranking_evaluation.json")
    if not ev:
        st.info("reports/ranking_evaluation.json not found.")
        return
    st.subheader("Ranking quality (validation week, customers who bought)")
    rows = [
        {
            "method": k,
            "MAP@12": v["map_12"],
            "NDCG@12": v["ndcg_12"],
            "Recall@12": v["recall_12"],
            "Precision@12": v["precision_12"],
            "Recall@200": v["recall_200"],
        }
        for k, v in ev["summary"].items()
    ]
    df = pd.DataFrame(rows).set_index("method")
    c1, c2 = st.columns([3, 2])
    c1.dataframe(df.style.format("{:.4f}"), width="stretch")
    c2.bar_chart(df["MAP@12"])
    seg = pd.DataFrame({m: {s: x["map_12"] for s, x in d.items()} for m, d in ev["segments"].items()})
    st.subheader("MAP@12 by customer segment")
    st.bar_chart(seg)
    sc = read_json("strategy_comparison.json")
    if sc:
        st.subheader("Business policies across 6 synthetic scenarios (change vs relevance-only)")
        t = pd.DataFrame(sc["summary"])[
            ["config", "mean_hits_delta", "worst_hits_delta", "mean_margin_delta", "worst_margin_delta"]
        ].set_index("config")
        st.dataframe(t.style.format("{:+.1%}"), width="stretch")
        st.caption(
            "Realizable purchases and margin, synthetic margin and stock. Full discussion: docs/technical-overview.md."
        )


def tab_service(store) -> None:
    meta = store.meta
    st.subheader("Serving store")
    st.json(
        {
            k: meta[k]
            for k in ("model_version", "snapshot", "customers", "products", "pool_size", "synthetic_business_fields")
            if k in meta
        }
    )
    st.subheader("Live FastAPI service")
    url = st.text_input("API base URL", "http://127.0.0.1:8000")
    if st.button("Check service"):
        try:
            health = json.loads(urllib.request.urlopen(f"{url}/health", timeout=3).read())
            snap = json.loads(urllib.request.urlopen(f"{url}/metrics", timeout=3).read())
            st.success(
                f"Up: {health['model_version']}, p95 {snap['latency_ms']['p95']} ms, {snap['request_count']} requests, error rate {snap['error_rate']:.2%}"
            )
            fired = evaluate(snap)
            st.write("Alerts:", fired or "none")
        except Exception as exc:
            st.error(f"Service not reachable ({type(exc).__name__}). Start it with `make api`.")
    drift = read_json("drift_report.json")
    if drift:
        st.subheader("Feature drift (training weeks vs validation)")
        d = drift["recent_weeks_vs_validation"]
        st.write(
            f"Stable {d['counts']['stable']}, moderate {d['counts']['moderate']}, major {d['counts']['major']}; unusual beyond week-to-week noise: {d['counts']['unusual']}"
        )
        st.dataframe(pd.DataFrame(d["top"]).head(10), hide_index=True, width="stretch")


def main() -> None:
    global STORE_DIR
    STORE_DIR = Path(os.environ.get("COMMERCERANK_ARTIFACTS", ROOT / "artifacts" / "serving_hmac_none"))  # read per run
    st.title("CommerceRank")
    st.caption(
        "Personalised article recommendations for fashion e-commerce: hybrid retrieval, LightGBM ranker, business-aware re-ranking."
    )
    stores = available_stores()
    if not stores:
        st.error(
            f"Serving store not found at {STORE_DIR}. Build it with `make serving-store` (needs COMMERCERANK_ID_KEY)."
        )
        st.stop()
    default = next((i for i, d in enumerate(stores.values()) if d == STORE_DIR), 0)
    label = st.sidebar.selectbox(
        "Model / store", list(stores), index=default, help="Compare the promoted model with a candidate"
    )
    STORE_DIR = stores[label]
    store = get_store(str(STORE_DIR))
    st.sidebar.markdown(f"**Snapshot** {store.meta['snapshot']}  \n**Customers** {store.n_customers:,}")
    st.sidebar.warning("Margin, stock and promotion are synthetic.")
    policy, top_k = policy_from_sidebar()
    t1, t2, t3, t4 = st.tabs(["Recommendations", "Business simulator", "Results", "Service & monitoring"])
    with t1:
        tab_recommend(store, policy, top_k)
    with t2:
        tab_simulate(policy, top_k)
    with t3:
        tab_results()
    with t4:
        tab_service(store)
