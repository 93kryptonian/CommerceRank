"""CommerceRank Streamlit app.

Two modes, chosen by the environment:
    client mode   COMMERCERANK_API_URL is set: public demo + technical view; everything comes from the FastAPI service over
                  HTTP and from curated aggregate extracts (ui_demo.py). This is the mode Docker Compose and Render run.
    local mode    otherwise: the developer dashboard loads the HMAC-keyed store in-process (ui_local.py; `make app`).
Margin, stock and promotion are SYNTHETIC in both modes.
"""

from __future__ import annotations

import os

import streamlit as st

st.set_page_config(page_title="CommerceRank", page_icon="🛍️", layout="wide")

if os.environ.get("COMMERCERANK_API_URL"):
    import ui_demo

    ui_demo.main()
else:
    import ui_local

    ui_local.main()
