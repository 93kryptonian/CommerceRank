#!/usr/bin/env bash
# Start the FastAPI service (8000) and the Streamlit dashboard (8501) locally; Ctrl+C stops both.
#   COMMERCERANK_ID_KEY=... scripts/run_local.sh     # uses artifacts/serving_hmac_none (HMAC-keyed; full mode)
# The deprecated raw-id stores (artifacts/serving, serving_v2) are refused by the API.
set -euo pipefail
cd "$(dirname "$0")/.."
export COMMERCERANK_ARTIFACTS="${COMMERCERANK_ARTIFACTS:-artifacts/serving_hmac_none}"
: "${COMMERCERANK_ID_KEY:?set COMMERCERANK_ID_KEY (the secret the store was built with)}"
[[ -s "$COMMERCERANK_ARTIFACTS/meta.json" ]] || { echo "no serving store at $COMMERCERANK_ARTIFACTS (run: make serving-store)"; exit 1; }
# --no-access-log: uvicorn would print customer ids in request URLs
uv run uvicorn commercerank.serving.app:app --host 127.0.0.1 --port 8000 --no-access-log &
API=$!
trap 'kill $API 2>/dev/null || true' EXIT INT TERM
for _ in $(seq 1 30); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; sleep 1; done
echo "FastAPI:   http://127.0.0.1:8000/docs"
echo "Dashboard: http://127.0.0.1:8501"
uv run streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
