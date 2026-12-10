.PHONY: install lint test test-data verify convert profile quality preprocess splits baselines evaluate fingerprint pipeline \
	features business propensity commercial als content hybrid ranking-data ranker evaluate-ranking ablations serving-store api \
	demo-bundle compose smoke browser-smoke mlflow mlflow-ui drift gate demo app local ci typecheck release-check render-validate

install:
	uv sync

lint:
	uv run ruff check src scripts tests app

test:
	uv run pytest -q -m "not data"

test-data:
	uv run pytest -q -m data

# --- Data pipeline: raw CSV -> interim (typed) -> quality gate -> processed (clean) -> temporal folds
verify:
	uv run python scripts/verify_raw.py

convert:
	uv run python scripts/convert_to_parquet.py

profile:
	uv run python scripts/profile_data.py --source interim

quality:
	uv run python scripts/check_quality.py --source interim

preprocess:
	uv run python scripts/preprocess.py

splits:
	uv run python scripts/build_splits.py

pipeline: verify convert quality preprocess splits

fingerprint:
	uv run python scripts/fingerprint.py

# --- Baselines and evaluation
baselines:
	uv run python scripts/run_baselines.py

evaluate:
	uv run python scripts/evaluate.py

# --- Features, retrieval and ranking
features:
	uv run python scripts/build_features.py
	uv run python scripts/build_product_features.py

als:
	uv run python scripts/run_als.py

content:
	uv run python scripts/run_content.py

hybrid:
	uv run python scripts/run_hybrid.py

ranking-data:
	uv run python scripts/build_ranking_data.py

ranker:
	uv run python scripts/train_ranker.py

ablations:
	uv run python scripts/run_ablations.py

evaluate-ranking:
	uv run python scripts/evaluate_ranking.py

# --- Business layer (synthetic margin, stock and promotion)
business:
	uv run python scripts/simulate_business.py

propensity:
	uv run python scripts/train_propensity.py

commercial:
	uv run python scripts/score_commercial.py

# --- Serving
# HMAC-keyed store from the production candidate `none` (needs COMMERCERANK_ID_KEY in the environment; never committed)
serving-store:
	uv run python scripts/build_serving_store.py

api:
	COMMERCERANK_ARTIFACTS=artifacts/serving_hmac_none uv run uvicorn commercerank.serving.app:app --host 127.0.0.1 --port 8000 --no-access-log

# Public demo bundle (synthetic personas, illustrative lists + aggregate extracts) -> deploy_demo/
demo-bundle:
	uv run python scripts/build_demo_bundle.py --replace

# Full journey in Docker (needs COMMERCERANK_API_KEY): http://127.0.0.1:8501
compose:
	docker compose up --build

# Container smoke test + leak scans (needs Docker and COMMERCERANK_API_KEY)
smoke:
	scripts/container_smoke_test.sh --build

# Real-browser smoke (Playwright Chromium) against the running compose stack; writes a walkthrough video and screenshots locally
browser-smoke:
	uv run python scripts/e2e_browser_smoke.py

demo:
	uv run python scripts/demo.py

app:
	uv run streamlit run app/streamlit_app.py

local:
	scripts/run_local.sh

# --- MLOps
mlflow:
	uv run python scripts/log_mlflow.py

mlflow-ui:
	uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db

drift:
	uv run python scripts/monitor_drift.py

# Unpaired champion/challenger gate on the local evaluation reports (output to a temp file).
# The paired non-inferiority gate is `scripts/evaluate_gate.py --paired` (see docs/model-evaluation.md).
gate:
	uv run python scripts/evaluate_gate.py --output "$${TMPDIR:-/tmp}/gate_report.json"

# --- The CI quality job, locally (no dataset needed). The images job is `make smoke` + `make browser-smoke`.
typecheck:
	uv run python scripts/check_mypy_baseline.py
release-check:
	uv run python scripts/check_release_scope.py --history HEAD
render-validate:
	uv run python scripts/validate_render_blueprint.py --fetch-schema
ci: release-check lint typecheck render-validate
	uv run ruff format --check src scripts tests app
	uv run pytest -q -m "not data"
