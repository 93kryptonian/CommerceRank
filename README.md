# CommerceRank

[![CI](https://github.com/93kryptonian/CommerceRank/actions/workflows/ci.yml/badge.svg)](https://github.com/93kryptonian/CommerceRank/actions/workflows/ci.yml)

**An end-to-end fashion recommendation and ranking system** built on the public H&M dataset: four-source hybrid retrieval, a LightGBM
LambdaMART ranker with a calibrated purchase-propensity model, business-aware re-ranking at request time, and a secured FastAPI service with a
Streamlit web application, delivered with CI, Docker and a cloud deployment.

| | |
|---|---|
| **Live app** | https://commercerank-ui.onrender.com |
| **Live API** | https://commercerank-api.onrender.com (`/health` is public; every other route requires an API key) |
| **Hosting** | two Render Free web services; after 15 idle minutes each takes about a minute to wake |

![CommerceRank web application: featured profile and recommendations](docs/assets/screenshots/live-recommendations.png)

<sub>The public deployment serves **synthetic personas with rule-based lists**, so it demonstrates the product mechanics; measured model quality is
reported in the app's technical view and in [model evaluation](docs/model-evaluation.md). Photo: Jonathan Borba / Pexels ([credit](app/assets/personas/CREDITS.md)).</sub>

## Business problem

A fashion retailer sells about 105,000 articles to 1.37 million customers. The catalogue turns over quickly (about 29,000 articles were active
in a single week) and most customers buy rarely. Merchandising needs lists that customers actually buy from, awareness of stock and margin, and
a service that is fast, observable and careful with personal data. Best-seller lists ignore the individual, replaying a customer's own
history fails for lapsed and new customers, and relevance-only ranking can recommend what the business cannot or does not want to sell.

## Key capabilities

- **Leakage-safe data pipeline:** hash-verified ingest, a 26-rule SQL quality gate, integer-keyed tables and weekly temporal folds with tamper tests.
- **Hybrid retrieval:** repurchase, ALS, content similarity and popularity fused by quota plus reciprocal-rank fusion into 200 candidates per customer.
- **Learning to rank:** LightGBM LambdaMART on 122 point-in-time features, plus a separately calibrated P(buy) model.
- **Business-aware re-ranking:** margin-weighted scoring with stock, diversity and promotion rules, applied at request time and kept out of training.
- **Evidence-based governance:** paired bootstrap comparisons and an interval-based promotion gate that can return PASS, FAIL or INCONCLUSIVE.
- **Secure serving:** API-key authentication, HMAC-keyed identities, uniform responses for unknown ids, manifest-verified stores, about 1 ms per request.
- **Delivery:** Docker images, a Render Blueprint, GitHub Actions with release and secret scanning, container and browser tests.

## Architecture

```mermaid
flowchart LR
    D[("H&M data")] --> P["Pipeline: quality gate,<br/>temporal folds"]
    P --> F["Point-in-time features"]
    P --> R["Hybrid retrieval:<br/>4 sources, 200 candidates"]
    F --> M["LambdaMART ranker<br/>+ calibrated propensity"]
    R --> M
    M --> S[("Top-60 pool<br/>per customer")]
    S --> A["FastAPI +<br/>business policy"]
    A --> U["Streamlit app"]
```

Heavy computation runs offline; a request only re-orders and filters 60 precomputed rows. Details: [architecture](docs/architecture.md).

**Stack:** Python 3.12 (uv) · DuckDB · Parquet · Polars · LightGBM · implicit (ALS) · scikit-learn · FastAPI · Streamlit · MLflow · Docker ·
GitHub Actions · Render · pytest · ruff · mypy.

## Recommendation and ranking pipeline

1. **Data:** raw CSVs are verified, converted to Parquet, checked against a declarative quality contract and cleaned into integer-keyed tables.
2. **Features:** 57 customer, 41 product, 11 customer-by-article and 13 candidate-provenance features, all computed as of each fold's cutoff.
3. **Retrieval:** four sources propose candidates; quotas guarantee each source a share and RRF fills the rest; per-source ranks become ranker features.
4. **Ranking:** LambdaMART orders the 200 candidates; a binary model with isotonic calibration estimates the purchase probability.
5. **Business policy:** `score = propensity × (1 + w × (margin / reference − 1))`, out-of-stock articles excluded, optional diversity and promotion caps.
   Margin, stock and promotion are **synthetic** (the dataset has none) and flagged in every API response.

More: [technical overview](docs/technical-overview.md).

## Results

Offline evaluation on one validation week (72,019 customers who bought), with bootstrap 95% confidence intervals:

| Method | MAP@12 | NDCG@12 |
|---|--:|--:|
| Popularity | 0.0066 | 0.0133 |
| Own purchase history | 0.0244 | 0.0344 |
| Hybrid candidates (fusion order) | 0.0116 | 0.0208 |
| **LambdaMART** (128-feature benchmark) | **0.0356** (CI 0.0346–0.0366) | **0.0532** |

- **Retrieval ceiling:** Recall@200 is 0.201; 82% of purchased pairs are outside the candidate set, so the ranker's gain comes from ordering.
- **Test week:** scored once on a 25% sample: MAP@12 0.0373 (CI 0.0352–0.0395) ([report](reports/test_week_evaluation.json)).
- **Production candidate:** the 122-feature point-in-time model. Against the 128-feature benchmark (paired, 36,065 customers, 3 seeds) ΔMAP@12 is
  −0.00033 (CI −0.00056 to −0.00011) against a −0.0005 tolerance, so the promotion gate returns **INCONCLUSIVE** and nothing is promoted
  ([gate report](reports/gate_report_paired.json)).
- **Business trade-off (synthetic):** at margin weight 0.5, +5.07% synthetic realizable margin (CI +3.69 to +6.58) for −2.30% realizable
  purchases (CI −3.58 to −1.01) against a fair baseline with the same availability filter.

Methodology, segment results and limitations: [model evaluation](docs/model-evaluation.md).

## Application

| Recommendations and "why this rank" | Technical view |
|---|---|
| ![Why this rank](docs/assets/screenshots/live-why-this-rank.png) | ![Technical view](docs/assets/screenshots/live-technical-view.png) |

The Streamlit app is a pure HTTP client of the API: it shows product cards, how the business policy moved each article relative to the ranker,
and a technical view of the evaluation results. The API key never leaves the server process.

## API overview

| Route | Description |
|---|---|
| `GET /health` | liveness (no key) |
| `GET /ready` | store loaded and file hashes verified |
| `GET /recommendations/{id}?top_k=12&strategy=balanced&margin_weight=0.5` | ranked list with policy, provenance and synthetic-field flags |
| `GET /products/{article_id}` | catalogue attributes and synthetic business fields |
| `POST /recommendations/batch`, `GET /metrics`, `/alerts`, `/docs` | full mode only |

Full reference: [API reference](docs/api-reference.md).

## Run locally

```bash
uv sync                                   # Python 3.12 environment from uv.lock
make test                                 # fast test suite, no dataset needed
cp deploy/env.example .env                # set COMMERCERANK_API_KEY to a random value (.env is git-ignored)
docker compose up --build                 # UI at http://127.0.0.1:8501 -> API (internal network) -> demo store
```

The model pipeline needs the H&M Personalized Fashion Recommendations CSVs in `data/raw/` (not included) and runs with `make pipeline` and the
stage targets in the [Makefile](Makefile). Deployment to Render and the CI pipeline are described in [deployment](docs/deployment.md).

## Testing

| Suite | Scope | Command |
|---|---|---|
| Fast suite (474 tests) | unit and integration tests on synthetic fixtures, no dataset | `make test` |
| Data suite (131 tests) | quality contract, folds, leakage canary and local pipeline outputs on the real data | `make test-data` |
| Container journey | both images via Compose, authentication, uniform 404s, leak checks | `make smoke` |
| Browser test | Playwright against the running stack | `make browser-smoke` |
| CI quality job | release and secret scan, ruff, mypy baseline, Blueprint validation, fast suite | `make ci` |

CI runs the quality job and the image, container and browser tests on every push. The browser test also passed 27/27 checks against the
deployed URLs.

## Limitations and future improvements

- **Offline evaluation only:** one validation week, customers who bought; no online experiment, production traffic or causal claim.
- **Synthetic commercial data:** margin, stock and promotion are simulated; the business results describe the method, not a revenue impact.
- **Retrieval ceiling and cold start:** Recall@200 of about 0.20 and weak results for customers without history.
- **Serving scope:** the full-mode store covers 36,065 customers at one snapshot date; the public demo uses synthetic personas.
- **Open governance question:** whether the point-in-time model is non-inferior remains INCONCLUSIVE.
- **Operations:** Free-tier cold starts, no rate limiting or per-client authentication.

Planned, not implemented: an online A/B test with real margin and stock data, additional evaluation weeks to resolve the gate, improved retrieval
for cold start, smoother probability calibration, full-population batch refresh, and rate limiting with per-client keys.

## Documentation

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | system context, components, data and request flow, deployment topology, design decisions |
| [Technical overview](docs/technical-overview.md) | pipeline, features, retrieval, ranking, business layer, serving, monitoring |
| [Model evaluation](docs/model-evaluation.md) | evaluation design, results, promotion gate, business evaluation, limitations |
| [API reference](docs/api-reference.md) | modes, authentication, endpoints, responses, errors |
| [Deployment](docs/deployment.md) | local setup, configuration, containers, Render, CI, security and privacy |

Data source: [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
(Kaggle). The dataset is not redistributed in this repository; the demo store contains only the catalogue attributes of 510 articles used by
the synthetic personas.
