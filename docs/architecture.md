# Architecture

CommerceRank turns purchase history into a ranked list of articles per customer, applies business rules at request time, and serves the
result through a REST API and a web application. It is built on the public H&M Personalized Fashion Recommendations dataset
(31.8M transaction lines, 1.37M customers, 105,542 articles, two years). The dataset has no cost, margin, stock or promotion fields, so those
are **simulated** and labelled as synthetic everywhere they appear.

Related documents: [technical overview](technical-overview.md) · [model evaluation](model-evaluation.md) · [API reference](api-reference.md) ·
[deployment](deployment.md).

## 1. System context

The system is split into an **offline** batch pipeline, which does all the heavy computation, and a thin **online** service, which only
selects and orders precomputed rows.

```mermaid
flowchart LR
    subgraph Offline["Offline batch pipeline"]
        D[("H&M CSVs<br/>hash-verified")] --> P["Ingest + quality gate<br/>integer keys, temporal folds"]
        P --> F["Point-in-time features<br/>customer, product, pair"]
        P --> R["Hybrid retrieval<br/>200 candidates per customer"]
        F --> M["LightGBM LambdaMART<br/>+ calibrated propensity"]
        R --> M
        M --> S[("Serving store<br/>top-60 pool per customer")]
        B["Synthetic business tables<br/>margin, stock, promotion"] --> S
    end
    subgraph Online["Online service"]
        API["FastAPI<br/>request-time business policy"] --> UI["Streamlit web app<br/>HTTP client"]
    end
    S --> API
    U(["User"]) --> UI
```

## 2. Components

| Component | Responsibility | Technology | Location |
|---|---|---|---|
| Data pipeline | verify raw files, convert to Parquet, 26-rule quality gate, integer-keyed processed tables, weekly temporal folds | DuckDB SQL, Parquet, Polars | `src/commercerank/data`, `src/commercerank/evaluation` |
| Feature layer | point-in-time customer, product and customer-by-article features; candidate provenance features | DuckDB SQL | `src/commercerank/features` |
| Retrieval | repurchase, ALS, content similarity and popularity sources; quota + reciprocal-rank fusion | `implicit`, NumPy, TF-IDF/SVD | `src/commercerank/retrieval` |
| Ranking | LambdaMART learning-to-rank model; separate purchase-propensity model with isotonic calibration | LightGBM | `src/commercerank/ranking` |
| Business layer | synthetic margin, stock and promotion; request-time re-ranking and constraints | NumPy | `src/commercerank/business`, `src/commercerank/reranking` |
| Serving | in-memory store, policy engine, demo and full modes, API-key authentication, readiness checks | FastAPI, uvicorn | `src/commercerank/serving` |
| Web application | profile selector, product cards, "why this rank" explanation, technical view | Streamlit (HTTP client only) | `app/` |
| Evaluation and governance | ranking metrics, bootstrap confidence intervals, paired promotion gate, feature-attribution experiment | NumPy, Polars | `src/commercerank/evaluation`, `src/commercerank/mlops`, `src/commercerank/ranking` |
| MLOps | MLflow run index and registry, feature drift (PSI), service alerts | MLflow, Prometheus text format | `src/commercerank/mlops`, `src/commercerank/monitoring` |
| Delivery | one Dockerfile per service, Compose, Render Blueprint, CI, release checks | Docker, GitHub Actions | `docker/`, `render.yaml`, `.github/workflows/` |

## 3. Data and model flow

```mermaid
flowchart TB
    A["Raw CSV"] --> B["Interim Parquet (typed)"] --> C{"26-rule quality gate"}
    C -- fail --> X["stop, non-zero exit"]
    C -- pass --> D["Processed tables (integer keys)"]
    D --> E["Weekly folds: 12 training weeks, 1 validation week, 1 test week"]
    E --> F["Point-in-time features as of each fold cutoff"]
    E --> G["Candidates per fold: 4 sources fused to 200"]
    F --> H["Ranking dataset: customer x candidate, label = bought in the next 7 days"]
    G --> H
    H --> I["LambdaMART (one query group per customer per fold)"]
    H --> J["Propensity model + isotonic calibration"]
    I --> K["Relevance score"]
    J --> L["P(buy this week)"]
    K --> M["Top-60 pool per customer"]
    L --> M
    M --> N["Serving store (HMAC-keyed identities)"]
```

Principle: **offline compute, online selection.** Retrieval, features and model scoring run in batch. A request only re-orders and filters
60 precomputed rows with NumPy, which keeps the online path simple, fast and identical to the code used in offline evaluation.

## 4. Request flow

```mermaid
sequenceDiagram
    participant V as User
    participant U as Streamlit app (server side)
    participant A as FastAPI
    participant S as In-memory store
    V->>U: open page / select a profile
    U->>A: GET /recommendations/{id} + X-API-Key (server to server)
    A->>A: constant-time key check (401 on every route except /health)
    A->>S: known identity?
    alt known
        S-->>A: pool (60 rows)
        A->>A: business score, stock / diversity / promotion rules
        A-->>U: top-k items, policy, synthetic-field flag
    else unknown
        A-->>U: uniform 404 (demo mode) or popularity fallback (full mode)
    end
    U-->>V: rendered product cards (the key never reaches the browser)
```

## 5. Serving modes

| Mode | Store | Purpose | Where the lists come from |
|---|---|---|---|
| **full** | HMAC-keyed store built from the production candidate model, 36,065 customers, mounted read-only at run time | engineering use with the private dataset | trained ranker + calibrated propensity, then the business policy |
| **demo** | `deploy_demo/store`: 8 synthetic personas, baked into the image | the public deployment | a documented rule over the product catalogue and aggregate popularity, then the same business policy |

The public demo deliberately contains **no customer data**. Its lists are illustrative and are labelled `recommendation_kind:
"illustrative"` in every response; measured model quality is reported separately in the application's technical view and in
[model evaluation](model-evaluation.md).

## 6. Deployment topology

```mermaid
flowchart LR
    GH["GitHub repository"] -- "manual deploy" --> R1
    GH -- "manual deploy" --> R2
    subgraph Render["Render (Free web services)"]
        R1["commercerank-api<br/>FastAPI, demo mode<br/>/health"]
        R2["commercerank-ui<br/>Streamlit<br/>/_stcore/health"]
    end
    Browser(["Browser"]) -- HTTPS --> R2
    R2 -- "HTTPS + X-API-Key" --> R1
```

- Both services are public web services; the API is protected by authentication (every route except `/health` requires the key). The key is
  generated by the platform and shared with the UI service, never typed or committed.
- Locally, `docker compose up` runs the same two images with the API on an internal network and only the UI port published on `127.0.0.1`.
- AWS deployment scripts (EC2, S3, ECR, CloudWatch) are included and unit-tested in dry-run mode; they have **not** been executed against a
  live account.

Details: [deployment](deployment.md).

## 7. Key design decisions

| Decision | Rationale | Trade-off |
|---|---|---|
| Temporal folds, never random splits | recommendation is forecasting; random splits leak future behaviour | fewer evaluation weeks |
| Four retrieval sources fused by quota + RRF | no single source covers every customer type; scores live on different scales | the candidate set caps recall at about 0.20 |
| Learning-to-rank on the fused candidates | most of the achievable gain is in ordering | the ranker needs features for 12 folds |
| Separate calibrated propensity model | the business layer needs probabilities, not ranking scores | isotonic calibration produces ties inside lists |
| Business data never used for training | the commercial data is synthetic; relevance stays clean; weights stay runtime settings | the margin trade-off is a property of assumptions |
| Precomputed pools, request-time policy | about 1 ms per request; one code path for evaluation and serving | the store covers one snapshot date |
| Point-in-time-only production candidate | end-of-data snapshot attributes cannot be shown to be leak-free | a small MAP@12 cost, concentrated in cold start |
| Paired, interval-based promotion gate | point estimates on small segments mislead | a decision can be INCONCLUSIVE |
| Synthetic personas in the public demo | real-customer data is never published | the live site demonstrates product mechanics, not model quality |

## 8. Quality attributes

| Attribute | Mechanism |
|---|---|
| Correctness | point-in-time feature construction, tamper tests (future rows cannot change features), leakage canary, data fingerprints, output contracts |
| Performance | array lookups and a stable sort over 60 rows; p95 about 1.3 ms in-process, 3.6 ms over local HTTP (measured locally) |
| Security | API key with constant-time comparison, uniform 404 for unknown demo ids, no docs/metrics routes in demo mode, HMAC-keyed identities, non-root read-only containers, release-scope and secret scanning in CI |
| Reliability | store validation at start-up (fail fast), file-hash manifest verification on `/ready`, popularity fallback in full mode |
| Observability | latency percentiles, error / fallback / empty-list rates, Prometheus text endpoint and alert rules (full mode), PSI drift with a week-to-week noise floor |
| Reproducibility | one-command pipeline stages, content fingerprints of every dataset, locked dependencies (`uv.lock`) |
