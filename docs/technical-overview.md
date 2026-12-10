# Technical overview

How each stage of CommerceRank works: data, features, retrieval, ranking, the business layer, serving and monitoring. For the component
map see [architecture](architecture.md); for results see [model evaluation](model-evaluation.md).

## 1. Data pipeline

| Stage | What it does | Command |
|---|---|---|
| Verify | checks presence, size, header and SHA-256 of the three source CSVs | `make verify` |
| Convert | typed 1:1 Parquet copy with an exact row-count round-trip check | `make convert` |
| Quality gate | 26 declarative rules in [`configs/quality.yaml`](../configs/quality.yaml); each is a DuckDB SQL aggregate returning `failing / total`, classified against `warn_above` / `fail_above`; any failing rule stops the pipeline with a non-zero exit | `make quality` |
| Preprocess | cleaned, integer-keyed tables (`customer_idx`, `article_idx`); transactions and daily interactions partitioned by year/month; price outliers flagged, not dropped; postal codes are not carried forward | `make preprocess` |
| Temporal folds | weekly folds with guarded history views: 12 training weeks (8 recent + 4 from the same season a year earlier), one validation week and one test week | `make splits` |
| Fingerprints | content hash of every dataset for reproducibility | `make fingerprint` |

`make pipeline` runs verify → convert → quality → preprocess → splits. The source files go in `data/raw/` (not included; see the
dataset terms on Kaggle). DuckDB SQL is the primary engine; Polars and NumPy are used where vectorised array work is simpler.

## 2. Features

All history-derived features are **point-in-time**: computed only from rows before each fold's cutoff. Tamper tests verify that changing rows
after the cutoff cannot change a feature value.

| Group | Count | Examples |
|---|--:|---|
| Customer | 57 | recency, frequency, spend, category and channel mix, tenure, time-decayed activity |
| Product | 41 | sales velocity, trend, age in catalogue, price level, repeat-purchase rate |
| Customer × article | 11 | prior purchases of the article and product, days since last purchase, the customer's share of the article's type / department / colour, price vs the customer's average |
| Candidate provenance | 13 | which retrieval sources proposed the article and at what rank, fused rank |
| **Production feature set (`none`)** | **122** | |
| End-of-data snapshot attributes | 6 | age, club status, news flags (used only by the historical `v1-full` benchmark) |

Every feature is classified in [`configs/feature_registry.yaml`](../configs/feature_registry.yaml) as point-in-time or snapshot, which is
how the production set excludes the six snapshot attributes. Details of that comparison are in [model evaluation](model-evaluation.md#4-feature-set-comparison).

## 3. Hybrid candidate retrieval

Four sources each propose articles for every customer; the fused list has **200 candidates per customer**.

| Source | Method | Main parameters |
|---|---|---|
| Repurchase | articles the customer bought before, time-decayed | 3-day half-life, 365-day lookback |
| ALS | implicit-feedback matrix factorisation (`implicit`) | 32 factors, 12 iterations, 7-day half-life interaction weighting, capped quantities |
| Content | metadata + text similarity (TF-IDF/SVD) between the customer profile and recently sold articles | weighted attribute similarity, 30-day profile half-life |
| Popularity | time-decayed best-sellers | 90-day window, 7-day half-life |

**Fusion.** Each source receives a guaranteed quota (repurchase 50, ALS 25, content 25, popularity 100); the remaining positions are filled
by reciprocal-rank fusion (`k = 60`). Duplicates are merged, and each candidate keeps its per-source ranks as **provenance features** for the
ranker. Parameters are in [`configs/retrieval.yaml`](../configs/retrieval.yaml); quota and fusion settings were selected on training folds.

## 4. Ranking

**LambdaMART ranker.** LightGBM `lambdarank` objective; one query group per customer per fold; label = purchased in the following seven
days. Training uses 12 weekly folds with a deterministic 20% customer sample per fold, all positives and a 15% sample of negatives; early
stopping uses the selection half of the validation week. Hyper-parameters: [`configs/ranking.yaml`](../configs/ranking.yaml).

**Purchase propensity.** A separate binary LightGBM model estimates P(buy this week) for each candidate. Negatives are re-weighted by
1 / 0.15 to undo the negative sampling, and an isotonic calibrator (stored as plain JSON breakpoints and applied with `np.interp`) maps
scores to probabilities. The business layer consumes these probabilities; the ranker's own scores are only used for ordering.

**Serving store.** For each customer the top-60 rows (by ranker order) are written to a compact store together with relevance, calibrated
propensity and the article's synthetic business attributes. The store is keyed by HMAC-SHA256 of the customer id with an external secret, and
a file-hash manifest is verified at start-up.

## 5. Business-aware re-ranking

Relevance and business objectives are deliberately separated: the models learn only what the customer will buy; business rules are applied
at request time, so weights can be changed, tested and rolled back without retraining.

```text
business_score = propensity × (1 + w × (unit_margin / reference_margin − 1))
```

| Rule | Default | Notes |
|---|---|---|
| Strategy | `balanced` | `relevance` returns the ranker order unchanged |
| Margin weight `w` | 0.5 | 0 = pure propensity; tested range 0–1 |
| Exclude out-of-stock | on | articles flagged out of stock are never shown |
| Max per product type | off | optional diversity cap |
| Max promoted | off | optional promotion cap |

If the constraints cannot be met the policy relaxes them and reports `relaxed_constraints: true`. Pool rows are stored in relevance order and
sorted stably, so relevance is always the tie-breaker.

**Synthetic data.** Margin, list price, stock status, promotion flags and business priority are generated by
[`scripts/simulate_business.py`](../scripts/simulate_business.py) under the assumptions in [`configs/business.yaml`](../configs/business.yaml).
They are never used to train a model and every API response carries `synthetic_business_fields: true`.

## 6. Serving and application

- **API** ([reference](api-reference.md)): FastAPI with a single-process in-memory store. A request resolves the identity, takes the
  customer's 60-row pool, applies the policy and returns the top-k (default 12). Logs carry only a keyed reference, never the id; uvicorn's
  access log is disabled because request paths can contain identifiers.
- **Web application** (`app/`): Streamlit acting purely as an HTTP client of the API. It shows a featured profile, product cards, a
  "why this rank" panel (ranker position vs final position, propensity, synthetic margin, stock) and a technical view of the evaluation
  results, where each number cites its source extract. The API key stays in the Streamlit server process.
- **Developer mode** (`make local`): API on the full store plus a local dashboard on the pipeline outputs.

## 7. MLOps and monitoring

| Capability | Implementation |
|---|---|
| Experiment index and registry | MLflow (`make mlflow`): runs, parameters, metrics and a registered ranker with a `champion` alias |
| Promotion gate | `scripts/evaluate_gate.py --paired`: paired, interval-based non-inferiority decision; never promotes automatically ([details](model-evaluation.md#5-promotion-gate)) |
| Feature drift | PSI per feature between training weeks and the scoring week, judged against a week-to-week noise floor (`make drift`) |
| Service metrics | latency percentiles, error / fallback / empty-list rates; JSON and Prometheus text endpoints and alert rules (full mode) |

## 8. Repository layout

```text
src/commercerank/   data, evaluation, features, retrieval, ranking, business, reranking, serving, mlops, monitoring, utils
app/                Streamlit application
scripts/            pipeline entry points, release and validation tools
configs/            pipeline, model, gate and business configuration
tests/              unit and integration tests (fast suite) + data-dependent tests (marker `data`)
deploy_demo/        synthetic-persona demo store and aggregate analytics extracts used by the public deployment
docker/             one Dockerfile per service
deploy/             environment template and AWS scripts
```
