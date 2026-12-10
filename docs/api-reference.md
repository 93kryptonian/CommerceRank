# API reference

The recommendation service is a FastAPI application (`src/commercerank/serving/app.py`). It loads one store into memory at start-up and
answers requests by applying the business policy to precomputed pools.

## Modes

| | `demo` (public deployment) | `full` (engineering use) |
|---|---|---|
| Store | `deploy_demo/store`: 8 synthetic personas + a new-visitor profile | HMAC-keyed store built by `make serving-store` |
| Identifiers | demo ids `demo-01` … `demo-08`, `demo-new` | 64-character lowercase hexadecimal customer ids |
| Unknown identifier | uniform `404 {"detail": "unknown customer"}` | popularity fallback (`personalized: false`) |
| API key | required | optional (required on every route when set) |
| Routes | `/health`, `/ready`, `/recommendations/{id}`, `/products/{id}` | all demo routes + batch, metrics, alerts, OpenAPI docs |
| `recommendation_kind` | `illustrative` (rule-based list, not a model prediction) | `model` |

The mode is set by `COMMERCERANK_MODE` (default `full`); the store directory by `COMMERCERANK_ARTIFACTS`.

## Authentication

When `COMMERCERANK_API_KEY` is set (always in demo mode; at least 24 characters), every route except `/health` requires the header
`X-API-Key: <key>`. The key is compared in constant time; a missing or wrong key returns `401 {"detail": "unauthorized"}`. Full mode also
needs `COMMERCERANK_ID_KEY`, the HMAC secret that maps customer ids to store keys; ids are never stored, echoed or logged.

## Endpoints

### `GET /health`

Liveness, no authentication. Demo mode returns `{"status": "ok"}`; full mode also returns the model version, snapshot, number of customers with
personalised lists, product count and uptime.

### `GET /ready`

Readiness: `200` when the store is loaded and its file-hash manifest is verified, otherwise `503`.

```json
{"status": "ready", "mode": "demo", "model_version": "persona-rule-v1", "snapshot": "...", "key_scheme": "demo-opaque",
 "manifest_verified": true, "recommendation_kind": "illustrative", "candidate": null, "built_at": "..."}
```

### `GET /recommendations/{customer_id}`

| Query parameter | Type | Default | Description |
|---|---|---|---|
| `top_k` | int, 1–50 | 12 | list length |
| `strategy` | `balanced` \| `relevance` | `balanced` | `balanced` applies the margin-weighted business score; `relevance` keeps the ranker order |
| `margin_weight` | float, 0–1 | 0.5 | weight `w` in `p × (1 + w × (margin / reference − 1))` |
| `exclude_out_of_stock` | bool | `true` | never show out-of-stock articles |
| `max_per_product_type` | int ≥ 1 | none | optional diversity cap |
| `max_promoted` | int ≥ 0 | none | optional cap on promoted articles |

Response (abridged):

```json
{
  "customer_ref": "demo-01",
  "model_version": "persona-rule-v1",
  "snapshot": "...",
  "personalized": true,
  "source": "illustrative_persona",
  "recommendation_kind": "illustrative",
  "relaxed_constraints": false,
  "policy": {"strategy": "balanced", "margin_weight": 0.5, "exclude_out_of_stock": true, "max_per_product_type": null, "max_promoted": null},
  "synthetic_business_fields": true,
  "recommendations": [
    {"rank": 1, "ranker_rank": 3, "article_id": "0123456789", "name": "...", "product_type": "T-shirt", "product_group": "Garment Upper body",
     "colour": "Black", "relevance_score": 0.81, "propensity": null, "business_score": 0.93, "inventory_status": "in_stock", "on_promotion": false}
  ]
}
```

- `customer_ref` is the demo id in demo mode and a keyed reference in full mode, never the customer id.
- `ranker_rank` is the article's position before the business policy, so clients can show how the policy moved it.
- `source` is `personalized`, `illustrative_persona` or `popularity_fallback`.
- `propensity` is the calibrated P(buy) in full mode and `null` for illustrative lists.

### `GET /products/{article_id}`

Catalogue attributes of a 10-digit article id plus its synthetic business fields (`list_price`, `unit_margin`, `margin_rate`,
`on_promotion`, `inventory_status`, `business_priority`, all under `synthetic_business_fields` with `"synthetic": true`). Unknown article:
`404 {"detail": "unknown article"}`.

### Full mode only

| Route | Description |
|---|---|
| `POST /recommendations/batch` | body `{"customer_ids": [...1–100 ids], "top_k": 12, "strategy": "balanced", "margin_weight": 0.5}`; results in request order |
| `GET /metrics` | latency percentiles, request counts, error / fallback / empty-list rates |
| `GET /metrics/prometheus` | the same metrics in Prometheus text format |
| `GET /alerts` | alert rules evaluated on the current metrics |
| `GET /docs`, `/redoc`, `/openapi.json` | interactive OpenAPI documentation |

## Errors

| Status | When |
|---|---|
| 401 | missing or wrong `X-API-Key` |
| 404 | unknown demo id (uniform response), unknown article, or a route that does not exist in demo mode |
| 422 | invalid parameter (for example `top_k` out of range, or a malformed customer id in full mode) |
| 500 | unexpected error; the body never contains internal details |
| 503 | `/ready` while the store is not verified |

## Example

```bash
export COMMERCERANK_API_KEY=...            # the key configured for the service
curl -s -H "X-API-Key: $COMMERCERANK_API_KEY" \
  "http://127.0.0.1:8000/recommendations/demo-01?top_k=12&strategy=balanced&margin_weight=0.5"
```

Locally with Docker Compose the API is reachable only from the UI container; run it directly with
`COMMERCERANK_MODE=demo COMMERCERANK_ARTIFACTS=deploy_demo/store COMMERCERANK_API_KEY=... uv run uvicorn commercerank.serving.app:app`
to call it from the host.
