"""FastAPI recommendation service.

    GET  /health                       liveness (no authentication; in demo mode it returns only {"status": "ok"})
    GET  /ready                        readiness: store loaded and its file hashes verified (503 otherwise)
    GET  /recommendations/{customer_id}?top_k=12&strategy=balanced&margin_weight=0.5
    POST /recommendations/batch        (full mode only)
    GET  /products/{article_id}
    GET  /metrics, /metrics/prometheus, /alerts, /docs   (full mode only)

Modes (``COMMERCERANK_MODE``):
    full  the HMAC-keyed store (``key_scheme: hmac-sha256``). Callers send the 64-character customer id; the service maps it
          to the store key with the secret in ``COMMERCERANK_ID_KEY`` and never stores, echoes or logs it. Unknown ids get the
          popularity fallback (``personalized: false``), which tells a caller whether an id is known: that membership
          signal stays an open item until access control (roadmap P1-9) for any non-private deployment.
    demo  the public-safe demo store (``key_scheme: demo-opaque``): only its listed demo ids are accepted, and any other value
          gets the same 404, so the API is not a membership oracle. ``COMMERCERANK_API_KEY`` is mandatory, and the docs,
          metrics, alerts and batch routes do not exist.

When ``COMMERCERANK_API_KEY`` is set (always in demo mode), every route except ``/health`` needs the ``X-API-Key`` header.
Run: ``COMMERCERANK_ARTIFACTS=artifacts/serving_hmac_none COMMERCERANK_ID_KEY=... uv run uvicorn commercerank.serving.app:app``.
Logs carry only a keyed reference (``customer_ref``), never the id. All commercial fields (margin, stock, promotion) are
SYNTHETIC and flagged as such in every response.
"""

from __future__ import annotations

import hmac
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, StringConstraints

from commercerank.monitoring.alerts import evaluate, prometheus_text
from commercerank.serving.identity import SCHEME_DEMO, SCHEME_HMAC, IdentityKey
from commercerank.serving.metrics import ServiceMetrics
from commercerank.serving.policy import NO_LIMIT, Policy, recommend
from commercerank.serving.store import ARTICLE_ID_RE, CUSTOMER_ID_RE, Store, load_store
from commercerank.utils.logging import get_logger

log = get_logger("commercerank.api")
MAX_TOP_K = 50
MODES = ("full", "demo")
API_KEY_ENV = "COMMERCERANK_API_KEY"
MIN_API_KEY_CHARS = 24
CustomerId = Annotated[str, StringConstraints(pattern=CUSTOMER_ID_RE.pattern)]
UNKNOWN_CUSTOMER = {"detail": "unknown customer"}


class Item(BaseModel):
    rank: int
    ranker_rank: int | None = None
    article_id: str
    name: str
    product_type: str | None = None
    product_group: str | None = None
    colour: str | None = None
    relevance_score: float | None = None
    propensity: float | None = None
    business_score: float | None = None
    inventory_status: str | None = None
    on_promotion: bool | None = None


class RecommendationResponse(BaseModel):
    customer_ref: str  # keyed reference (full mode) or the demo id (demo mode); never the customer id
    model_version: str
    snapshot: str
    personalized: bool
    source: str
    recommendation_kind: str = (
        "model"  # "illustrative": synthetic demo persona, rule-based list, not a model prediction
    )
    relaxed_constraints: bool
    policy: dict[str, Any]
    synthetic_business_fields: bool = True
    recommendations: list[Item]


class BatchRequest(BaseModel):
    customer_ids: list[CustomerId] = Field(min_length=1, max_length=100)
    top_k: int = Field(default=12, ge=1, le=MAX_TOP_K)
    strategy: Literal["balanced", "relevance"] = "balanced"
    margin_weight: float = Field(default=0.5, ge=0.0, le=1.0)


class BatchResponse(BaseModel):
    model_version: str
    snapshot: str
    results: list[RecommendationResponse]  # in request order


def _policy_dict(p: Policy) -> dict[str, Any]:
    cap = lambda v: None if v >= NO_LIMIT else v  # noqa: E731
    return {
        "strategy": p.strategy,
        "margin_weight": p.margin_weight,
        "exclude_out_of_stock": p.exclude_out_of_stock,
        "max_per_product_type": cap(p.max_per_product_type),
        "max_promoted": cap(p.max_promoted),
    }


def _check_store(st: Store, mode: str, identity: IdentityKey | None) -> None:
    """Refuse a store that does not match the mode or the secret; fail at start-up, never on a later request."""
    if mode == "demo":
        if st.key_scheme != SCHEME_DEMO or not st.meta.get("demo_ids"):
            raise ValueError("demo mode serves only a demo store (key_scheme demo-opaque with demo_ids)")
        return
    if st.key_scheme != SCHEME_HMAC:
        raise ValueError("full mode serves only an HMAC-keyed store (key_scheme hmac-sha256)")
    if identity is None:
        raise RuntimeError("full mode needs COMMERCERANK_ID_KEY")
    if st.meta.get("key_id") != identity.key_id:
        raise ValueError("the store was built with a different COMMERCERANK_ID_KEY (key_id mismatch)")


def create_app(
    artifacts_dir: Path | str | None = None,
    store: Store | None = None,
    mode: str | None = None,
    identity: IdentityKey | None = None,
    api_key: str | None = None,
) -> FastAPI:
    directory = Path(artifacts_dir or os.environ.get("COMMERCERANK_ARTIFACTS", "artifacts/serving_hmac_none"))
    mode = mode or os.environ.get("COMMERCERANK_MODE", "full")
    if mode not in MODES:
        raise ValueError(f"COMMERCERANK_MODE must be one of {MODES}")
    api_key = api_key if api_key is not None else os.environ.get(API_KEY_ENV) or None
    if api_key is not None and len(api_key) < MIN_API_KEY_CHARS:
        raise ValueError(f"{API_KEY_ENV} must be at least {MIN_API_KEY_CHARS} characters")
    if mode == "demo" and api_key is None:
        raise RuntimeError(f"demo mode needs {API_KEY_ENV}")
    demo = mode == "demo"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ident = identity if identity is not None else (None if demo else IdentityKey.from_env())
        st = store if store is not None else load_store(directory)
        _check_store(st, mode, ident)
        app.state.store, app.state.identity = st, ident
        app.state.allowed = frozenset(st.meta.get("demo_ids", ())) if demo else frozenset()
        app.state.metrics = ServiceMetrics(st.meta["model_version"])
        log.info("store loaded", mode=mode, customers=st.n_customers, products=len(st.products),
                 version=st.meta["model_version"], manifest_verified=st.manifest_verified)  # fmt: skip
        yield

    app = FastAPI(
        title="CommerceRank recommendation service",
        version="1.1",
        lifespan=lifespan,
        docs_url=None if demo else "/docs",
        redoc_url=None if demo else "/redoc",
        openapi_url=None if demo else "/openapi.json",
    )

    @app.middleware("http")
    async def observe(request: Request, call_next):
        t0 = time.perf_counter()
        request.state.personalized, request.state.n_items, request.state.customer_ref = None, None, None
        if api_key is not None and request.url.path != "/health":
            given = request.headers.get("x-api-key", "")
            if not hmac.compare_digest(given.encode(), api_key.encode()):
                response = JSONResponse({"detail": "unauthorized"}, status_code=401)
                log.info("request", endpoint="unauthorized", status=401, ms=round((time.perf_counter() - t0) * 1000, 2))
                return response
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:  # unexpected failure: counted as a server error, never leaks details
            status, response = 500, JSONResponse({"detail": "internal error"}, status_code=500)
        ms = (time.perf_counter() - t0) * 1000
        route = request.scope.get("route")
        endpoint = (
            f"{request.method} {route.path}" if route is not None else "unmatched"
        )  # template, never the raw path
        metrics: ServiceMetrics | None = getattr(request.app.state, "metrics", None)
        if metrics is not None:
            metrics.record(endpoint, status, ms, request.state.personalized, request.state.n_items)
        log.info("request", endpoint=endpoint, status=status, ms=round(ms, 2), customer_ref=request.state.customer_ref)
        return response

    def _resolve(request: Request, customer_id: str) -> tuple[str, str]:
        """(store key, reference for logs and responses). Demo mode: unknown values get the same 404."""
        if not demo and not CUSTOMER_ID_RE.match(customer_id):
            raise HTTPException(status_code=422, detail="customer_id must be 64 lowercase hexadecimal characters")
        if demo:
            if customer_id not in request.app.state.allowed:
                raise HTTPException(status_code=404, detail=UNKNOWN_CUSTOMER["detail"])
            return customer_id, customer_id
        ident: IdentityKey = request.app.state.identity
        return ident.store_key(customer_id), ident.log_ref(customer_id)

    def _respond(request: Request, customer_id: str, top_k: int, policy: Policy) -> RecommendationResponse:
        st: Store = request.app.state.store
        key, ref = _resolve(request, customer_id)
        out = recommend(st, key, top_k, policy)
        request.state.personalized, request.state.n_items, request.state.customer_ref = (
            out["personalized"],
            len(out["items"]),
            ref,
        )
        return RecommendationResponse(
            customer_ref=ref, model_version=st.meta["model_version"], snapshot=st.meta["snapshot"], personalized=out["personalized"], source=out["source"],
            recommendation_kind=st.kind, relaxed_constraints=out["relaxed_constraints"], policy=_policy_dict(policy), recommendations=[Item(**i) for i in out["items"]],
        )  # fmt: skip

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        if demo:
            return {"status": "ok"}
        st: Store = request.app.state.store
        return {"status": "ok", "model_version": st.meta["model_version"], "snapshot": st.meta["snapshot"], "customers_with_personalised_lists": st.n_customers, "products": len(st.products),
                "uptime_seconds": request.app.state.metrics.snapshot()["uptime_seconds"]}  # fmt: skip

    @app.get("/ready")
    def ready(request: Request) -> JSONResponse:
        st: Store | None = getattr(request.app.state, "store", None)
        ok = st is not None and st.manifest_verified
        body: dict[str, Any] = {"status": "ready" if ok else "not ready", "mode": mode}
        if st is not None:
            body |= {"model_version": st.meta["model_version"], "snapshot": st.meta["snapshot"], "key_scheme": st.key_scheme,
                     "manifest_verified": st.manifest_verified, "recommendation_kind": st.kind, "candidate": st.meta.get("candidate"), "built_at": st.meta.get("built_at")}  # fmt: skip
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/recommendations/{customer_id}", response_model=RecommendationResponse)
    def recommendations(
        request: Request,
        customer_id: Annotated[
            str, PathParam(max_length=64, description="customer id (full mode) or demo id (demo mode)")
        ],
        top_k: Annotated[int, Query(ge=1, le=MAX_TOP_K)] = 12,
        strategy: Literal["balanced", "relevance"] = "balanced",
        margin_weight: Annotated[float, Query(ge=0.0, le=1.0)] = 0.5,
        exclude_out_of_stock: bool = True,
        max_per_product_type: Annotated[int | None, Query(ge=1)] = None,
        max_promoted: Annotated[int | None, Query(ge=0)] = None,
    ) -> RecommendationResponse:
        policy = Policy(strategy=strategy, margin_weight=margin_weight, exclude_out_of_stock=exclude_out_of_stock,
                        max_per_product_type=max_per_product_type or NO_LIMIT, max_promoted=NO_LIMIT if max_promoted is None else max_promoted)  # fmt: skip
        return _respond(request, customer_id, top_k, policy)

    @app.get("/products/{article_id}")
    def product(
        request: Request,
        article_id: Annotated[str, PathParam(pattern=ARTICLE_ID_RE.pattern, description="10-digit article id")],
    ) -> dict[str, Any]:
        rec = request.app.state.store.products.get(article_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="unknown article")
        return {
            "article_id": rec["article_id"], "name": rec["prod_name"], "product_type": rec["product_type_name"], "product_group": rec["product_group_name"],
            "department": rec["department_name"], "colour": rec["colour_group_name"],
            "synthetic_business_fields": {"synthetic": True, "list_price": rec["list_price"], "unit_margin": rec["unit_margin"], "margin_rate": rec["estimated_margin_rate"],
                                           "on_promotion": rec["promotion_flag"], "inventory_status": rec["inventory_status"], "business_priority": rec["business_priority"]},
        }  # fmt: skip

    if demo:
        return app

    @app.post("/recommendations/batch", response_model=BatchResponse)
    def batch(request: Request, body: BatchRequest) -> BatchResponse:
        st: Store = request.app.state.store
        policy = Policy(strategy=body.strategy, margin_weight=body.margin_weight)
        results = [_respond(request, cid, body.top_k, policy) for cid in body.customer_ids]
        request.state.customer_ref = None  # a batch has no single customer
        request.state.personalized = any(r.personalized for r in results)
        request.state.n_items = sum(len(r.recommendations) for r in results)
        return BatchResponse(model_version=st.meta["model_version"], snapshot=st.meta["snapshot"], results=results)

    @app.get("/metrics")
    def metrics(request: Request) -> dict[str, Any]:
        return request.app.state.metrics.snapshot()

    @app.get("/metrics/prometheus", response_class=PlainTextResponse)
    def metrics_prometheus(request: Request) -> str:
        return prometheus_text(request.app.state.metrics.snapshot())

    @app.get("/alerts")
    def alerts(request: Request) -> dict[str, Any]:
        fired = evaluate(request.app.state.metrics.snapshot())
        return {"status": "alerting" if fired else "ok", "alerts": fired}

    return app


app = create_app()  # for ``uvicorn commercerank.serving.app:app``; the secret and the store are read at start-up
