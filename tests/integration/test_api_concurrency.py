from __future__ import annotations

import asyncio

import httpx

from commercerank.serving.app import create_app

from .conftest import CUST_A, IDENT  # noqa: TID252


def test_parallel_requests_get_identical_answers_and_metrics_stay_exact(make_store):
    """Many concurrent requests share the store and the metrics collector: nothing may be lost or corrupted."""
    app = create_app(make_store(), identity=IDENT)
    unknown = "e" * 64

    async def scenario():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                sem = asyncio.Semaphore(32)

                async def call(path):
                    async with sem:
                        return await client.get(path)

                paths = [
                    f"/recommendations/{CUST_A}?top_k=3",
                    f"/recommendations/{unknown}?top_k=1",
                    "/recommendations/not-an-id",
                    "/health",
                ] * 100
                responses = await asyncio.gather(*(call(p) for p in paths))
                metrics = (await client.get("/metrics")).json()
        return paths, responses, metrics

    paths, responses, m = asyncio.run(scenario())
    assert [r.status_code for r in responses] == [200, 200, 422, 200] * 100
    known = {r.text for p, r in zip(paths, responses, strict=True) if p.startswith(f"/recommendations/{CUST_A}")}
    assert len(known) == 1  # every concurrent call returned the identical body
    assert m["request_count"] == 400 and m["recommendation_requests"] == 200 and m["error_count"] == 0
    assert m["requests_by_status"] == {"200": 300, "422": 100} and m["fallback_rate"] == 0.5
    assert m["latency_ms"]["window"] == 400
