"""HTTP client for the FastAPI service (client mode of the Streamlit app). Standard library only.

Every failure becomes an ``ApiError`` with a plain-language message; the UI never shows a stack trace or a raw response body.
"""

from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

TIMEOUT_S = 5.0
TIMEOUT_ENV = (
    "COMMERCERANK_API_TIMEOUT"  # seconds; a Free-tier API that slept needs about a minute to wake (Render sets 75)
)


def default_timeout() -> float:
    try:
        return max(1.0, min(float(os.environ.get(TIMEOUT_ENV, TIMEOUT_S)), 120.0))
    except ValueError:
        return TIMEOUT_S


@dataclass
class ApiError(Exception):
    kind: str  # unreachable | timeout | unauthorized | not_found | bad_request | server_error | bad_response
    message: str

    def __str__(self) -> str:
        return self.message


MESSAGES = {
    "unreachable": "The recommendation service is not reachable right now. It may be starting up; please retry in a moment.",
    "timeout": "The recommendation service took too long to answer. Please retry.",
    "unauthorized": "The app is not authorised to call the recommendation service (configuration problem).",
    "not_found": "This profile is not available.",
    "bad_request": "The request was not accepted by the recommendation service.",
    "server_error": "The recommendation service had an internal problem. Please retry.",
    "bad_response": "The recommendation service sent an answer the app could not read.",
}


def normalize_base_url(value: str) -> str:
    """A full URL (``https://...onrender.com``, ``http://api:8000``) stays as is; a bare ``host:port`` gets ``http://``."""
    value = value.strip().rstrip("/")
    return value if "://" in value else f"http://{value}"


class ApiClient:
    def __init__(self, base_url: str, api_key: str | None = None, timeout: float | None = None) -> None:
        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key
        self.timeout = default_timeout() if timeout is None else timeout

    def _get(self, path: str, query: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
        req = urllib.request.Request(url, headers={"X-API-Key": self.api_key} if self.api_key else {})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = r.read()
        except urllib.error.HTTPError as e:
            kind = {401: "unauthorized", 403: "unauthorized", 404: "not_found", 422: "bad_request"}.get(e.code)
            kind = kind or ("server_error" if e.code >= 500 else "bad_request")
            raise ApiError(kind, MESSAGES[kind]) from None
        except TimeoutError:
            raise ApiError("timeout", MESSAGES["timeout"]) from None
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            is_timeout = isinstance(getattr(e, "reason", None), TimeoutError | socket.timeout)
            kind = "timeout" if is_timeout else "unreachable"
            raise ApiError(kind, MESSAGES[kind]) from None
        try:
            data = json.loads(body)
        except ValueError:
            raise ApiError("bad_response", MESSAGES["bad_response"]) from None
        if not isinstance(data, dict):
            raise ApiError("bad_response", MESSAGES["bad_response"])
        return data

    def ready(self) -> dict[str, Any]:
        try:
            return self._get("/ready")
        except ApiError as e:
            if e.kind == "server_error":  # /ready answers 503 while the store is not verified
                return {"status": "not ready"}
            raise

    def recommendations(self, demo_id: str, top_k: int, strategy: str, margin_weight: float) -> dict[str, Any]:
        data = self._get(f"/recommendations/{urllib.parse.quote(demo_id, safe='')}",
                         {"top_k": top_k, "strategy": strategy, "margin_weight": margin_weight})  # fmt: skip
        if not isinstance(data.get("recommendations"), list):
            raise ApiError("bad_response", MESSAGES["bad_response"])
        return data
