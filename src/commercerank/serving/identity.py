"""Keyed customer identity for serving (P0-8).

The serving store is never keyed by the raw customer id. Each id is replaced by ``HMAC-SHA256(secret, "store:" + id)``,
written with an ``hk_`` prefix. Without the secret, nobody can link a store key to an id, even someone who holds the
public Kaggle id list. Logs carry a separate, shorter keyed reference, ``HMAC(secret, "log:" + id)[:12]``. The two are
domain-separated, so a log line cannot be joined to a store row without the secret either.

The secret comes only from the environment (``COMMERCERANK_ID_KEY``): a git-ignored ``.env`` locally, a platform secret
or SSM SecureString when deployed. It is never committed, printed or logged. ``key_id`` is a non-reversible fingerprint
of the secret, stored in the store's ``meta.json`` so the API refuses a store that was built with a different secret.

Demo stores use opaque ids (``demo-01`` ...) chosen at build time. They contain nothing derived from a real id, so they
need no secret (key scheme ``demo-opaque``).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re

KEY_ENV = "COMMERCERANK_ID_KEY"
MIN_SECRET_CHARS = 32
SCHEME_HMAC = "hmac-sha256"
SCHEME_DEMO = "demo-opaque"
KEY_SCHEMES = (SCHEME_HMAC, SCHEME_DEMO)
STORE_KEY_PREFIX = "hk_"
STORE_KEY_RE = re.compile(r"^hk_[0-9a-f]{64}$")
DEMO_ID_RE = re.compile(r"^demo-[a-z0-9]{2,12}$")


class IdentityKey:
    """Holds the HMAC secret; ``repr`` and ``str`` never show it."""

    __slots__ = ("_secret",)

    def __init__(self, secret: str | bytes) -> None:
        raw = secret.encode() if isinstance(secret, str) else secret
        if len(raw) < MIN_SECRET_CHARS:
            raise ValueError(f"{KEY_ENV} must be at least {MIN_SECRET_CHARS} characters")
        self._secret = raw

    @classmethod
    def from_env(cls, required: bool = True) -> IdentityKey | None:
        value = os.environ.get(KEY_ENV, "")
        if not value:
            if required:
                hint = "python -c 'import secrets; print(secrets.token_hex(32))'"
                raise RuntimeError(f"{KEY_ENV} is not set (generate one with: {hint})")
            return None
        return cls(value)

    def _mac(self, domain: str, value: str) -> str:
        return hmac.new(self._secret, f"{domain}:{value}".encode(), hashlib.sha256).hexdigest()

    def store_key(self, customer_id: str) -> str:
        return STORE_KEY_PREFIX + self._mac("store", customer_id)

    def log_ref(self, customer_id: str) -> str:
        return self._mac("log", customer_id)[:12]

    @property
    def key_id(self) -> str:
        return self._mac("key-id", "commercerank")[:12]

    def __repr__(self) -> str:
        return f"IdentityKey(key_id={self.key_id})"

    __str__ = __repr__
