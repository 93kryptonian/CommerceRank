from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from commercerank.serving.app import create_app
from commercerank.serving.store import load_store

from .conftest import CUST_A, IDENT, POOL_A  # noqa: TID252

KEY_A = IDENT.store_key(CUST_A)

# Each case breaks exactly one property of an otherwise valid store.
BAD_CASES = {
    "missing meta key": ({"meta": {"model_version": "t", "snapshot": "s"}}, "reference_margin"),
    "raw-id store (no key scheme)": ({"meta": {"model_version": "t", "snapshot": "s", "reference_margin": 0.02}}, "key_scheme"),
    "raw id instead of a keyed id": ({"pool_rows": [(CUST_A, 1, *POOL_A[0])]}, "do not follow"),
    "missing pool column": ({"drop_pool_cols": ("propensity",)}, "misses columns"),
    "article missing from products": ({"products": [{"article_idx": 1, "article_id": f"{1:010d}", "prod_name": "x", "product_type_name": "T", "product_group_name": "G", "department_name": "D",
                                                     "colour_group_name": "B", "list_price": 0.1, "unit_margin": 0.1, "estimated_margin_rate": 0.5, "promotion_flag": False,
                                                     "inventory_status": "in_stock", "business_priority": 1}]}, "missing from products"),
    "duplicate candidates": ({"pool_rows": [(KEY_A, 1, *POOL_A[0]), (KEY_A, 2, *POOL_A[0])]}, "duplicate candidates"),
    "propensity above 1": ({"pool_rows": [(KEY_A, 1, 1, 9.0, 1.5, 0.01, False, "in_stock", 1, 1)]}, "propensity"),
    "pool not sorted by customer": ({"pool_rows": [("hk_" + "f" * 64, 1, *POOL_A[0]), (KEY_A, 1, *POOL_A[1])]}, "sorted"),
    "unknown inventory status": ({"pool_rows": [(KEY_A, 1, 1, 9.0, 0.1, 0.01, False, "maybe", 1, 1)]}, "unknown inventory_status"),
}  # fmt: skip


@pytest.mark.parametrize("case", list(BAD_CASES))
def test_a_broken_store_fails_at_load_not_on_a_later_request(make_store, case):
    kwargs, message = BAD_CASES[case]
    directory = make_store(**kwargs)
    with pytest.raises(ValueError, match=message):  # a specific, readable error for each broken property
        load_store(directory)


def test_the_app_refuses_to_start_on_a_broken_store(make_store):
    directory = make_store(**BAD_CASES["article missing from products"][0])
    with pytest.raises(ValueError, match="missing from products"), TestClient(create_app(directory, identity=IDENT)):
        pass


def test_the_app_refuses_a_store_built_with_another_secret(make_store):
    from commercerank.serving.identity import IdentityKey

    other = IdentityKey("another-secret-" + "1" * 32)
    with pytest.raises(ValueError, match="key_id mismatch"), TestClient(create_app(make_store(), identity=other)):
        pass


def test_a_valid_store_loads_and_serves(make_store):
    store = load_store(make_store())
    assert store.n_customers == 1 and store.has_customer(KEY_A) and not store.has_customer(CUST_A)  # keyed, never raw
    with TestClient(create_app(make_store(), identity=IDENT)) as client:
        assert client.get(f"/recommendations/{CUST_A}").status_code == 200
