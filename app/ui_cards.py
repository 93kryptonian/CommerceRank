"""Product cards generated from article metadata only (owner decision D-A: no product photos; the one persona photo is a style image).

Pure functions so they can be tested without Streamlit. Every text field is escaped for Markdown and the app never enables
raw HTML, so an article name such as ``<script>`` is shown as text. Missing fields render as "not available".
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

NA = "not available"
FEATURED = "demo-01"  # the profile selected on a fresh session: Everyday womenswear (the largest catalogue group, neutral basics)
ASSETS = Path(__file__).resolve().parent / "assets"
# Profile presentation for personas that have a photo (the other profiles stay text-only). The traits restate configs/demo_personas.yaml
# in product language (checked against it by tests/unit/test_ui_cards.py); the photo is a style illustration, not a customer.
PROFILE_VISUALS: dict[str, dict[str, Any]] = {
    "demo-01": {
        "image": "personas/everyday-womenswear.jpg",
        "credit": "Photo: Jonathan Borba / Pexels",
        "traits": [
            ("Style", "Everyday basics: tops and trousers"),
            ("Palette", "Black, white and beige"),
            ("Shops", "Womenswear"),
        ],
    },
}
MAX_NAME = 60
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$&])")
SWATCH = {
    "black": "⬛", "white": "⬜", "grey": "◻️", "dark grey": "⬛", "light grey": "⬜", "red": "🟥", "dark red": "🟥", "pink": "🟪",
    "light pink": "🟪", "blue": "🟦", "dark blue": "🟦", "light blue": "🟦", "green": "🟩", "dark green": "🟩", "yellow": "🟨",
    "orange": "🟧", "beige": "🟫", "brown": "🟫", "purple": "🟪", "turquoise": "🟦",
}  # fmt: skip


def md_escape(text: str) -> str:
    return _MD_SPECIAL.sub(r"\\\1", text)


def clean(value: Any, max_len: int | None = None) -> str:
    """Plain, single-line text for display: None/empty -> 'not available'; control characters removed; long text cut."""
    if value is None:
        return NA
    text = " ".join(str(value).split())
    text = "".join(ch for ch in text if ch.isprintable())
    if not text:
        return NA
    if max_len and len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text


def swatch(colour: Any) -> str:
    return SWATCH.get(clean(colour).lower(), "▫️")


def stock_badge(status: Any) -> str:
    return {"in_stock": "In stock", "low_stock": "Low stock", "out_of_stock": "Out of stock"}.get(
        status, "Stock not available"
    )


def card(item: dict[str, Any]) -> dict[str, str]:
    """Display strings (Markdown-escaped) for one recommended article."""
    promo = item.get("on_promotion")
    return {
        "title": md_escape(clean(item.get("name"), MAX_NAME)),
        "type": md_escape(clean(item.get("product_type"))),
        "group": md_escape(clean(item.get("product_group"))),
        "colour": f"{swatch(item.get('colour'))} {md_escape(clean(item.get('colour')))}",
        "stock": stock_badge(item.get("inventory_status")),
        "promo": "On promotion" if promo else ("No promotion" if promo is False else "Promotion not available"),
        "article": md_escape(clean(item.get("article_id"))),
    }


def explanation(item: dict[str, Any], illustrative: bool = False) -> list[tuple[str, str]]:
    """The 'why this rank' signals that exist in the API response; anything else is stated as not available.

    For a persona list (``illustrative``) the order comes from a documented rule, not from the model, so no propensity exists and
    none is shown; the rows stay short because the screen carries one shared disclosure (the footer) and the technical view has the
    details. The model rows keep their full labels.
    """

    def num(v: Any, fmt: str) -> str:
        return NA if v is None else format(v, fmt)

    rr = item.get("ranker_rank")
    position = f"{rr} → {item.get('rank')}" if rr is not None else NA
    promo = "yes" if item.get("on_promotion") else ("no" if item.get("on_promotion") is False else NA)
    if illustrative:
        return [
            ("Position before → after business policy", position),
            ("Match score (0-1)", num(item.get("relevance_score"), ".3f")),
            ("Business score", num(item.get("business_score"), ".5f")),
            ("Stock", stock_badge(item.get("inventory_status"))),
            ("Promotion", promo),
        ]
    return [
        ("Ranker position → shown position", position),
        ("Purchase propensity (calibrated, model-based)", num(item.get("propensity"), ".4f")),
        ("Business score (propensity × synthetic-margin term)", num(item.get("business_score"), ".5f")),
        ("Stock (synthetic)", stock_badge(item.get("inventory_status"))),
        ("Promotion (synthetic)", promo),
        ("Candidate source (repurchase, ALS, content, popularity)", "not available in this build"),
        ("Per-item reason codes", "not available in this build"),
    ]
