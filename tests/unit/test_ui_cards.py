"""Product cards and the 'why this rank' panel (A3, J4): safe text, missing fields, and only signals the API returns."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
from ui_cards import NA, card, clean, explanation, md_escape  # noqa: E402

from commercerank.serving.app import Item  # noqa: E402

API_FIELDS = set(Item.model_fields)
ITEM = {"rank": 2, "ranker_rank": 5, "article_id": "0123456789", "name": "Tee", "product_type": "T-shirt", "product_group": "Garment",
        "colour": "Black", "relevance_score": 1.5, "propensity": 0.0412, "business_score": 0.0501, "inventory_status": "low_stock",
        "on_promotion": True}  # fmt: skip


def test_explanation_shows_only_api_signals_and_labels_the_rest_not_available():
    rows = dict(explanation(ITEM))
    assert rows["Ranker position → shown position"] == "5 → 2"
    assert rows["Purchase propensity (calibrated, model-based)"] == "0.0412"
    assert rows["Business score (propensity × synthetic-margin term)"] == "0.05010"
    assert rows["Stock (synthetic)"] == "Low stock" and rows["Promotion (synthetic)"] == "yes"
    assert rows["Candidate source (repurchase, ALS, content, popularity)"] == "not available in this build"
    assert {"ranker_rank", "rank", "propensity", "business_score", "inventory_status", "on_promotion"} <= API_FIELDS


def test_fallback_items_without_scores_show_not_available():
    rows = dict(explanation({"rank": 1, "article_id": "0000000001", "name": "x"}))
    assert (
        rows["Ranker position → shown position"] == NA and rows["Purchase propensity (calibrated, model-based)"] == NA
    )


def test_cards_escape_markdown_and_html_and_cut_long_or_empty_text():
    c = card({**ITEM, "name": "<b>bold</b> *x* [l](u)", "colour": None, "product_type": "  "})
    assert "<b>" not in c["title"] and "\\<b\\>" in c["title"] and "\\*x\\*" in c["title"]
    assert c["type"] == "not available" and "not available" in c["colour"]
    assert clean("a" * 100, 60).endswith("…") and len(clean("a" * 100, 60)) == 60
    assert clean("line\nbreak\ttab\x07") == "line break tab"
    assert md_escape("a_b") == "a\\_b"


def test_persona_explanation_never_shows_a_propensity_or_ranker_claim_and_stays_short():
    rows = dict(explanation({**ITEM, "propensity": None, "relevance_score": 0.82}, illustrative=True))
    assert rows["Match score (0-1)"] == "0.820" and rows["Position before → after business policy"] == "5 → 2"
    assert rows["Stock"] == "Low stock" and rows["Promotion"] == "yes"
    assert not any(
        "ropensity" in k or "anker" in k or "model" in k.lower() for k in rows
    )  # no model claim for a persona list
    text = " ".join(f"{k} {v}" for k, v in rows.items()).lower()
    assert not any(w in text for w in ("demo", "illustrative", "synthetic"))  # one shared footer carries the disclosure


def test_featured_profile_has_a_local_optimised_image_and_traits_that_match_the_persona_config():
    import yaml
    from PIL import Image
    from ui_cards import ASSETS, FEATURED, PROFILE_VISUALS

    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / "configs" / "demo_personas.yaml").read_text())["personas"]
    assert FEATURED == "demo-01" and FEATURED in cfg and set(PROFILE_VISUALS) == {FEATURED}  # one photo, one default
    visual = PROFILE_VISUALS[FEATURED]
    image = ASSETS / visual["image"]
    assert image.is_file() and image.stat().st_size < 150_000  # local, web-sized
    with Image.open(image) as im:
        assert im.format == "JPEG" and im.size == (720, 1080) and not im.getexif()  # 2:3, no metadata
    credits = (ASSETS / "personas" / "CREDITS.md").read_text()
    assert "everyday-womenswear.jpg" in credits and "Pexels License" in credits and "Jonathan Borba" in credits
    assert "Pexels" in visual["credit"]
    traits = dict(visual["traits"])
    persona = cfg[FEATURED]
    palette = {c.lower() for c in persona["colours"]}
    assert {w.lower() for w in ("Black", "White", "Beige")} <= palette and "black, white and beige" in traits[
        "Palette"
    ].lower()
    top_index = max(persona["index_group"], key=persona["index_group"].get)
    assert top_index == "Ladieswear" and traits["Shops"] == "Womenswear"
    top_groups = sorted(persona["product_group"], key=persona["product_group"].get, reverse=True)[:2]
    assert top_groups == ["Garment Upper body", "Garment Lower body"] and "tops and trousers" in traits["Style"]
