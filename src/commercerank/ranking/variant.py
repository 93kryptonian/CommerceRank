"""Model variant switch (COMMERCERANK_VARIANT): lets v2 be built beside v1 without overwriting v1 artifacts or reports.

The default is v1, the promoted champion. v2 is a candidate: build it with COMMERCERANK_VARIANT=v2; it is promoted only
after the evaluation gate passes or its owner makes a decision on the failing rule.
v1  all 128 features, including the age / club-status snapshot columns (s_*)      -> lgbm_v1, propensity_v1
v2  the 122 features without the snapshot columns (UU PDP data minimisation)      -> lgbm_v2, propensity_v2
Anything else is rejected, so a typo cannot silently train an unlisted variant.
"""

from __future__ import annotations

import os
from pathlib import Path

VARIANTS = ("v1", "v2")
VARIANT = os.environ.get("COMMERCERANK_VARIANT", "v1")
if VARIANT not in VARIANTS:
    raise ValueError(f"COMMERCERANK_VARIANT must be one of {VARIANTS}, got {VARIANT!r}")

RANKER_DIR = f"lgbm_{VARIANT}"
PROPENSITY_DIR = f"propensity_{VARIANT}"
SCORES_FILE = f"scores_propensity_{VARIANT}.parquet"
MODEL_VERSION = f"commercerank-{VARIANT}"
INCLUDE_STATIC = VARIANT == "v1"


def reports_dir(base: Path) -> Path:
    """v1 reports stay in place; other variants write to reports/<variant>/ so v1 evidence is never overwritten."""
    out = base if VARIANT == "v1" else base / VARIANT
    out.mkdir(parents=True, exist_ok=True)
    return out
