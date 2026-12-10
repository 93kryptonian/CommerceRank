"""JSON helpers."""

from __future__ import annotations

from typing import Any


def round_floats(obj: Any, ndigits: int = 9) -> Any:
    """Round every float in a nested structure so reruns write byte-identical reports.

    Parallel aggregation changes the last bits of float sums (~1e-16); rounding at 9 d.p. hides that without
    affecting any reported digit.
    """
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, ndigits) for v in obj]
    return obj
