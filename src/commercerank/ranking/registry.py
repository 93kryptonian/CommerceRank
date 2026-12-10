"""Feature registry (P0-1): every model feature is classified as exactly one of ``point_in_time`` or ``snapshot``.

``configs/feature_registry.yaml`` declares the classification and the four attribution variants. This module loads it
and enforces it:

* every name returned by ``dataset.feature_names`` must be classified, once, and nothing else may be listed
  (a new feature without an entry fails ``check_covers``);
* a variant declared ``point_in_time`` may not contain a snapshot feature (``assert_declaration``);
* variants keep the order of ``feature_names`` so a feature list is deterministic and ``none`` equals v2 exactly.

The registry records declared provenance and checks configuration integrity. It does not prove that a ``point_in_time``
feature is temporally valid; that is the job of the cutoff tests on the feature-generation code. The snapshot columns
come from one untimestamped table, so historical leakage can be neither proved nor excluded from the data alone.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

from commercerank.config import CONFIG_DIR
from commercerank.ranking.dataset import STATIC_COLS, feature_names

REGISTRY_PATH = CONFIG_DIR / "feature_registry.yaml"
FeatureClass = Literal["point_in_time", "snapshot"]
VARIANT_NAMES = ("v1-full", "age-only", "no-age", "none")


class RegistryError(Exception):
    """The feature registry and the feature list disagree, or a declaration is violated."""


class FeatureEntry(BaseModel):
    name: str
    # Literal rejects any other class, so "exactly one of the two" holds per entry
    # (the field is called ``class`` in YAML and ``kind`` in code, as ``class`` is reserved).
    kind: FeatureClass
    group: str

    @model_validator(mode="before")
    @classmethod
    def _rename(cls, data: dict) -> dict:  # type: ignore[type-arg]
        if isinstance(data, dict) and "class" in data:
            data = {**data, "kind": data["class"]}
            data.pop("class")
        return data


class VariantSpec(BaseModel):
    declared: Literal["point_in_time", "with_snapshot"]
    expected_count: int
    snapshot_features: list[str]


class Registry(BaseModel):
    registry_version: str
    features: list[FeatureEntry]
    variants: dict[str, VariantSpec]

    @model_validator(mode="after")
    def _check(self) -> Registry:
        names = [f.name for f in self.features]
        dup = sorted(n for n, c in Counter(names).items() if c > 1)
        if dup:
            raise ValueError(f"feature listed more than once (would be in several groups): {dup}")
        snap = {f.name for f in self.features if f.kind == "snapshot"}
        if snap != set(STATIC_COLS):
            raise ValueError(
                f"snapshot class must be exactly the STATIC_COLS {sorted(STATIC_COLS)}, got {sorted(snap)}"
            )
        if tuple(sorted(self.variants)) != tuple(sorted(VARIANT_NAMES)):
            raise ValueError(f"variants must be exactly {VARIANT_NAMES}")
        for vname, v in self.variants.items():
            if not set(v.snapshot_features) <= snap:
                raise ValueError(f"variant {vname!r} keeps non-snapshot or unknown features as snapshot features")
            if v.declared == "point_in_time" and v.snapshot_features:
                raise ValueError(f"variant {vname!r} is declared point_in_time but keeps snapshot features")
        return self

    # ------------------------------------------------------------------ queries
    def classes(self) -> dict[str, FeatureClass]:
        return {f.name: f.kind for f in self.features}

    def snapshot_features(self) -> list[str]:
        return [f.name for f in self.features if f.kind == "snapshot"]

    def check_covers(self, features: list[str]) -> None:
        """Every feature is classified, and the registry lists nothing that is not a feature (both directions)."""
        classified = set(self.classes())
        missing = [f for f in features if f not in classified]
        extra = sorted(classified - set(features))
        if missing:
            raise RegistryError(f"features without a classification in the registry: {missing}")
        if extra:
            raise RegistryError(f"registry entries that are not model features (stale?): {extra}")
        if len(set(features)) != len(features):
            raise RegistryError("feature list contains duplicates")

    def variant_features(self, variant: str, base: list[str] | None = None) -> list[str]:
        """Ordered feature list of ``variant``: ``feature_names`` minus the snapshot columns the variant removes."""
        if variant not in self.variants:
            raise RegistryError(f"unknown variant {variant!r}; choose one of {VARIANT_NAMES}")
        base = feature_names(include_static=True) if base is None else base
        self.check_covers(base)
        spec = self.variants[variant]
        snap = set(self.snapshot_features())
        out = [f for f in base if f not in snap or f in spec.snapshot_features]
        self.assert_declaration(variant, out)
        if len(out) != spec.expected_count:
            raise RegistryError(f"variant {variant!r} has {len(out)} features, expected {spec.expected_count}")
        return out

    def assert_declaration(self, variant: str, features: list[str]) -> None:
        """A variant declared ``point_in_time`` may not contain a snapshot or unclassified feature."""
        spec = self.variants[variant]
        classes = self.classes()
        unclassified = [f for f in features if f not in classes]
        if unclassified:
            raise RegistryError(f"variant {variant!r} contains unclassified features: {unclassified}")
        if spec.declared == "point_in_time":
            bad = [f for f in features if classes[f] == "snapshot"]
            if bad:
                raise RegistryError(
                    f"variant {variant!r} is declared point_in_time but contains snapshot features {bad}"
                )
        else:
            wrong = [f for f in features if classes[f] == "snapshot" and f not in spec.snapshot_features]
            if wrong:
                raise RegistryError(f"variant {variant!r} contains snapshot features it does not declare: {wrong}")


def assert_point_in_time(features: list[str], registry: Registry) -> None:
    """Raise unless every feature is classified ``point_in_time`` (for any configuration declared point-in-time)."""
    classes = registry.classes()
    bad = [f for f in features if classes.get(f) != "point_in_time"]
    if bad:
        raise RegistryError(f"not point_in_time (snapshot or unclassified): {bad}")


def feature_hash(features: list[str]) -> str:
    """SHA-256 of the ordered feature list (order matters: LightGBM features are positional)."""
    return hashlib.sha256(json.dumps(features).encode()).hexdigest()


def load_registry(path: Path = REGISTRY_PATH) -> Registry:
    with path.open() as f:
        return Registry(**yaml.safe_load(f))
