# Purpose: Typed adapter dataclasses and identifier allowlist validator for
#          supplied triples, provenance episodes, and fixture bundles.
# Architectural layer: python/geomem (geomem.ground).
# Origin: Clean-room typed boundary models and identifier allowlist validator.
# Date: 2026-12-07
# Changes:
#   - Removed all references to graphiti_core from docstrings and imports.
#   - Moved `_IDENTIFIER_RE_SOURCE`, `IdentifierValidationError`, and
#     `_check_identifier` directly into `models.py` so `validate.py` has zero
#     dependency on any backend client module.

"""Typed boundary models and identifier sanitization for `geomem.ground`."""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from typing import Any, Optional

_IDENTIFIER_RE_SOURCE = r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$"
_IDENTIFIER_RE = re.compile(_IDENTIFIER_RE_SOURCE)


class IdentifierValidationError(ValueError):
    """Raised when a group_id, node_type, or relation_type fails allowlist sanitization."""


def _check_identifier(value: str, kind: str) -> None:
    """Validate an identifier against the strict alphanumeric/underscore/hyphen allowlist."""
    if not isinstance(value, str) or not _IDENTIFIER_RE.match(value):
        raise IdentifierValidationError(
            f"invalid {kind} {value!r}: must match {_IDENTIFIER_RE_SOURCE}"
        )


@dataclass(frozen=True)
class SuppliedTriple:
    """One caller-supplied structural fact: source --relation_type--> target.

    Identity is by exact (group_id, node_type, canonical_name) match -- not
    semantic grounding. Two triples naming the same (type, name) pair resolve
    to the same node.
    """

    source_name: str
    source_type: str
    relation_type: str
    target_name: str
    target_type: str
    group_id: str
    is_primary_parent: bool = False
    valid_from: Optional[datetime.datetime] = None
    valid_to: Optional[datetime.datetime] = None
    episode_id: Optional[str] = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdapterEpisode:
    """One episode: a provenance-bearing unit of supplied or extracted content."""

    episode_id: str
    group_id: str
    source_type: str  # "supplied" | "text" | "message" | "json"
    content: str
    source_uri: str = ""
    source_version: str = "1"
    reference_time: Optional[datetime.datetime] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FixtureBundle:
    """A synthetic fixture grouping triples and episodes under one group_id."""

    triples: list[SuppliedTriple]
    episodes: list[AdapterEpisode] = field(default_factory=list)
    group_id: str = "fixture"
