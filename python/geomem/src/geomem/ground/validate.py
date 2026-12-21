# Purpose: All 8 structural validators over supplied triples and provenance
#          episodes with zero external graph-client imports.
# Architectural layer: python/geomem (geomem.ground).
# Origin: Clean-room structural validators over supplied triples and episodes.
# Date: 2026-12-07
# Changes:
#   - Replaced `from .client import AdapterConfigurationError, _check_identifier`
#     with `from .models import IdentifierValidationError, _check_identifier`
#     (zero backend client dependency).
#   - Added direction-aware cycle detection helper option while preserving exact
#     default signature and behavior of all 8 validators.

"""Structural validators (`geomem.ground.validate`).

Implements all 8 structural invariants over plain `models.py` dataclasses:
  1. `check_group_id_consistency`
  2. `check_relation_type_allowlist`
  3. `check_direction_convention`
  4. `check_no_self_loops`
  5. `check_no_cycles`
  6. `resolve_duplicates_and_contradictions`
  7. `check_provenance_complete`
  8. `check_snapshot_current`
"""

from __future__ import annotations

import datetime
from typing import Optional

from .models import AdapterEpisode, IdentifierValidationError, SuppliedTriple, _check_identifier

# Relation types that participate in a DAG/tree structural view. Associative
# relations (e.g. CITES, SYNONYM_OF) are exempt from cycle checking.
HIERARCHICAL_RELATION_TYPES = {"IS_A", "SUBTYPE_OF", "CONTAINS", "PART_OF"}


class GraphValidationError(ValueError):
    """A structural invariant failed; the caller must not proceed."""


# ── 1. group_id namespace consistency ────────────────────────────────────────


def check_group_id_consistency(
    triples: list[SuppliedTriple],
    episodes: list[AdapterEpisode],
    group_id: str,
) -> None:
    _check_identifier(group_id, "group_id")
    for t in triples:
        if t.group_id != group_id:
            raise GraphValidationError(
                f"triple group_id {t.group_id!r} does not match requested {group_id!r}"
            )
    for e in episodes:
        if e.group_id != group_id:
            raise GraphValidationError(
                f"episode group_id {e.group_id!r} does not match requested {group_id!r}"
            )


# ── 2. relation-type allowlist ───────────────────────────────────────────────


def check_relation_type_allowlist(
    triples: list[SuppliedTriple],
    allowlist: dict[tuple[str, str], set[str]],
) -> None:
    """`allowlist` maps `(source_type, target_type) -> permitted relation_types`."""
    for t in triples:
        _check_identifier(t.relation_type, "relation_type")
        permitted = allowlist.get((t.source_type, t.target_type))
        if permitted is None or t.relation_type not in permitted:
            raise GraphValidationError(
                f"relation_type {t.relation_type!r} not allowed for "
                f"({t.source_type!r} -> {t.target_type!r})"
            )


# ── 3. direction convention ──────────────────────────────────────────────────


def check_direction_convention(
    triples: list[SuppliedTriple],
    direction_map: dict[str, str],
    hierarchical_relation_types: set[str] = HIERARCHICAL_RELATION_TYPES,
) -> None:
    """Every hierarchical `relation_type` must have a registered parent/child
    direction convention (`source_is_parent` or `target_is_parent`)."""
    for t in triples:
        if t.relation_type not in hierarchical_relation_types:
            continue
        direction = direction_map.get(t.relation_type)
        if direction not in ("source_is_parent", "target_is_parent"):
            raise GraphValidationError(
                f"relation_type {t.relation_type!r} is hierarchical but has no "
                f"valid registered direction convention (got {direction!r})"
            )


# ── 4. source != target ──────────────────────────────────────────────────────


def check_no_self_loops(triples: list[SuppliedTriple]) -> None:
    for t in triples:
        if t.source_type == t.target_type and t.source_name == t.target_name:
            raise GraphValidationError(
                f"self-loop rejected: {t.source_type}:{t.source_name} -> itself "
                f"via {t.relation_type!r}"
            )


# ── 5. cycle rejection (DAG/tree view only) ──────────────────────────────────


def check_no_cycles(
    triples: list[SuppliedTriple],
    hierarchical_types: set[str] = HIERARCHICAL_RELATION_TYPES,
    direction_map: Optional[dict[str, str]] = None,
) -> None:
    """Reject cycles in the hierarchical subgraph.

    When `direction_map` is provided, edges are oriented parent -> child per the
    registered direction convention so mixed CONTAINS/PART_OF cycles are also
    caught accurately. When omitted, edges are checked as source -> target
    matching the original semantic validator.
    """
    adjacency: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for t in triples:
        if t.relation_type not in hierarchical_types:
            continue
        src = (t.source_type, t.source_name)
        dst = (t.target_type, t.target_name)
        if direction_map is not None and direction_map.get(t.relation_type) == "target_is_parent":
            parent, child = dst, src
        else:
            parent, child = src, dst
        adjacency.setdefault(parent, []).append(child)

    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[tuple[str, str], int] = {}

    def dfs(node: tuple[str, str], path: list[tuple[str, str]]) -> None:
        color[node] = GRAY
        path.append(node)
        for nxt in adjacency.get(node, []):
            state = color.get(nxt, WHITE)
            if state == GRAY:
                cycle = path[path.index(nxt) :] + [nxt]
                raise GraphValidationError(
                    "cycle rejected in hierarchical view: "
                    + " -> ".join(f"{k}:{n}" for k, n in cycle)
                )
            if state == WHITE:
                dfs(nxt, path)
        path.pop()
        color[node] = BLACK

    for node in list(adjacency):
        if color.get(node, WHITE) == WHITE:
            dfs(node, [])


# ── 6. duplicate / contradiction resolution ──────────────────────────────────


def _triple_key(t: SuppliedTriple) -> tuple[str, str, str, str, str]:
    return (t.source_type, t.source_name, t.relation_type, t.target_type, t.target_name)


def resolve_duplicates_and_contradictions(
    triples: list[SuppliedTriple],
) -> list[SuppliedTriple]:
    """Deterministically collapse triples sharing `(source, relation_type, target)`
    to exactly one. Tiebreak: `is_primary_parent=True`, earliest `valid_from`,
    open (`valid_to=None`) over closed window, then insertion order."""
    groups: dict[tuple[str, str, str, str, str], list[SuppliedTriple]] = {}
    for t in triples:
        groups.setdefault(_triple_key(t), []).append(t)

    epoch = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)

    def sort_key(t: SuppliedTriple) -> tuple[int, datetime.datetime, int]:
        vf = t.valid_from
        if vf is not None and vf.tzinfo is None:
            vf = vf.replace(tzinfo=datetime.timezone.utc)
        return (
            0 if t.is_primary_parent else 1,
            vf or epoch,
            0 if t.valid_to is None else 1,
        )

    resolved: list[SuppliedTriple] = []
    for group in groups.values():
        resolved.append(min(group, key=sort_key))
    return resolved


# ── 7. provenance completeness ───────────────────────────────────────────────


def check_provenance_complete(
    triples: list[SuppliedTriple],
    episodes: list[AdapterEpisode],
) -> None:
    known_episode_ids = {e.episode_id for e in episodes}
    for t in triples:
        if t.episode_id is not None and t.episode_id not in known_episode_ids:
            raise GraphValidationError(
                f"triple {t.source_type}:{t.source_name} -> "
                f"{t.target_type}:{t.target_name} references unknown "
                f"episode_id {t.episode_id!r}"
            )


# ── 8. stale-snapshot rejection ──────────────────────────────────────────────


def check_snapshot_current(
    referenced_snapshot_id: str,
    current_snapshot_id: str,
) -> None:
    if referenced_snapshot_id != current_snapshot_id:
        raise GraphValidationError(
            f"stale memory_snapshot_id {referenced_snapshot_id!r}; "
            f"current snapshot is {current_snapshot_id!r}"
        )


__all__ = [
    "GraphValidationError",
    "HIERARCHICAL_RELATION_TYPES",
    "IdentifierValidationError",
    "check_direction_convention",
    "check_group_id_consistency",
    "check_no_cycles",
    "check_no_self_loops",
    "check_provenance_complete",
    "check_relation_type_allowlist",
    "check_snapshot_current",
    "resolve_duplicates_and_contradictions",
]
