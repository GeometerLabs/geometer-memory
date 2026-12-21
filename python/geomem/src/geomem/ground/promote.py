# Purpose: Structural promotion — frozen 4-key primary-parent selection,
#          semantic-only parent rejection guard, grounded scaffold ancestry,
#          projection-loss reporting, and hierarchy view construction.
# Architectural layer: python/geomem (geomem.ground).
# Origin: Clean-room structural promotion and semantic-only parent guard.
# Date: 2026-12-07
# Changes:
#   - Updated imports to local `.artifact_v2`, `.ground`, and `.validate`.
#   - Preserved `HierarchyView.memory_snapshot_id` naming while retaining
#     identical 4-key frozen tiebreak, semantic guard, and cycle check semantics.
#   - Added optional `grounded_via` propagation from relation `attributes_json`
#     when present so `build_hierarchy_views` actively enforces
#     `check_parent_not_solely_semantic` on grounded relations too.

"""Structural promotion (`geomem.ground.promote`)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from .artifact_v2 import HierarchyView, stable_id
from .ground import GroundingResult, GroundingStatus, GroundingTier
from .validate import GraphValidationError

HIERARCHY_RELATION_DIRECTION = {
    "CONTAINS": "source_is_parent",
    "PART_OF": "target_is_parent",
    "IS_A": "target_is_parent",
    "SUBTYPE_OF": "target_is_parent",
}


@dataclass(frozen=True)
class ParentCandidate:
    """One accepted parent edge, as input to primary-parent selection.

    `grounded_via` records which grounding tier(s) justified this candidate:
    `()` for supplied structure (exempt from the semantic-only guard), or
    non-empty when derived via grounded scaffold ancestry.
    """

    parent_id: str
    child_id: str
    is_supplied_primary: bool
    path_length_to_root: Optional[int]
    confidence: float
    edge_id: str
    grounded_via: tuple[GroundingTier, ...] = ()


def check_parent_not_solely_semantic(candidates: list[ParentCandidate]) -> None:
    """Reject any parent candidate whose only grounding signal is semantic proximity.

    Supplied candidates (`grounded_via == ()`) are exempt. Any candidate whose
    `grounded_via` is non-empty and a subset of `{GroundingTier.SEMANTIC}`
    raises `GraphValidationError`.
    """
    for c in candidates:
        if not c.grounded_via:
            continue
        if set(c.grounded_via) <= {GroundingTier.SEMANTIC}:
            raise GraphValidationError(
                f"parent candidate {c.parent_id!r} for child {c.child_id!r} "
                "was grounded solely by semantic proximity -- semantic "
                "nearest neighbours are not parents"
            )


def parent_candidates_from_grounded_ancestry(
    grounding: GroundingResult,
    child_id: str,
    accepted_parent_edges_of: dict[str, list[ParentCandidate]],
) -> list[ParentCandidate]:
    """Inherit parent candidates from a grounded scaffold node's already-accepted parents."""
    if grounding.status != GroundingStatus.RESOLVED or grounding.resolved is None:
        return []
    scaffold_parents = accepted_parent_edges_of.get(grounding.resolved.node_id, [])
    tiers_used = (grounding.tier_reached,) if grounding.tier_reached else ()
    return [
        ParentCandidate(
            parent_id=scaffold_parent.parent_id,
            child_id=child_id,
            is_supplied_primary=False,
            path_length_to_root=(
                None
                if scaffold_parent.path_length_to_root is None
                else scaffold_parent.path_length_to_root + 1
            ),
            confidence=scaffold_parent.confidence,
            edge_id=scaffold_parent.edge_id,
            grounded_via=tiers_used,
        )
        for scaffold_parent in scaffold_parents
    ]


def select_primary_parent(candidates: list[ParentCandidate]) -> ParentCandidate:
    """Frozen 4-key primary-parent selection rule:

        1. supplied primary marker (`is_supplied_primary=True`)
        2. shortest valid source path to root (`path_length_to_root`)
        3. highest calibrated authority/confidence (`-confidence`)
        4. stable lexical tiebreak (`edge_id`)
    """
    if not candidates:
        raise ValueError("select_primary_parent requires at least one candidate")

    def sort_key(c: ParentCandidate):
        return (
            0 if c.is_supplied_primary else 1,
            c.path_length_to_root if c.path_length_to_root is not None else float("inf"),
            -c.confidence,
            c.edge_id,
        )

    return min(candidates, key=sort_key)


@dataclass(frozen=True)
class ProjectionLossReport:
    n_children_total: int
    n_children_with_multiple_parents: int
    n_secondary_edges_excluded: int
    n_ancestor_pairs_lost: int


def _ancestors(node: str, primary_parent_of: dict[str, str]) -> set[str]:
    seen: set[str] = set()
    cur = primary_parent_of.get(node)
    while cur is not None and cur not in seen:
        seen.add(cur)
        cur = primary_parent_of.get(cur)
    return seen


def _all_ancestors(node: str, all_parents_of: dict[str, list[str]]) -> set[str]:
    seen: set[str] = set()
    frontier = list(all_parents_of.get(node, []))
    while frontier:
        p = frontier.pop()
        if p in seen:
            continue
        seen.add(p)
        frontier.extend(all_parents_of.get(p, []))
    return seen


def compute_projection_loss(
    candidates_by_child: dict[str, list[ParentCandidate]],
    primary_by_child: dict[str, ParentCandidate],
) -> ProjectionLossReport:
    """Measure secondary edges dropped and ancestor pairs lost when projecting a DAG to a tree."""
    multi = {c: cands for c, cands in candidates_by_child.items() if len(cands) > 1}
    n_excluded = sum(len(cands) - 1 for cands in multi.values())

    all_parents_of = {
        child: [c.parent_id for c in cands] for child, cands in candidates_by_child.items()
    }
    primary_parent_of = {
        child: cand.parent_id for child, cand in primary_by_child.items()
    }

    n_ancestor_pairs_lost = 0
    for child in candidates_by_child:
        full = _all_ancestors(child, all_parents_of)
        tree = _ancestors(child, primary_parent_of)
        n_ancestor_pairs_lost += len(full - tree)

    return ProjectionLossReport(
        n_children_total=len(candidates_by_child),
        n_children_with_multiple_parents=len(multi),
        n_secondary_edges_excluded=n_excluded,
        n_ancestor_pairs_lost=n_ancestor_pairs_lost,
    )


def _parent_child_from_relation(rel: dict, direction: str) -> tuple[str, str]:
    if direction == "source_is_parent":
        return rel["source_node_id"], rel["target_node_id"]
    return rel["target_node_id"], rel["source_node_id"]


def _primary_tree_depths(primary_parent_of: dict[str, str]) -> dict[str, int]:
    """BFS depth from roots over the primary-only tree; rejects cyclic projections."""
    all_node_ids = set(primary_parent_of.keys()) | set(primary_parent_of.values())
    roots = [n for n in all_node_ids if n not in primary_parent_of]
    if primary_parent_of and not roots:
        raise GraphValidationError(
            "primary-parent projection contains a cycle: every node has a "
            "primary parent, so no root exists to project a v1 tree from"
        )
    children_of: dict[str, list[str]] = {}
    for child, parent in primary_parent_of.items():
        children_of.setdefault(parent, []).append(child)

    depth_of: dict[str, int] = {}
    frontier = [(r, 0) for r in roots]
    while frontier:
        node, d = frontier.pop()
        if node in depth_of:
            continue
        depth_of[node] = d
        for child in children_of.get(node, []):
            frontier.append((child, d + 1))

    if len(depth_of) != len(all_node_ids):
        raise GraphValidationError(
            "primary-parent projection contains a disconnected cycle"
        )
    return depth_of


def build_hierarchy_views(
    relations: list[dict],
    view_type: str,
    hierarchical_relation_types: dict[str, str] = HIERARCHY_RELATION_DIRECTION,
    promotion_version: str = "geomem-v1-projection-0",
    enforce_semantic_guard: bool = True,
    memory_snapshot_id: str = "",
) -> tuple[list[HierarchyView], ProjectionLossReport]:
    """Group accepted hierarchical relations by child, enforce the semantic-only
    parent guard, select primary parents, and emit HierarchyView rows + loss report."""
    candidates_by_child: dict[str, list[ParentCandidate]] = {}
    for rel in relations:
        if rel.get("status") != "accepted":
            continue
        direction = hierarchical_relation_types.get(rel.get("relation_type", ""))
        if direction is None:
            continue
        parent_id, child_id = _parent_child_from_relation(rel, direction)
        attrs = json.loads(rel.get("attributes_json") or "{}")
        raw_tiers = attrs.get("grounded_via") or []
        grounded_via = tuple(
            GroundingTier(t) if isinstance(t, str) else t for t in raw_tiers
        )
        candidates_by_child.setdefault(child_id, []).append(
            ParentCandidate(
                parent_id=parent_id,
                child_id=child_id,
                is_supplied_primary=bool(attrs.get("supplied_primary_parent", False)),
                path_length_to_root=attrs.get("path_length_to_root"),
                confidence=float(rel.get("confidence", 0.0)),
                edge_id=rel["edge_id"],
                grounded_via=grounded_via,
            )
        )

    if enforce_semantic_guard:
        for cands in candidates_by_child.values():
            check_parent_not_solely_semantic(cands)

    primary_by_child = {
        child: select_primary_parent(cands)
        for child, cands in candidates_by_child.items()
    }
    loss_report = compute_projection_loss(candidates_by_child, primary_by_child)

    depth_of = _primary_tree_depths(
        {child: cand.parent_id for child, cand in primary_by_child.items()}
    )

    views: list[HierarchyView] = []
    for child in sorted(candidates_by_child.keys()):
        cands = candidates_by_child[child]
        primary = primary_by_child[child]
        for cand in cands:
            views.append(
                HierarchyView(
                    view_id=stable_id(view_type, cand.parent_id, cand.child_id, cand.edge_id),
                    view_type=view_type,
                    memory_snapshot_id=memory_snapshot_id,
                    parent_id=cand.parent_id,
                    child_id=cand.child_id,
                    is_primary_parent=cand is primary,
                    edge_id=cand.edge_id,
                    depth=depth_of.get(child, 0),
                    component_id="",
                    promotion_version=promotion_version,
                )
            )

    return views, loss_report
