# Purpose: Tests for geomem.ground: all 8 structural validators, semantic-only
#          parent guard, 4-key primary-parent promotion, 5-tier entity grounder,
#          weighted synonymy linker, deterministic artifact_v2, and v1 projection.
# Architectural layer: python/geomem/tests.
# Created: 2026-12-07.

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Mapping

import pytest

from geomem.ground import (
    AcceptanceRule,
    AdapterEpisode,
    Episode,
    GraphValidationError,
    GroundingCandidate,
    GroundingStatus,
    GroundingTier,
    HIERARCHY_RELATION_DIRECTION,
    IdentifierValidationError,
    InMemoryLexicalSearcher,
    InMemoryVectorSearcher,
    Node,
    ParentCandidate,
    Relation,
    SearchHit,
    SuppliedTriple,
    build_hierarchy_views,
    check_direction_convention,
    check_group_id_consistency,
    check_no_cycles,
    check_no_self_loops,
    check_parent_not_solely_semantic,
    check_provenance_complete,
    check_relation_type_allowlist,
    check_snapshot_current,
    ground_entity,
    link_synonyms,
    open_reader_v2,
    open_writer_v2,
    parent_candidates_from_grounded_ancestry,
    project_to_v1,
    resolve_duplicates_and_contradictions,
    select_primary_parent,
    stable_id,
)


# ── All 8 structural validators ──────────────────────────────────────────────


def test_all_eight_structural_validators() -> None:
    ep1 = AdapterEpisode(episode_id="ep-1", group_id="acme_prod", source_type="supplied", content="seed")
    t1 = SuppliedTriple("Root", "Category", "CONTAINS", "Billing", "Category", "acme_prod", episode_id="ep-1")
    t2 = SuppliedTriple("Billing", "Category", "CONTAINS", "Refunds", "Category", "acme_prod", episode_id="ep-1")

    # 1. group_id consistency & identifier sanitization
    check_group_id_consistency([t1, t2], [ep1], "acme_prod")
    with pytest.raises(IdentifierValidationError):
        check_group_id_consistency([t1], [ep1], "bad group; DROP TABLE")
    with pytest.raises(GraphValidationError):
        check_group_id_consistency(
            [SuppliedTriple("A", "Category", "CONTAINS", "B", "Category", "other_tenant")],
            [ep1],
            "acme_prod",
        )

    # 2. relation-type allowlist
    allow = {("Category", "Category"): {"CONTAINS", "PART_OF"}}
    check_relation_type_allowlist([t1, t2], allow)
    with pytest.raises(GraphValidationError):
        check_relation_type_allowlist(
            [SuppliedTriple("Root", "Category", "CITES", "Billing", "Category", "acme_prod")],
            allow,
        )

    # 3. direction convention
    check_direction_convention([t1, t2], HIERARCHY_RELATION_DIRECTION)
    with pytest.raises(GraphValidationError):
        check_direction_convention([t1], {"PART_OF": "target_is_parent"})

    # 4. no self-loops
    check_no_self_loops([t1, t2])
    with pytest.raises(GraphValidationError):
        check_no_self_loops(
            [SuppliedTriple("Billing", "Category", "CONTAINS", "Billing", "Category", "acme_prod")]
        )

    # 5. no cycles (hierarchical only; associative cycles are allowed)
    check_no_cycles([t1, t2])
    cycle_triple = SuppliedTriple("Refunds", "Category", "CONTAINS", "Root", "Category", "acme_prod")
    with pytest.raises(GraphValidationError):
        check_no_cycles([t1, t2, cycle_triple])
    # Associative CITES cycle must not raise
    check_no_cycles(
        [
            SuppliedTriple("A", "Doc", "CITES", "B", "Doc", "acme_prod"),
            SuppliedTriple("B", "Doc", "CITES", "A", "Doc", "acme_prod"),
        ]
    )

    # 6. deterministic duplicate / contradiction resolution
    dt_early = datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc)
    dt_late = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    dup_a = SuppliedTriple("Root", "Category", "CONTAINS", "Billing", "Category", "acme_prod", is_primary_parent=False, valid_from=dt_early)
    dup_b = SuppliedTriple("Root", "Category", "CONTAINS", "Billing", "Category", "acme_prod", is_primary_parent=True, valid_from=dt_late)
    resolved = resolve_duplicates_and_contradictions([dup_a, dup_b])
    assert len(resolved) == 1
    assert resolved[0].is_primary_parent is True

    # 7. provenance completeness
    check_provenance_complete([t1, t2], [ep1])
    with pytest.raises(GraphValidationError):
        check_provenance_complete(
            [SuppliedTriple("Root", "Category", "CONTAINS", "Billing", "Category", "acme_prod", episode_id="ep-missing")],
            [ep1],
        )

    # 8. stale-snapshot rejection
    check_snapshot_current("snap-abc", "snap-abc")
    with pytest.raises(GraphValidationError):
        check_snapshot_current("snap-old", "snap-new")


# ── Promotion & semantic-only parent guard ───────────────────────────────────


def test_semantic_only_parent_rejected_and_four_key_tiebreak() -> None:
    sem_only = ParentCandidate(
        parent_id="p1",
        child_id="c1",
        is_supplied_primary=False,
        path_length_to_root=2,
        confidence=0.99,
        edge_id="e1",
        grounded_via=(GroundingTier.SEMANTIC,),
    )
    with pytest.raises(GraphValidationError, match="semantic"):
        check_parent_not_solely_semantic([sem_only])

    # Supplied (empty grounded_via) and lexical/exact-id grounded are permitted
    supplied = ParentCandidate("p1", "c1", True, 3, 0.7, "e2", grounded_via=())
    corroborated = ParentCandidate(
        "p2", "c1", False, 1, 0.99, "e1", grounded_via=(GroundingTier.SEMANTIC, GroundingTier.LEXICAL)
    )
    check_parent_not_solely_semantic([supplied, corroborated])

    # Frozen 4-key tiebreak: supplied primary beats shorter path & higher confidence
    assert select_primary_parent([corroborated, supplied]) == supplied

    # Without supplied primary: shortest path wins
    c_short = ParentCandidate("p_short", "c1", False, 2, 0.6, "e_z")
    c_long = ParentCandidate("p_long", "c1", False, 4, 0.99, "e_a")
    assert select_primary_parent([c_long, c_short]) == c_short

    # Equal path: highest confidence wins
    c_hi = ParentCandidate("p_hi", "c1", False, 2, 0.95, "e_z")
    c_lo = ParentCandidate("p_lo", "c1", False, 2, 0.80, "e_a")
    assert select_primary_parent([c_lo, c_hi]) == c_hi

    # Equal all: stable lexical edge_id wins
    c_e1 = ParentCandidate("p_1", "c1", False, 2, 0.9, "edge_001")
    c_e2 = ParentCandidate("p_2", "c1", False, 2, 0.9, "edge_002")
    assert select_primary_parent([c_e2, c_e1]) == c_e1


def test_build_hierarchy_views_and_projection_loss() -> None:
    relations = [
        {
            "edge_id": "e1",
            "source_node_id": "root",
            "target_node_id": "a",
            "relation_type": "CONTAINS",
            "status": "accepted",
            "confidence": 1.0,
            "attributes_json": json.dumps({"supplied_primary_parent": True}),
        },
        {
            "edge_id": "e2",
            "source_node_id": "root",
            "target_node_id": "b",
            "relation_type": "CONTAINS",
            "status": "accepted",
            "confidence": 1.0,
            "attributes_json": json.dumps({"supplied_primary_parent": True}),
        },
        {
            "edge_id": "e3",
            "source_node_id": "a",
            "target_node_id": "leaf",
            "relation_type": "CONTAINS",
            "status": "accepted",
            "confidence": 0.95,
            "attributes_json": json.dumps({"supplied_primary_parent": True}),
        },
        {
            "edge_id": "e4",
            "source_node_id": "b",
            "target_node_id": "leaf",
            "relation_type": "CONTAINS",
            "status": "accepted",
            "confidence": 0.85,
            "attributes_json": "{}",
        },
    ]
    views, loss = build_hierarchy_views(relations, view_type="containment", memory_snapshot_id="snap1")
    assert loss.n_children_total == 3
    assert loss.n_children_with_multiple_parents == 1
    assert loss.n_secondary_edges_excluded == 1
    assert loss.n_ancestor_pairs_lost == 1  # b -> leaf ancestor pair lost in tree projection
    leaf_primary = [v for v in views if v.child_id == "leaf" and v.is_primary_parent]
    assert len(leaf_primary) == 1 and leaf_primary[0].parent_id == "a" and leaf_primary[0].depth == 2

    # Semantic-only relation inside build_hierarchy_views must be blocked by guard
    sem_rel = {
        "edge_id": "e5",
        "source_node_id": "a",
        "target_node_id": "x",
        "relation_type": "CONTAINS",
        "status": "accepted",
        "confidence": 0.96,
        "attributes_json": json.dumps({"grounded_via": ["semantic"]}),
    }
    with pytest.raises(GraphValidationError):
        build_hierarchy_views(relations + [sem_rel], view_type="containment")


# ── 5-tier entity grounder & weighted synonymy linker ────────────────────────


class _StubDisambiguator:
    def __init__(self, choice: str, reason: str = "context match"):
        self.choice = choice
        self.reason = reason
        self.seen_candidate_ids: list[str] = []

    def disambiguate(
        self,
        mention_type: str,
        mention_name: str,
        candidates: list[GroundingCandidate],
        episode_context: str,
    ) -> Mapping[str, str]:
        self.seen_candidate_ids = [c.node_id for c in candidates]
        return {"chosen_node_id": self.choice, "reason": self.reason}


def test_five_tier_grounder_and_grounded_ancestry() -> None:
    known = {("Policy", "Refund Policy"): "node-refund"}
    aliases = {("Policy", "eu refund rule"): "node-eu-refund"}
    hits = [
        SearchHit("node-refund", "Policy", "Refund Policy", "acme", embedding=[1.0, 0.0, 0.0]),
        SearchHit("node-chargeback", "Policy", "Chargeback Dispute Policy", "acme", embedding=[0.98, 0.199, 0.0]),
        SearchHit("node-privacy", "Policy", "Data Privacy Policy", "acme", embedding=[0.0, 1.0, 0.0]),
    ]
    lex = InMemoryLexicalSearcher(hits)
    vec = InMemoryVectorSearcher(
        hits,
        embed_fn={
            "Refund Guidelines": [0.995, 0.10, 0.0],  # cosine ~0.995 with node-refund (>= 0.95)
            "Dispute Handling": [0.85, 0.52, 0.0],   # cosine < 0.95 -> falls through to Tier 5
            "Unrelated Topic": [0.0, 0.0, 1.0],
        },
    )

    # Tier 1: EXACT_ID
    r1 = ground_entity("Policy", "Refund Policy", "acme", known_node_ids=known, alias_index=aliases)
    assert r1.status == GroundingStatus.RESOLVED
    assert r1.tier_reached == GroundingTier.EXACT_ID
    assert r1.resolved is not None and r1.resolved.node_id == "node-refund"

    # Tier 2: NORMALIZED_ALIAS
    r2 = ground_entity("Policy", "  EU   Refund   Rule ", "acme", known_node_ids=known, alias_index=aliases)
    assert r2.status == GroundingStatus.RESOLVED
    assert r2.tier_reached == GroundingTier.NORMALIZED_ALIAS
    assert r2.resolved is not None and r2.resolved.node_id == "node-eu-refund"

    # Tier 3: LEXICAL
    r3 = ground_entity(
        "Policy",
        "data privacy policy",
        "acme",
        known_node_ids={},
        lexical_searcher=lex,
    )
    assert r3.status == GroundingStatus.RESOLVED
    assert r3.tier_reached == GroundingTier.LEXICAL
    assert r3.resolved is not None and r3.resolved.node_id == "node-privacy"

    # Tier 4: SEMANTIC >= 0.95
    r4 = ground_entity(
        "Policy",
        "Refund Guidelines",
        "acme",
        known_node_ids={},
        vector_searcher=vec,
        acceptance_rule=AcceptanceRule(min_score_semantic=0.95),
    )
    assert r4.status == GroundingStatus.RESOLVED
    assert r4.tier_reached == GroundingTier.SEMANTIC
    assert r4.resolved is not None and r4.resolved.node_id == "node-refund"

    # Grounded ancestry from a Tier-4-only result must be caught by semantic guard!
    scaffold_parents = {
        "node-refund": [ParentCandidate("root-pol", "node-refund", True, 1, 1.0, "e-root")]
    }
    inherited = parent_candidates_from_grounded_ancestry(r4, "mention-node", scaffold_parents)
    assert len(inherited) == 1
    with pytest.raises(GraphValidationError):
        check_parent_not_solely_semantic(inherited)

    # Tier 5: LLM_DISAMBIGUATION over bounded candidate set
    disambig = _StubDisambiguator(choice="node-chargeback", reason="dispute matches chargeback")
    r5 = ground_entity(
        "Policy",
        "Dispute Handling",
        "acme",
        known_node_ids={},
        lexical_searcher=lex,
        vector_searcher=vec,
        disambiguator=disambig,
        episode_context="Customer opened a card dispute.",
    )
    assert r5.status == GroundingStatus.RESOLVED
    assert r5.tier_reached == GroundingTier.LLM_DISAMBIGUATION
    assert r5.resolved is not None and r5.resolved.node_id == "node-chargeback"
    assert "node-chargeback" in disambig.seen_candidate_ids

    # Tier 5 fabricated / out-of-set node_id must abstain cleanly
    bad_disambig = _StubDisambiguator(choice="invented-node-999")
    r_abstain = ground_entity(
        "Policy",
        "Dispute Handling",
        "acme",
        known_node_ids={},
        lexical_searcher=lex,
        vector_searcher=vec,
        disambiguator=bad_disambig,
    )
    assert r_abstain.status == GroundingStatus.ABSTAINED
    assert r_abstain.resolved is None


def test_weighted_synonymy_linker() -> None:
    entities = ["e_refund", "e_reimbursement", "e_privacy"]
    embeddings = {
        "e_refund": [1.0, 0.0, 0.0],
        "e_reimbursement": [0.96, 0.28, 0.0],  # cosine = 0.96 >= 0.92
        "e_privacy": [0.0, 1.0, 0.0],
    }
    edges = link_synonyms(entities, embeddings, threshold=0.92)
    assert len(edges) == 1
    assert edges[0].source_id == "e_refund"
    assert edges[0].target_id == "e_reimbursement"
    assert edges[0].relation_type == "SYNONYM_OF"
    assert edges[0].similarity >= 0.95


# ── Deterministic artifact_v2 & project_v1 round-trip ────────────────────────


def test_artifact_v2_wall_clock_independent_snapshot_and_project_v1(tmp_path: Path) -> None:
    ref = datetime.datetime(2026, 6, 1, tzinfo=datetime.timezone.utc)
    t_early = datetime.datetime(2026, 6, 1, 10, 0, tzinfo=datetime.timezone.utc)
    t_later = datetime.datetime(2026, 12, 7, 18, 30, tzinfo=datetime.timezone.utc)

    def _write(sub: str, wall_clock: datetime.datetime, reverse: bool) -> str:
        w = open_writer_v2(tmp_path / sub, "corp_policy", source="test:supplied", license="Apache-2.0")
        w.add_episode(
            Episode("ep1", "acme", "supplied", "seed://1", "1", "abc123", ref, wall_clock)
        )
        nodes = [
            Node("n_root", "ext-r", "acme", ["Policy"], "Root", [], "", wall_clock, None, None, ["ep1"]),
            Node("n_child", "ext-c", "acme", ["Policy"], "Refunds", [], "", wall_clock, None, None, ["ep1"]),
        ]
        if reverse:
            nodes.reverse()
        for n in nodes:
            w.add_node(n)
        w.add_relation(
            Relation(
                "e1",
                "n_root",
                "n_child",
                "CONTAINS",
                "supplied",
                "accepted",
                1.0,
                ["ep1"],
                None,
                None,
                attributes_json=json.dumps({"supplied_primary_parent": True}),
            )
        )
        m = w.commit()
        return m.memory_snapshot_id

    snap_a = _write("run_a", t_early, reverse=False)
    snap_b = _write("run_b", t_later, reverse=True)
    assert snap_a == snap_b

    reader = open_reader_v2(tmp_path / "run_a", "corp_policy")
    assert reader.manifest().memory_snapshot_id == snap_a
    assert reader.memory_snapshot().graph_snapshot_id == snap_a
    assert len(reader.nodes_rows()) == 2
    assert len(reader.relations_rows()) == 1

    # Project to v1 single-parent tree
    manifest_v1, loss = project_to_v1(reader, tmp_path / "v1_out", "corp_policy", view_type="taxonomy")
    assert manifest_v1.n_edges == 1
    assert loss.n_secondary_edges_excluded == 0
    assert (tmp_path / "v1_out" / "corp_policy" / "1" / "edges.jsonl").is_file()
