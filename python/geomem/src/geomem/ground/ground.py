# Purpose: 5-tier entity grounder (EXACT_ID -> NORMALIZED_ALIAS -> LEXICAL ->
#          SEMANTIC >= 0.95 -> LLM_DISAMBIGUATION over bounded candidates) and
#          weighted synonymy edge linker (`link_synonyms`).
# Architectural layer: python/geomem (geomem.ground).
# Origin: Clean-room 5-tier entity grounder for Geometer Memory.
# Date: 2026-12-07
# Changes:
#   - Removed all graphiti_core and pydantic dependencies; replaced FalkorDB
#     driver calls with clean runtime-checkable `LexicalSearcher`,
#     `VectorSearcher`, and `Disambiguator` protocols plus built-in
#     in-memory reference implementations.
#   - Made `ground_entity` synchronous (with `ground_entity_async` convenience
#     wrapper) so callers do not need an event loop for pure Python / sync stores.
#   - Added weighted synonymy edge linker `link_synonyms(entities, embeddings,
#     threshold=0.92)` producing deterministic `SYNONYM_OF` edges without ever
#     promoting similarity into parentage.

"""5-tier entity grounder and weighted synonymy linker (`geomem.ground.ground`)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Optional, Protocol, Sequence, runtime_checkable


class GroundingTier(str, Enum):
    EXACT_ID = "exact_id"
    NORMALIZED_ALIAS = "normalized_alias"
    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    LLM_DISAMBIGUATION = "llm_disambiguation"


_TIER_ORDER = (
    GroundingTier.EXACT_ID,
    GroundingTier.NORMALIZED_ALIAS,
    GroundingTier.LEXICAL,
    GroundingTier.SEMANTIC,
    GroundingTier.LLM_DISAMBIGUATION,
)


@dataclass(frozen=True)
class GroundingCandidate:
    node_id: str
    node_type: str
    canonical_name: str
    tier: GroundingTier
    score: float
    evidence: str


class GroundingStatus(str, Enum):
    RESOLVED = "resolved"
    ABSTAINED = "abstained"


@dataclass(frozen=True)
class GroundingResult:
    mention_type: str
    mention_name: str
    status: GroundingStatus
    resolved: Optional[GroundingCandidate]
    tier_reached: Optional[GroundingTier]
    all_candidates: list[GroundingCandidate] = field(default_factory=list)


@dataclass(frozen=True)
class AcceptanceRule:
    """Acceptance thresholds per grounding tier.

    `min_score_semantic` defaults to `0.95` so semantic-only acceptance stays
    rare by construction in addition to `promote.check_parent_not_solely_semantic`.
    """

    min_score_lexical: float = 1.0
    min_score_semantic: float = 0.95
    min_score_llm_disambiguation: float = 0.8


@dataclass(frozen=True)
class SearchHit:
    """Pluggable search backend result row."""

    node_id: str
    node_type: str
    canonical_name: str
    group_id: str
    score: Optional[float] = None
    embedding: Optional[Sequence[float]] = None


@runtime_checkable
class LexicalSearcher(Protocol):
    """Protocol for Tier 3 BM25 / lexical search."""

    def search_lexical(
        self,
        mention_type: str,
        mention_name: str,
        group_id: str,
        limit: int = 10,
    ) -> list[SearchHit]: ...


@runtime_checkable
class VectorSearcher(Protocol):
    """Protocol for Tier 4 dense vector search."""

    def embed(self, text: str) -> Sequence[float]: ...

    def search_vectors(
        self,
        query_vector: Sequence[float],
        mention_type: str,
        group_id: str,
        limit: int = 10,
    ) -> list[SearchHit]: ...


@runtime_checkable
class Disambiguator(Protocol):
    """Protocol for Tier 5 bounded-set LLM disambiguation.

    Must return a dict `{"chosen_node_id": "<id or 'none'>", "reason": "..."}`
    choosing strictly among the provided `candidates` or declining via `'none'`.
    """

    def disambiguate(
        self,
        mention_type: str,
        mention_name: str,
        candidates: list[GroundingCandidate],
        episode_context: str,
    ) -> Mapping[str, str]: ...


def _normalize(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip()).casefold()


def _tokenize(name: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", _normalize(name)))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    norm_a = math.sqrt(sum(float(x) * float(x) for x in a))
    norm_b = math.sqrt(sum(float(y) * float(y) for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ── Built-in zero-dependency reference searchers ─────────────────────────────


class InMemoryLexicalSearcher:
    """Zero-dependency token-overlap lexical searcher for local runs and tests."""

    def __init__(self, entries: Sequence[SearchHit]):
        self._entries = list(entries)

    def search_lexical(
        self,
        mention_type: str,
        mention_name: str,
        group_id: str,
        limit: int = 10,
    ) -> list[SearchHit]:
        q_norm = _normalize(mention_name)
        q_tokens = _tokenize(mention_name)
        scored: list[tuple[float, str, SearchHit]] = []
        for hit in self._entries:
            if hit.group_id != group_id:
                continue
            if mention_type and hit.node_type != mention_type:
                continue
            h_norm = _normalize(hit.canonical_name)
            if h_norm == q_norm:
                score = 1.0
            else:
                h_tokens = _tokenize(hit.canonical_name)
                union = q_tokens | h_tokens
                score = (len(q_tokens & h_tokens) / len(union)) if union else 0.0
            if score > 0.0:
                scored.append((score, hit.node_id, hit))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchHit(
                node_id=h.node_id,
                node_type=h.node_type,
                canonical_name=h.canonical_name,
                group_id=h.group_id,
                score=sc,
                embedding=h.embedding,
            )
            for sc, _, h in scored[:limit]
        ]


class InMemoryVectorSearcher:
    """Zero-dependency exact-cosine vector searcher for local runs and tests."""

    def __init__(
        self,
        entries: Sequence[SearchHit],
        embed_fn: Mapping[str, Sequence[float]] | Any,
    ):
        self._entries = list(entries)
        self._embed_fn = embed_fn

    def embed(self, text: str) -> Sequence[float]:
        if isinstance(self._embed_fn, Mapping):
            return self._embed_fn.get(text, ())
        return self._embed_fn(text)

    def search_vectors(
        self,
        query_vector: Sequence[float],
        mention_type: str,
        group_id: str,
        limit: int = 10,
    ) -> list[SearchHit]:
        scored: list[tuple[float, str, SearchHit]] = []
        for hit in self._entries:
            if hit.group_id != group_id:
                continue
            if mention_type and hit.node_type != mention_type:
                continue
            if hit.embedding is None:
                continue
            sim = _cosine(query_vector, hit.embedding)
            scored.append((sim, hit.node_id, hit))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            SearchHit(
                node_id=h.node_id,
                node_type=h.node_type,
                canonical_name=h.canonical_name,
                group_id=h.group_id,
                score=sim,
                embedding=h.embedding,
            )
            for sim, _, h in scored[:limit]
        ]


# ── Individual tier functions ────────────────────────────────────────────────


def ground_exact_id(
    mention_type: str,
    mention_name: str,
    known_node_ids: Mapping[tuple[str, str], str],
) -> list[GroundingCandidate]:
    """Tier 1: exact `(node_type, canonical_name)` match."""
    node_id = known_node_ids.get((mention_type, mention_name))
    if node_id is None:
        return []
    return [
        GroundingCandidate(
            node_id=node_id,
            node_type=mention_type,
            canonical_name=mention_name,
            tier=GroundingTier.EXACT_ID,
            score=1.0,
            evidence="exact (type, name) match",
        )
    ]


def ground_normalized_alias(
    mention_type: str,
    mention_name: str,
    alias_index: Mapping[tuple[str, str], str],
) -> list[GroundingCandidate]:
    """Tier 2: case/whitespace-normalized alias match scoped to `mention_type`."""
    key = (mention_type, _normalize(mention_name))
    node_id = alias_index.get(key)
    if node_id is None:
        return []
    return [
        GroundingCandidate(
            node_id=node_id,
            node_type=mention_type,
            canonical_name=mention_name,
            tier=GroundingTier.NORMALIZED_ALIAS,
            score=1.0,
            evidence="normalized alias match",
        )
    ]


def ground_lexical(
    searcher: LexicalSearcher,
    mention_type: str,
    mention_name: str,
    group_id: str,
    limit: int = 10,
) -> list[GroundingCandidate]:
    """Tier 3: BM25 / lexical candidate retrieval scoped to `(group_id, mention_type)`."""
    hits = [
        h
        for h in searcher.search_lexical(mention_type, mention_name, group_id, limit=limit)
        if h.group_id == group_id
    ][:limit]
    norm_mention = _normalize(mention_name)
    candidates: list[GroundingCandidate] = []
    for rank, hit in enumerate(hits):
        if _normalize(hit.canonical_name) == norm_mention:
            score = 1.0
        elif hit.score is not None:
            score = min(0.99, float(hit.score))
        else:
            score = round(1.0 / (rank + 2), 3)
        candidates.append(
            GroundingCandidate(
                node_id=hit.node_id,
                node_type=hit.node_type,
                canonical_name=hit.canonical_name,
                tier=GroundingTier.LEXICAL,
                score=score,
                evidence=f"lexical rank {rank}",
            )
        )
    return candidates


def ground_semantic(
    searcher: VectorSearcher,
    mention_type: str,
    mention_name: str,
    group_id: str,
    limit: int = 10,
) -> list[GroundingCandidate]:
    """Tier 4: dense cosine similarity candidate retrieval scoped to `(group_id, mention_type)`."""
    query_vec = searcher.embed(mention_name)
    if not query_vec:
        return []
    hits = [
        h
        for h in searcher.search_vectors(query_vec, mention_type, group_id, limit=limit)
        if h.group_id == group_id
    ][:limit]
    candidates: list[GroundingCandidate] = []
    for hit in hits:
        if hit.embedding is not None:
            score = _cosine(query_vec, hit.embedding)
        elif hit.score is not None:
            score = float(hit.score)
        else:
            score = 0.0
        candidates.append(
            GroundingCandidate(
                node_id=hit.node_id,
                node_type=hit.node_type,
                canonical_name=hit.canonical_name,
                tier=GroundingTier.SEMANTIC,
                score=score,
                evidence="cosine similarity of name_embedding",
            )
        )
    candidates.sort(key=lambda c: (-c.score, c.node_id))
    return candidates


def ground_llm_disambiguation(
    disambiguator: Disambiguator,
    mention_type: str,
    mention_name: str,
    candidates: list[GroundingCandidate],
    episode_context: str,
) -> Optional[GroundingCandidate]:
    """Tier 5: bounded-set LLM disambiguation.

    Never searches free-form; the disambiguator may only select a `node_id`
    present in `candidates`, or decline with `'none'`. Any unknown ID is
    discarded and treated as abstention (`None`).
    """
    if not candidates:
        return None
    result = disambiguator.disambiguate(
        mention_type, mention_name, candidates, episode_context
    )
    chosen_id = (result.get("chosen_node_id") or "").strip()
    if not chosen_id or chosen_id.lower() == "none":
        return None
    by_id = {c.node_id: c for c in candidates}
    matched = by_id.get(chosen_id)
    if matched is None:
        return None
    raw_conf = result.get("score")
    score = float(raw_conf) if raw_conf is not None else 1.0
    return GroundingCandidate(
        node_id=matched.node_id,
        node_type=matched.node_type,
        canonical_name=matched.canonical_name,
        tier=GroundingTier.LLM_DISAMBIGUATION,
        score=score,
        evidence=str(result.get("reason", "")),
    )


def ground_entity(
    mention_type: str,
    mention_name: str,
    group_id: str,
    *,
    known_node_ids: Mapping[tuple[str, str], str],
    alias_index: Optional[Mapping[tuple[str, str], str]] = None,
    lexical_searcher: Optional[LexicalSearcher] = None,
    vector_searcher: Optional[VectorSearcher] = None,
    disambiguator: Optional[Disambiguator] = None,
    episode_context: str = "",
    tiers: Optional[frozenset[GroundingTier]] = None,
    acceptance_rule: AcceptanceRule = AcceptanceRule(),
) -> GroundingResult:
    """Walk all 5 grounding tiers in priority order, stopping at the first tier
    whose top candidate clears `acceptance_rule`, or abstaining cleanly."""
    active_tiers = tiers if tiers is not None else frozenset(_TIER_ORDER)
    all_candidates: list[GroundingCandidate] = []

    for tier in _TIER_ORDER:
        if tier not in active_tiers:
            continue

        if tier == GroundingTier.EXACT_ID:
            tier_candidates = ground_exact_id(mention_type, mention_name, known_node_ids)
            min_score = 1.0
        elif tier == GroundingTier.NORMALIZED_ALIAS:
            tier_candidates = ground_normalized_alias(
                mention_type, mention_name, alias_index or {}
            )
            min_score = 1.0
        elif tier == GroundingTier.LEXICAL:
            if lexical_searcher is None:
                continue
            tier_candidates = ground_lexical(
                lexical_searcher, mention_type, mention_name, group_id
            )
            min_score = acceptance_rule.min_score_lexical
        elif tier == GroundingTier.SEMANTIC:
            if vector_searcher is None:
                continue
            tier_candidates = ground_semantic(
                vector_searcher, mention_type, mention_name, group_id
            )
            min_score = acceptance_rule.min_score_semantic
        else:  # LLM_DISAMBIGUATION
            if disambiguator is None:
                continue
            bounded = [
                c for c in all_candidates if c.tier != GroundingTier.LLM_DISAMBIGUATION
            ]
            chosen = ground_llm_disambiguation(
                disambiguator, mention_type, mention_name, bounded, episode_context
            )
            tier_candidates = [chosen] if chosen is not None else []
            min_score = acceptance_rule.min_score_llm_disambiguation

        all_candidates.extend(tier_candidates)
        if tier_candidates:
            top = max(tier_candidates, key=lambda c: c.score)
            if top.score >= min_score:
                return GroundingResult(
                    mention_type=mention_type,
                    mention_name=mention_name,
                    status=GroundingStatus.RESOLVED,
                    resolved=top,
                    tier_reached=tier,
                    all_candidates=all_candidates,
                )

    return GroundingResult(
        mention_type=mention_type,
        mention_name=mention_name,
        status=GroundingStatus.ABSTAINED,
        resolved=None,
        tier_reached=None,
        all_candidates=all_candidates,
    )


async def ground_entity_async(
    mention_type: str,
    mention_name: str,
    group_id: str,
    **kwargs: Any,
) -> GroundingResult:
    """Async wrapper around `ground_entity` for async callers."""
    return ground_entity(mention_type, mention_name, group_id, **kwargs)


# ── Weighted Synonymy Edge Linker ────────────────────────────────────────────


@dataclass(frozen=True)
class SynonymEdge:
    """Associative weighted synonymy link between two entities (never a parent edge)."""

    source_id: str
    target_id: str
    similarity: float
    relation_type: str = "SYNONYM_OF"
    authority: str = "derived"
    status: str = "proposed"


def link_synonyms(
    entities: Sequence[str],
    embeddings: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    threshold: float = 0.92,
) -> list[SynonymEdge]:
    """Emit deterministic weighted `SYNONYM_OF` associative edges for entity pairs
    whose cosine similarity meets or exceeds `threshold`.

    `embeddings` may be either a mapping `{entity_id: vector}` or a sequence
    aligned with `entities`. Pairs are canonicalized as `(min(a, b), max(a, b))`
    and sorted deterministically by `(-similarity, source_id, target_id)`.
    """
    if isinstance(embeddings, Mapping):
        vec_by_id = {eid: embeddings[eid] for eid in entities if eid in embeddings}
    else:
        if len(embeddings) != len(entities):
            raise ValueError("embeddings sequence length must match entities length")
        vec_by_id = {eid: vec for eid, vec in zip(entities, embeddings)}

    unique_ids = sorted(vec_by_id.keys())
    edges: list[SynonymEdge] = []
    for i in range(len(unique_ids)):
        id_a = unique_ids[i]
        vec_a = vec_by_id[id_a]
        for j in range(i + 1, len(unique_ids)):
            id_b = unique_ids[j]
            sim = _cosine(vec_a, vec_by_id[id_b])
            if sim >= threshold:
                edges.append(
                    SynonymEdge(
                        source_id=id_a,
                        target_id=id_b,
                        similarity=round(sim, 6),
                    )
                )
    edges.sort(key=lambda e: (-e.similarity, e.source_id, e.target_id))
    return edges
