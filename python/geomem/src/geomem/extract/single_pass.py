# Purpose: Single-pass structured open-triple + temporal-hint extractor enforcing
#          at most 1 LLM call per episode chunk, deterministic canonical ordering,
#          exact UTF-8 byte spans, offline rule-based extractor, and stdlib
#          OpenAI-compatible / Ollama / vLLM HTTP client.
# Architectural layer: python/geomem (geomem.extract).
# Created: 2026-12-07.

"""Single-pass structured open-triple + temporal-hint extractor (`geomem.extract.single_pass`).

Guarantees:
  - At most 1 backend/LLM call per non-empty episode chunk (`llm_calls_made`
    counter tracked per episode and cumulatively, strictly asserted <= 1).
  - Exact UTF-8 byte spans (`ByteSpan(start, end)`) for every extracted entity,
    triple, and temporal hint.
  - Deterministic canonical ordering so re-ingesting identical inputs always
    produces the exact same `memory_snapshot_id`.
  - Default `OfflineRuleExtractor` makes zero network calls; optional
    `OpenAICompatibleExtractor` uses stdlib `urllib.request` only when
    explicitly instantiated with an endpoint and model.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence, Union, runtime_checkable

from ..ground.artifact_v2 import (
    CorpusArtifactWriterV2,
    Episode,
    ManifestV2,
    Node,
    Relation,
    open_writer_v2,
    stable_id,
)
from .suffix_fst import ByteSpan, SuffixAutomaton


@dataclass(frozen=True)
class TemporalHint:
    """Extracted temporal expression with normalized ISO hint when available."""

    text: str
    kind: str  # "effective_from" | "valid_until" | "point_in_time" | "quarter"
    normalized: Optional[str]
    span: ByteSpan


@dataclass(frozen=True)
class ExtractedEntity:
    """Canonicalized entity mention with provenance byte span."""

    name: str
    entity_type: str
    aliases: tuple[str, ...]
    span: ByteSpan


@dataclass(frozen=True)
class OpenTriple:
    """Open-vocabulary extracted relation triple with provenance span."""

    subject: str
    subject_type: str
    predicate: str
    obj: str
    object_type: str
    confidence: float
    span: ByteSpan
    temporal_hint: Optional[str] = None


@dataclass(frozen=True)
class ExtractedEpisode:
    """Single-pass extraction output for one episode chunk."""

    episode_id: str
    group_id: str
    source_uri: str
    episode_sha256: str
    entities: list[ExtractedEntity]
    triples: list[OpenTriple]
    temporal_hints: list[TemporalHint]
    byte_spans: list[ByteSpan]
    extractor_id: str
    llm_calls_made: int


@runtime_checkable
class ChunkExtractorBackend(Protocol):
    """Pluggable single-call chunk extractor backend."""

    extractor_id: str

    def extract_chunk(
        self,
        text: str,
        *,
        group_id: str,
        source_uri: str,
    ) -> Mapping[str, Any]: ...


def _char_span_to_byte_span(text: str, char_start: int, char_end: int) -> ByteSpan:
    start_b = len(text[: max(0, char_start)].encode("utf-8"))
    end_b = len(text[: max(char_start, char_end)].encode("utf-8"))
    return ByteSpan(start=start_b, end=end_b)


def _find_byte_span(text: str, needle: str, fallback: ByteSpan = ByteSpan(0, 0)) -> ByteSpan:
    if not needle:
        return fallback
    pos = text.find(needle)
    if pos == -1:
        pos = text.lower().find(needle.lower())
    if pos == -1:
        return fallback
    return _char_span_to_byte_span(text, pos, pos + len(needle))


def _infer_entity_type(name: str) -> str:
    clean = name.strip()
    if re.match(r"^(?:Policy|POL)[-\s]?[A-Z0-9]+", clean, re.IGNORECASE):
        return "Policy"
    if re.match(r"^(?:Ticket|INC|TKT|CASE)[-\s]?[A-Z0-9]+", clean, re.IGNORECASE):
        return "Ticket"
    if re.search(r"\b(?:Team|Dept|Department|Division|Committee|Board|Group|Ops)\b", clean, re.IGNORECASE):
        return "OrgUnit"
    if re.search(r"\b(?:Service|API|Cluster|Gateway|Database|System|Portal)\b", clean, re.IGNORECASE):
        return "System"
    if re.match(r"^(?:Section|Title|Chapter|Article)\s+[A-Z0-9.-]+", clean, re.IGNORECASE):
        return "Clause"
    return "Entity"


# ── Deterministic Offline Rule Extractor ─────────────────────────────────────

_RELATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"(?P<subj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)\s+"
            r"(?P<verb>supersedes|replaces|overrides)\s+"
            r"(?P<obj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)(?=[.,;\n]|$)"
        ),
        "SUPERSEDES",
    ),
    (
        re.compile(
            r"(?P<subj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)\s+"
            r"(?P<verb>requires|mandates|enforces)\s+"
            r"(?P<obj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)(?=[.,;\n]|$)"
        ),
        "REQUIRES",
    ),
    (
        re.compile(
            r"(?P<subj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)\s+"
            r"(?P<verb>reports to|escalates to)\s+"
            r"(?P<obj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)(?=[.,;\n]|$)"
        ),
        "REPORTS_TO",
    ),
    (
        re.compile(
            r"(?P<subj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)\s+"
            r"(?P<verb>approves|owns|manages|governs)\s+"
            r"(?P<obj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)(?=[.,;\n]|$)"
        ),
        "GOVERNS",
    ),
    (
        re.compile(
            r"(?P<subj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)\s+"
            r"(?P<verb>is a subtype of|is a|belongs to|is part of)\s+"
            r"(?P<obj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)(?=[.,;\n]|$)"
        ),
        "PART_OF",
    ),
    (
        re.compile(
            r"(?P<subj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)\s+"
            r"(?P<verb>contains|includes)\s+"
            r"(?P<obj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)(?=[.,;\n]|$)"
        ),
        "CONTAINS",
    ),
    (
        re.compile(
            r"(?P<subj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)\s+"
            r"(?P<verb>references|cites|affects|blocks)\s+"
            r"(?P<obj>[A-Z][A-Za-z0-9_./\- ]{1,60}?)(?=[.,;\n]|$)"
        ),
        "REFERENCES",
    ),
]

_TEMPORAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\beffective\s+(?:from\s+)?(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE), "effective_from"),
    (re.compile(r"\b(?:until|expires\s+on|valid\s+through)\s+(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE), "valid_until"),
    (re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"), "point_in_time"),
    (re.compile(r"\b(Q[1-4]\s+\d{4})\b", re.IGNORECASE), "quarter"),
]


class OfflineRuleExtractor:
    """Zero-cost deterministic offline rule-based extractor for tests, air-gap
    deployments, and deterministic re-ingest parity."""

    extractor_id: str = "geomem-offline-rule-v1"

    def extract_chunk(
        self,
        text: str,
        *,
        group_id: str,
        source_uri: str,
    ) -> dict[str, Any]:
        del group_id, source_uri
        temporal_hints: list[dict[str, Any]] = []
        seen_t_spans: set[tuple[int, int]] = set()
        for pat, kind in _TEMPORAL_PATTERNS:
            for m in pat.finditer(text):
                bspan = _char_span_to_byte_span(text, m.start(), m.end())
                key = (bspan.start, bspan.end)
                # Avoid duplicating a bare ISO date already captured inside effective/until
                if any(s <= bspan.start and bspan.end <= e for s, e in seen_t_spans):
                    continue
                seen_t_spans.add(key)
                norm = m.group(1).upper() if kind == "quarter" else m.group(1)
                temporal_hints.append(
                    {
                        "text": m.group(0),
                        "kind": kind,
                        "normalized": norm,
                        "byte_start": bspan.start,
                        "byte_end": bspan.end,
                    }
                )

        first_temporal = temporal_hints[0]["normalized"] if temporal_hints else None

        triples: list[dict[str, Any]] = []
        entities_by_key: dict[tuple[str, str], dict[str, Any]] = {}

        def _register_entity(name: str, char_start: int, char_end: int) -> str:
            clean = re.sub(r"\s+", " ", name).strip()
            etype = _infer_entity_type(clean)
            bspan = _char_span_to_byte_span(text, char_start, char_end)
            ekey = (etype, clean)
            if ekey not in entities_by_key:
                entities_by_key[ekey] = {
                    "name": clean,
                    "entity_type": etype,
                    "aliases": [],
                    "byte_start": bspan.start,
                    "byte_end": bspan.end,
                }
            return etype

        for pat, pred in _RELATION_PATTERNS:
            for m in pat.finditer(text):
                subj = re.sub(r"\s+", " ", m.group("subj")).strip()
                obj = re.sub(r"\s+", " ", m.group("obj")).strip()
                if not subj or not obj or subj == obj:
                    continue
                stype = _register_entity(subj, m.start("subj"), m.end("subj"))
                otype = _register_entity(obj, m.start("obj"), m.end("obj"))
                bspan = _char_span_to_byte_span(text, m.start(), m.end())
                triples.append(
                    {
                        "subject": subj,
                        "subject_type": stype,
                        "predicate": pred,
                        "obj": obj,
                        "object_type": otype,
                        "confidence": 0.85,
                        "byte_start": bspan.start,
                        "byte_end": bspan.end,
                        "temporal_hint": first_temporal,
                    }
                )

        return {
            "entities": list(entities_by_key.values()),
            "triples": triples,
            "temporal_hints": temporal_hints,
        }


# ── OpenAI-Compatible / Ollama / vLLM Single-Pass HTTP Extractor ─────────────

EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["entities", "triples", "temporal_hints"],
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "entity_type", "aliases", "verbatim_quote", "occurrence"],
                "properties": {
                    "name": {"type": "string"},
                    "entity_type": {"type": "string"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "verbatim_quote": {"type": "string"},
                    "occurrence": {"type": "integer", "minimum": 1},
                },
            },
        },
        "triples": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "subject",
                    "subject_type",
                    "predicate",
                    "obj",
                    "object_type",
                    "confidence",
                    "verbatim_quote",
                    "occurrence",
                    "temporal_hint",
                ],
                "properties": {
                    "subject": {"type": "string"},
                    "subject_type": {"type": "string"},
                    "predicate": {"type": "string"},
                    "obj": {"type": "string"},
                    "object_type": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "verbatim_quote": {"type": "string"},
                    "occurrence": {"type": "integer", "minimum": 1},
                    "temporal_hint": {"type": ["string", "null"]},
                },
            },
        },
        "temporal_hints": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "kind", "normalized", "verbatim_quote", "occurrence"],
                "properties": {
                    "text": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": ["effective_from", "valid_until", "point_in_time", "quarter"],
                    },
                    "normalized": {"type": ["string", "null"]},
                    "verbatim_quote": {"type": "string"},
                    "occurrence": {"type": "integer", "minimum": 1},
                },
            },
        },
    },
}


def _parse_occurrence(raw_value: Any) -> int:
    try:
        occ = int(raw_value)
    except (TypeError, ValueError):
        return 1
    return occ if occ >= 1 else 1


def _anchor_llm_extraction_with_sam(
    text: str, raw_payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Deterministically resolve all entity, triple, and temporal `verbatim_quote`
    fields through a SuffixAutomaton over `text` UTF-8 bytes.

    Raw integer byte offsets emitted by an LLM are ignored. Any triple whose
    `verbatim_quote` cannot be anchored to exact episode UTF-8 bytes is rejected.
    """
    sam = SuffixAutomaton.from_text(text)

    anchored_entities: list[dict[str, Any]] = []
    for item in raw_payload.get("entities", []):
        if not isinstance(item, Mapping):
            continue
        name = re.sub(r"\s+", " ", str(item.get("name", ""))).strip()
        if not name:
            continue
        occ = _parse_occurrence(item.get("occurrence", 1))
        quote = str(item.get("verbatim_quote") or "")
        span = sam.resolve_byte_span(quote, occurrence=occ) if quote.strip() else None
        if span is None:
            span = sam.resolve_byte_span(name, occurrence=occ)
        if span is None:
            continue
        anchored_entities.append(
            {
                "name": name,
                "entity_type": str(item.get("entity_type") or _infer_entity_type(name)).strip(),
                "aliases": list(item.get("aliases", [])),
                "byte_start": span.start,
                "byte_end": span.end,
            }
        )

    anchored_triples: list[dict[str, Any]] = []
    for item in raw_payload.get("triples", []):
        if not isinstance(item, Mapping):
            continue
        quote = str(item.get("verbatim_quote") or "")
        if not quote.strip():
            # Reject triples without a verbatim quote anchored to the episode text.
            continue
        occ = _parse_occurrence(item.get("occurrence", 1))
        span = sam.resolve_byte_span(quote, occurrence=occ)
        if span is None:
            # Reject any triple whose quote cannot be anchored to exact episode UTF-8 bytes.
            continue
        subj = re.sub(r"\s+", " ", str(item.get("subject", ""))).strip()
        pred = re.sub(r"\s+", "_", str(item.get("predicate", "")).strip()).upper()
        obj = re.sub(r"\s+", " ", str(item.get("obj", item.get("object", "")))).strip()
        if not subj or not pred or not obj or subj == obj:
            continue
        anchored_triples.append(
            {
                "subject": subj,
                "subject_type": str(item.get("subject_type") or _infer_entity_type(subj)).strip(),
                "predicate": pred,
                "obj": obj,
                "object_type": str(item.get("object_type") or _infer_entity_type(obj)).strip(),
                "confidence": round(max(0.0, min(1.0, float(item.get("confidence", 0.8)))), 4),
                "byte_start": span.start,
                "byte_end": span.end,
                "temporal_hint": (
                    str(item["temporal_hint"]) if item.get("temporal_hint") else None
                ),
            }
        )

    anchored_temporals: list[dict[str, Any]] = []
    for item in raw_payload.get("temporal_hints", []):
        if not isinstance(item, Mapping):
            continue
        txt = str(item.get("text", "")).strip()
        if not txt:
            continue
        occ = _parse_occurrence(item.get("occurrence", 1))
        quote = str(item.get("verbatim_quote") or "")
        span = sam.resolve_byte_span(quote, occurrence=occ) if quote.strip() else None
        if span is None:
            span = sam.resolve_byte_span(txt, occurrence=occ)
        if span is None:
            continue
        anchored_temporals.append(
            {
                "text": txt,
                "kind": str(item.get("kind", "point_in_time")),
                "normalized": str(item["normalized"]) if item.get("normalized") is not None else None,
                "byte_start": span.start,
                "byte_end": span.end,
            }
        )

    return {
        "entities": anchored_entities,
        "triples": anchored_triples,
        "temporal_hints": anchored_temporals,
    }


class OpenAICompatibleExtractor:
    """Single-pass JSON-structured extractor using stdlib `urllib.request`.

    Compatible with OpenAI-style `/v1/chat/completions`, Ollama, and vLLM.
    Requests strict JSON Schema output with `verbatim_quote` + `occurrence` and
    suppresses reasoning tokens by default (`enable_thinking=False`). Every
    returned `ByteSpan` is deterministically anchored through `SuffixAutomaton`;
    unanchored triples are rejected. Never invoked automatically — callers must
    explicitly pass `base_url` and `model`.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_seconds: float = 30.0,
        extractor_id: Optional[str] = None,
        enable_thinking: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.extractor_id = extractor_id or f"openai-compat:{model}"
        self.enable_thinking = bool(enable_thinking)

    def extract_chunk(
        self,
        text: str,
        *,
        group_id: str,
        source_uri: str,
    ) -> dict[str, Any]:
        system_prompt = (
            "Extract entities, open triples, and temporal hints from the text in a SINGLE pass. "
            "Respond strictly with JSON conforming to the provided schema containing keys "
            "'entities', 'triples', and 'temporal_hints'. For every item, copy an exact "
            "'verbatim_quote' substring from the input text and its 1-based 'occurrence' index "
            "instead of numeric byte offsets."
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "geomem_single_pass_extraction",
                    "strict": True,
                    "schema": EXTRACTION_JSON_SCHEMA,
                },
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"group_id={group_id}\nsource_uri={source_uri}\n\n{text}",
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url=f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return _anchor_llm_extraction_with_sam(text, parsed)


# ── Single-Pass Extractor Orchestrator ───────────────────────────────────────


class SinglePassExtractor:
    """Guarantees at most 1 backend/LLM call per episode chunk and deterministic canonical output."""

    def __init__(self, backend: Optional[ChunkExtractorBackend] = None) -> None:
        self._backend: ChunkExtractorBackend = backend or OfflineRuleExtractor()
        self.total_llm_calls: int = 0

    @property
    def extractor_id(self) -> str:
        return self._backend.extractor_id

    def extract_episode(
        self,
        text: str,
        *,
        group_id: str,
        source_uri: str = "",
        episode_id: Optional[str] = None,
    ) -> ExtractedEpisode:
        """Extract entities, open triples, temporal hints, and exact UTF-8 byte spans
        in at most 1 backend call."""
        raw_bytes = text.encode("utf-8")
        ep_sha = hashlib.sha256(raw_bytes).hexdigest()
        ep_id = episode_id or stable_id("episode", group_id, source_uri, ep_sha)

        if not text.strip():
            return ExtractedEpisode(
                episode_id=ep_id,
                group_id=group_id,
                source_uri=source_uri,
                episode_sha256=ep_sha,
                entities=[],
                triples=[],
                temporal_hints=[],
                byte_spans=[],
                extractor_id=self.extractor_id,
                llm_calls_made=0,
            )

        calls_before = self.total_llm_calls
        raw_result = self._backend.extract_chunk(
            text, group_id=group_id, source_uri=source_uri
        )
        calls_increment = int(getattr(self._backend, "llm_calls_per_chunk", 1))
        if calls_increment < 0:
            calls_increment = 0
        self.total_llm_calls += calls_increment
        calls_for_chunk = self.total_llm_calls - calls_before
        assert calls_for_chunk <= 1, f"single-pass violated: {calls_for_chunk} calls made"

        sam = SuffixAutomaton.from_text(text)

        entities: list[ExtractedEntity] = []
        seen_ent: set[tuple[str, str]] = set()
        for item in raw_result.get("entities", []):
            name = re.sub(r"\s+", " ", str(item.get("name", ""))).strip()
            if not name:
                continue
            etype = str(item.get("entity_type") or _infer_entity_type(name)).strip()
            ekey = (etype, name)
            if ekey in seen_ent:
                continue
            if "verbatim_quote" in item:
                occ = _parse_occurrence(item.get("occurrence", 1))
                resolved = sam.resolve_byte_span(str(item.get("verbatim_quote") or ""), occurrence=occ)
                if resolved is None:
                    resolved = sam.resolve_byte_span(name, occurrence=occ)
                if resolved is None:
                    continue
                span = resolved
            elif "byte_start" in item and "byte_end" in item:
                span = ByteSpan(int(item["byte_start"]), int(item["byte_end"]))
            else:
                span = sam.resolve_byte_span(name) or _find_byte_span(text, name)
            seen_ent.add(ekey)
            aliases = tuple(sorted({str(a).strip() for a in item.get("aliases", []) if str(a).strip()}))
            entities.append(
                ExtractedEntity(name=name, entity_type=etype, aliases=aliases, span=span)
            )

        triples: list[OpenTriple] = []
        seen_triples: set[tuple[str, str, str, str, str]] = set()
        for item in raw_result.get("triples", []):
            subj = re.sub(r"\s+", " ", str(item.get("subject", ""))).strip()
            pred = re.sub(r"\s+", "_", str(item.get("predicate", "")).strip()).upper()
            obj = re.sub(r"\s+", " ", str(item.get("obj", item.get("object", "")))).strip()
            if not subj or not pred or not obj or subj == obj:
                continue
            stype = str(item.get("subject_type") or _infer_entity_type(subj)).strip()
            otype = str(item.get("object_type") or _infer_entity_type(obj)).strip()
            tkey = (stype, subj, pred, otype, obj)
            if tkey in seen_triples:
                continue
            if "verbatim_quote" in item:
                occ = _parse_occurrence(item.get("occurrence", 1))
                resolved = sam.resolve_byte_span(str(item.get("verbatim_quote") or ""), occurrence=occ)
                if resolved is None:
                    # Reject triples whose verbatim quote cannot be anchored to episode bytes.
                    continue
                span = resolved
            elif "byte_start" in item and "byte_end" in item:
                span = ByteSpan(int(item["byte_start"]), int(item["byte_end"]))
            else:
                span = sam.resolve_byte_span(subj) or _find_byte_span(text, subj)
            seen_triples.add(tkey)
            triples.append(
                OpenTriple(
                    subject=subj,
                    subject_type=stype,
                    predicate=pred,
                    obj=obj,
                    object_type=otype,
                    confidence=round(float(item.get("confidence", 0.8)), 4),
                    span=span,
                    temporal_hint=(
                        str(item["temporal_hint"]) if item.get("temporal_hint") else None
                    ),
                )
            )
            # Ensure triple endpoints exist in entities list
            for nm, tp in ((subj, stype), (obj, otype)):
                if (tp, nm) not in seen_ent:
                    seen_ent.add((tp, nm))
                    ent_span = sam.resolve_byte_span(nm) or _find_byte_span(text, nm, fallback=span)
                    entities.append(
                        ExtractedEntity(
                            name=nm,
                            entity_type=tp,
                            aliases=(),
                            span=ent_span,
                        )
                    )

        temporal_hints: list[TemporalHint] = []
        for item in raw_result.get("temporal_hints", []):
            txt = str(item.get("text", "")).strip()
            if not txt:
                continue
            kind = str(item.get("kind", "point_in_time"))
            norm = str(item["normalized"]) if item.get("normalized") is not None else None
            if "verbatim_quote" in item:
                occ = _parse_occurrence(item.get("occurrence", 1))
                resolved = sam.resolve_byte_span(str(item.get("verbatim_quote") or ""), occurrence=occ)
                if resolved is None:
                    resolved = sam.resolve_byte_span(txt, occurrence=occ)
                if resolved is None:
                    continue
                span = resolved
            elif "byte_start" in item and "byte_end" in item:
                span = ByteSpan(int(item["byte_start"]), int(item["byte_end"]))
            else:
                span = sam.resolve_byte_span(txt) or _find_byte_span(text, txt)
            temporal_hints.append(
                TemporalHint(text=txt, kind=kind, normalized=norm, span=span)
            )

        # Canonical deterministic sorting
        entities.sort(key=lambda e: (e.entity_type, e.name, e.span.start, e.span.end))
        triples.sort(
            key=lambda t: (
                t.subject_type,
                t.subject,
                t.predicate,
                t.object_type,
                t.obj,
                t.span.start,
                t.span.end,
            )
        )
        temporal_hints.sort(key=lambda th: (th.span.start, th.span.end, th.kind, th.text))
        all_spans = sorted(
            {e.span for e in entities}
            | {t.span for t in triples}
            | {th.span for th in temporal_hints}
        )

        return ExtractedEpisode(
            episode_id=ep_id,
            group_id=group_id,
            source_uri=source_uri,
            episode_sha256=ep_sha,
            entities=entities,
            triples=triples,
            temporal_hints=temporal_hints,
            byte_spans=all_spans,
            extractor_id=self.extractor_id,
            llm_calls_made=calls_for_chunk,
        )

    def extract_batch(
        self,
        documents: Sequence[tuple[str, str]],
        *,
        group_id: str,
    ) -> list[ExtractedEpisode]:
        """Extract a batch of `(source_uri, text)` tuples with at most 1 call per document."""
        return [
            self.extract_episode(text, group_id=group_id, source_uri=uri)
            for uri, text in documents
        ]


# ── Deterministic Snapshot / Artifact v2 Builder ─────────────────────────────


def _populate_writer_from_episodes(
    writer: CorpusArtifactWriterV2,
    episodes: Sequence[ExtractedEpisode],
    reference_time: Optional[datetime.datetime] = None,
) -> None:
    ref_time = reference_time or datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    now = datetime.datetime.now(datetime.timezone.utc)

    # Accumulate episodes, nodes, and relations in canonical sorted order.
    node_sources: dict[str, set[str]] = {}
    node_meta: dict[str, tuple[str, str, str, set[str]]] = {}

    for ep in sorted(episodes, key=lambda e: e.episode_id):
        writer.add_episode(
            Episode(
                episode_id=ep.episode_id,
                group_id=ep.group_id,
                source_type="text",
                source_uri=ep.source_uri,
                source_version="1",
                content_hash=ep.episode_sha256,
                reference_time=ref_time,
                ingested_at=now,
                metadata_json=json.dumps(
                    {
                        "extractor_id": ep.extractor_id,
                        "llm_calls_made": ep.llm_calls_made,
                        "n_temporal_hints": len(ep.temporal_hints),
                    },
                    sort_keys=True,
                ),
            )
        )
        for ent in ep.entities:
            nid = stable_id("node", ep.group_id, ent.entity_type, ent.name)
            node_sources.setdefault(nid, set()).add(ep.episode_id)
            if nid not in node_meta:
                node_meta[nid] = (ep.group_id, ent.entity_type, ent.name, set(ent.aliases))
            else:
                node_meta[nid][3].update(ent.aliases)

        for tr in ep.triples:
            src_id = stable_id("node", ep.group_id, tr.subject_type, tr.subject)
            dst_id = stable_id("node", ep.group_id, tr.object_type, tr.obj)
            edge_id = stable_id("edge", ep.group_id, src_id, tr.predicate, dst_id, ep.episode_id)
            writer.add_relation(
                Relation(
                    edge_id=edge_id,
                    source_node_id=src_id,
                    target_node_id=dst_id,
                    relation_type=tr.predicate,
                    authority="extracted_proposed",
                    status="proposed",
                    confidence=tr.confidence,
                    episode_ids=[ep.episode_id],
                    valid_from=None,
                    valid_to=None,
                    extractor_version=ep.extractor_id,
                    acceptance_reason="",
                    attributes_json=json.dumps(
                        {
                            "byte_span": [tr.span.start, tr.span.end],
                            "episode_sha256": ep.episode_sha256,
                            "temporal_hint": tr.temporal_hint,
                        },
                        sort_keys=True,
                    ),
                )
            )

    for nid in sorted(node_meta.keys()):
        gid, etype, name, aliases = node_meta[nid]
        writer.add_node(
            Node(
                node_id=nid,
                external_uuid="",
                group_id=gid,
                node_types=[etype],
                canonical_name=name,
                aliases=sorted(aliases),
                summary="",
                created_at=now,
                valid_from=None,
                valid_to=None,
                source_ids=sorted(node_sources[nid]),
            )
        )


def compute_episodes_snapshot_id(
    episodes: Sequence[ExtractedEpisode],
    *,
    corpus_id: str = "single-pass",
    reference_time: Optional[datetime.datetime] = None,
) -> str:
    """Compute the wall-clock-independent `memory_snapshot_id` for extracted episodes."""
    from ..ground.artifact_v2 import LocalArtifactIO

    writer = CorpusArtifactWriterV2(LocalArtifactIO("."), corpus_id, source="extract:single-pass")
    _populate_writer_from_episodes(writer, episodes, reference_time=reference_time)
    return writer.memory_snapshot_id()


def write_extracted_episodes_artifact_v2(
    episodes: Sequence[ExtractedEpisode],
    *,
    base_path: Union[str, Path],
    corpus_id: str,
    reference_time: Optional[datetime.datetime] = None,
    write_parquet: Optional[bool] = None,
) -> ManifestV2:
    """Commit extracted episodes to a deterministic Artifact v2 directory."""
    writer = open_writer_v2(base_path, corpus_id, source="extract:single-pass")
    _populate_writer_from_episodes(writer, episodes, reference_time=reference_time)
    return writer.commit(write_parquet=write_parquet)
