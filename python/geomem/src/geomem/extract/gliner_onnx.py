# Purpose: Opt-in zero-LLM GLiNER ONNX span extractor (`llm_calls_made == 0`) with
#          lazy `onnxruntime` loading, exact UTF-8 ByteSpan anchoring, calibrated
#          confidence scores, and an injectable offline `predict_fn` test backend.
# Architectural layer: python/geomem (geomem.extract).
# Created: 2026-12-08.

"""Opt-in local GLiNER ONNX span extractor (`geomem.extract.gliner_onnx`).

Properties:
  - `llm_calls_made == 0` (local encoder-only span extraction; zero LLM calls).
  - Dynamically imports `onnxruntime` only when loading a real ONNX model path,
    so base `geomem` runs with zero ONNX runtime installed.
  - Anchors every predicted span strictly to exact UTF-8 `ByteSpan(start, end)`
    offsets verified against the episode's UTF-8 bytes via `SuffixAutomaton`.
  - Applies deterministic temperature calibration to raw confidence scores and
    supports an injectable `predict_fn` for offline deterministic tests.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

from ..ground.artifact_v2 import stable_id
from .single_pass import (
    ExtractedEntity,
    ExtractedEpisode,
    TemporalHint,
)
from .suffix_fst import ByteSpan, SuffixAutomaton

DEFAULT_GLINER_LABELS: tuple[str, ...] = (
    "Policy",
    "Ticket",
    "OrgUnit",
    "System",
    "Clause",
    "Person",
    "Organization",
    "Location",
    "Date",
)

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_QUARTER_RE = re.compile(r"\b(Q[1-4]\s+\d{4})\b", re.IGNORECASE)


@dataclass(frozen=True)
class GLiNERSpan:
    """Raw predicted span from a GLiNER ONNX session or injected `predict_fn`."""

    text: str
    label: str
    score: float
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    byte_start: Optional[int] = None
    byte_end: Optional[int] = None
    is_logit: bool = False


PredictFn = Callable[
    [str, Sequence[str]],
    Sequence[Union[GLiNERSpan, Mapping[str, Any]]],
]


def calibrate_confidence(
    raw_score: float,
    *,
    temperature: float = 1.0,
    is_logit: bool = False,
) -> float:
    """Deterministically calibrate a raw probability or logit into `[0.0, 1.0]`.

    Uses temperature scaling in logit space (`sigmoid(logit / T)`).
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0.0")

    val = float(raw_score)
    if math.isnan(val):
        return 0.0

    if is_logit:
        logit = val
    else:
        clamped = max(1e-7, min(1.0 - 1e-7, val))
        if abs(temperature - 1.0) < 1e-12:
            return round(max(0.0, min(1.0, val)), 4)
        logit = math.log(clamped / (1.0 - clamped))

    scaled = max(-60.0, min(60.0, logit / temperature))
    prob = 1.0 / (1.0 + math.exp(-scaled))
    return round(max(0.0, min(1.0, prob)), 4)


def _coerce_span(item: Union[GLiNERSpan, Mapping[str, Any]]) -> Optional[GLiNERSpan]:
    if isinstance(item, GLiNERSpan):
        return item
    if not isinstance(item, Mapping):
        return None
    txt = str(item.get("text", ""))
    label = str(item.get("label", item.get("entity_type", ""))).strip()
    if not label:
        return None
    raw_score = float(item.get("score", item.get("confidence", 0.0)))
    return GLiNERSpan(
        text=txt,
        label=label,
        score=raw_score,
        char_start=int(item["char_start"]) if item.get("char_start") is not None else None,
        char_end=int(item["char_end"]) if item.get("char_end") is not None else None,
        byte_start=int(item["byte_start"]) if item.get("byte_start") is not None else None,
        byte_end=int(item["byte_end"]) if item.get("byte_end") is not None else None,
        is_logit=bool(item.get("is_logit", False)),
    )


def _anchor_gliner_span(
    text: str,
    raw_bytes: bytes,
    sam: SuffixAutomaton,
    span: GLiNERSpan,
) -> Optional[ByteSpan]:
    """Verify or resolve a predicted span strictly to an exact UTF-8 `ByteSpan`."""
    n_bytes = len(raw_bytes)

    # 1. Verified explicit UTF-8 byte offsets
    if span.byte_start is not None and span.byte_end is not None:
        bs, be = span.byte_start, span.byte_end
        if 0 <= bs < be <= n_bytes:
            try:
                sliced = raw_bytes[bs:be].decode("utf-8")
            except UnicodeDecodeError:
                sliced = ""
            if sliced.strip() and (
                not span.text.strip()
                or sliced == span.text
                or " ".join(sliced.split()) == " ".join(span.text.split())
            ):
                return ByteSpan(start=bs, end=be)

    # 2. Verified explicit character offsets -> exact UTF-8 byte offsets
    if span.char_start is not None and span.char_end is not None:
        cs, ce = span.char_start, span.char_end
        if 0 <= cs < ce <= len(text):
            sliced = text[cs:ce]
            if sliced.strip() and (
                not span.text.strip()
                or sliced == span.text
                or " ".join(sliced.split()) == " ".join(span.text.split())
            ):
                bs = len(text[:cs].encode("utf-8"))
                be = len(text[:ce].encode("utf-8"))
                if 0 <= bs < be <= n_bytes:
                    return ByteSpan(start=bs, end=be)

    # 3. Deterministic SuffixAutomaton resolution on span text
    if span.text.strip():
        return sam.resolve_byte_span(span.text, occurrence=1)
    return None


def _normalize_temporal_from_span(label: str, text: str) -> Optional[tuple[str, Optional[str]]]:
    lower_label = label.strip().lower()
    if lower_label not in {"date", "temporal", "time", "effective_date", "expiry_date"}:
        return None
    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        return ("point_in_time", m_iso.group(1))
    m_q = _QUARTER_RE.search(text)
    if m_q:
        return ("quarter", m_q.group(1).upper())
    return ("point_in_time", None)


class GLiNEROnnxExtractor:
    """Opt-in local GLiNER ONNX span extractor implementing `ChunkExtractorBackend`.

    - Always runs with `llm_calls_made == 0` (`llm_calls_per_chunk = 0`).
    - Imports `onnxruntime` dynamically only when `model_path` is invoked without
      an injected `predict_fn`.
    - Produces exact UTF-8 `ByteSpan`s and calibrated confidence scores in
      deterministic canonical order.
    """

    llm_calls_per_chunk: int = 0

    def __init__(
        self,
        *,
        model_path: Optional[Union[str, Path]] = None,
        labels: Sequence[str] = DEFAULT_GLINER_LABELS,
        threshold: float = 0.5,
        temperature: float = 1.0,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        predict_fn: Optional[PredictFn] = None,
        onnx_decoder: Optional[Callable[[Any, str, Sequence[str]], Sequence[Union[GLiNERSpan, Mapping[str, Any]]]]] = None,
        extractor_id: Optional[str] = None,
    ) -> None:
        if model_path is None and predict_fn is None:
            raise ValueError("GLiNEROnnxExtractor requires either `model_path` or `predict_fn`")
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must be in [0.0, 1.0]")
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0.0")

        self.model_path: Optional[Path] = Path(model_path) if model_path is not None else None
        self.labels: tuple[str, ...] = tuple(str(lbl).strip() for lbl in labels if str(lbl).strip())
        self.threshold: float = float(threshold)
        self.temperature: float = float(temperature)
        self.providers: tuple[str, ...] = tuple(providers)
        self._predict_fn: Optional[PredictFn] = predict_fn
        self._onnx_decoder = onnx_decoder
        self._session: Any = None
        self.extractor_id: str = extractor_id or "geomem-gliner-onnx-v1"

    def _ensure_session(self) -> Any:
        """Lazily import `onnxruntime` and construct an `InferenceSession`."""
        if self._session is not None:
            return self._session
        if self.model_path is None:
            raise RuntimeError("No ONNX `model_path` configured")
        if not self.model_path.exists():
            raise FileNotFoundError(f"GLiNER ONNX model not found: {self.model_path}")
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "GLiNEROnnxExtractor requires optional dependency 'onnxruntime'. "
                "Install with: pip install 'geomem[onnx]'"
            ) from exc

        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=list(self.providers),
        )
        return self._session

    def _predict_raw(self, text: str) -> Sequence[Union[GLiNERSpan, Mapping[str, Any]]]:
        if self._predict_fn is not None:
            return self._predict_fn(text, self.labels)
        session = self._ensure_session()
        if self._onnx_decoder is not None:
            return self._onnx_decoder(session, text, self.labels)
        raise RuntimeError(
            "GLiNEROnnxExtractor ONNX session loaded, but no `onnx_decoder` tokenizer/decoder "
            "was supplied for this model's input tensor schema."
        )

    def extract_chunk(
        self,
        text: str,
        *,
        group_id: str,
        source_uri: str,
    ) -> dict[str, Any]:
        """Run local span extraction (`llm_calls_made == 0`) with exact UTF-8 byte spans
        and calibrated confidence scores."""
        del group_id, source_uri
        if not text.strip():
            return {
                "entities": [],
                "triples": [],
                "temporal_hints": [],
                "entity_scores": {},
                "llm_calls_made": 0,
            }

        raw_bytes = text.encode("utf-8")
        sam = SuffixAutomaton.from_text(text)
        raw_spans = self._predict_raw(text)

        # Deduplicate deterministically by (entity_type, canonical_name, span.start, span.end),
        # retaining the highest calibrated score.
        best_entities: dict[tuple[str, str, int, int], tuple[dict[str, Any], float]] = {}
        temporal_hints: list[dict[str, Any]] = []
        seen_temporals: set[tuple[int, int, str, str]] = set()

        for item in raw_spans:
            parsed = _coerce_span(item)
            if parsed is None:
                continue
            calibrated = calibrate_confidence(
                parsed.score,
                temperature=self.temperature,
                is_logit=parsed.is_logit,
            )
            if calibrated < self.threshold:
                continue
            bspan = _anchor_gliner_span(text, raw_bytes, sam, parsed)
            if bspan is None:
                continue

            exact_slice = raw_bytes[bspan.start : bspan.end].decode("utf-8")
            clean_name = re.sub(r"\s+", " ", exact_slice).strip()
            if not clean_name:
                continue

            temp_info = _normalize_temporal_from_span(parsed.label, clean_name)
            if temp_info is not None:
                t_kind, t_norm = temp_info
                t_key = (bspan.start, bspan.end, t_kind, clean_name)
                if t_key not in seen_temporals:
                    seen_temporals.add(t_key)
                    temporal_hints.append(
                        {
                            "text": clean_name,
                            "kind": t_kind,
                            "normalized": t_norm,
                            "byte_start": bspan.start,
                            "byte_end": bspan.end,
                            "confidence": calibrated,
                        }
                    )
                continue

            ekey = (parsed.label, clean_name, bspan.start, bspan.end)
            prev = best_entities.get(ekey)
            if prev is None or calibrated > prev[1]:
                best_entities[ekey] = (
                    {
                        "name": clean_name,
                        "entity_type": parsed.label,
                        "aliases": [],
                        "byte_start": bspan.start,
                        "byte_end": bspan.end,
                        "confidence": calibrated,
                    },
                    calibrated,
                )

        entities = [
            best_entities[k][0]
            for k in sorted(best_entities.keys())
        ]
        temporal_hints.sort(
            key=lambda th: (th["byte_start"], th["byte_end"], th["kind"], th["text"])
        )
        entity_scores = {
            f"{e['entity_type']}:{e['name']}@{e['byte_start']}:{e['byte_end']}": e["confidence"]
            for e in entities
        }

        return {
            "entities": entities,
            "triples": [],
            "temporal_hints": temporal_hints,
            "entity_scores": entity_scores,
            "llm_calls_made": 0,
        }

    def extract_episode(
        self,
        text: str,
        *,
        group_id: str,
        source_uri: str = "",
        episode_id: Optional[str] = None,
    ) -> ExtractedEpisode:
        """Convenience direct single-episode extraction returning `ExtractedEpisode`
        with `llm_calls_made == 0`."""
        raw_bytes = text.encode("utf-8")
        ep_sha = hashlib.sha256(raw_bytes).hexdigest()
        ep_id = episode_id or stable_id("episode", group_id, source_uri, ep_sha)

        result = self.extract_chunk(text, group_id=group_id, source_uri=source_uri)
        entities: list[ExtractedEntity] = []
        seen_ent: set[tuple[str, str]] = set()
        for item in result["entities"]:
            ekey = (item["entity_type"], item["name"])
            if ekey in seen_ent:
                continue
            seen_ent.add(ekey)
            entities.append(
                ExtractedEntity(
                    name=item["name"],
                    entity_type=item["entity_type"],
                    aliases=tuple(sorted(item.get("aliases", []))),
                    span=ByteSpan(start=int(item["byte_start"]), end=int(item["byte_end"])),
                )
            )

        temporal_hints = [
            TemporalHint(
                text=item["text"],
                kind=item["kind"],
                normalized=item["normalized"],
                span=ByteSpan(start=int(item["byte_start"]), end=int(item["byte_end"])),
            )
            for item in result["temporal_hints"]
        ]

        entities.sort(key=lambda e: (e.entity_type, e.name, e.span.start, e.span.end))
        temporal_hints.sort(key=lambda th: (th.span.start, th.span.end, th.kind, th.text))
        all_spans = sorted({e.span for e in entities} | {th.span for th in temporal_hints})

        return ExtractedEpisode(
            episode_id=ep_id,
            group_id=group_id,
            source_uri=source_uri,
            episode_sha256=ep_sha,
            entities=entities,
            triples=[],
            temporal_hints=temporal_hints,
            byte_spans=all_spans,
            extractor_id=self.extractor_id,
            llm_calls_made=0,
        )
