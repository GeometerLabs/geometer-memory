# Purpose: Unit tests for SuffixAutomaton (exact & whitespace-aligned UTF-8 byte spans,
#          multi-byte Indic/Unicode text, GBNF substring export), OpenAICompatibleExtractor
#          verbatim-quote anchoring & thinking suppression, and opt-in GLiNEROnnxExtractor.
# Architectural layer: python/geomem/tests.
# Created: 2026-12-08.

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from geomem.extract import (
    EXTRACTION_JSON_SCHEMA,
    ByteSpan,
    ChunkExtractorBackend,
    GLiNEROnnxExtractor,
    GLiNERSpan,
    OpenAICompatibleExtractor,
    SinglePassExtractor,
    SuffixAutomaton,
    calibrate_confidence,
    compute_episodes_snapshot_id,
)


# ── SuffixAutomaton (SAM / Substring FST) Tests ──────────────────────────────


def test_suffix_automaton_linear_size_and_exact_occurrences() -> None:
    text = "ababa — Policy POL-1 requires Policy POL-1 review by Compliance Team."
    sam = SuffixAutomaton.from_text(text)
    raw = text.encode("utf-8")

    # Classic SAM upper bound: |Q| <= max(1, 2*n - 1) for n >= 2
    assert sam.num_states <= max(1, 2 * len(raw) - 1)

    assert sam.contains("ababa")
    assert sam.contains("Policy POL-1")
    assert not sam.contains("Policy POL-999")

    # Overlapping matches: "aba" occurs twice in "ababa" at [0, 3) and [2, 5)
    aba_spans = sam.find_all_byte_spans("aba")
    assert aba_spans == [ByteSpan(0, 3), ByteSpan(2, 5)]
    for sp in aba_spans:
        assert sam.slice_bytes(sp) == "aba"

    # Repeated policy token with 1-based occurrence selection
    pol_spans = sam.find_all_byte_spans("Policy POL-1")
    assert len(pol_spans) == 2
    assert sam.resolve_byte_span("Policy POL-1", occurrence=1) == pol_spans[0]
    assert sam.resolve_byte_span("Policy POL-1", occurrence=2) == pol_spans[1]
    assert sam.resolve_byte_span("Policy POL-1", occurrence=3) is None
    assert sam.resolve_byte_span("Policy POL-1", occurrence=0) is None
    assert sam.resolve_byte_span("") is None


def test_suffix_automaton_multibyte_unicode_and_indic_scripts() -> None:
    # Mix Devanagari, Malayalam, Kannada, currency symbol, and ASCII
    text = (
        "नीति POL-7: ₹500 तक रिफंड की अनुमति है।\n"
        "കേരളം സ്റ്റോർ — 정책 확인 — ಕನ್ನಡ ನೀತಿ POL-7 लागू है।"
    )
    sam = SuffixAutomaton.from_text(text)
    raw = text.encode("utf-8")

    for quote in ("नीति POL-7", "₹500 तक रिफंड", "കേരളം സ്റ്റോർ", "ಕನ್ನಡ ನೀತಿ POL-7"):
        assert sam.contains(quote)
        span = sam.resolve_byte_span(quote, occurrence=1)
        assert span is not None
        assert 0 <= span.start < span.end <= len(raw)
        assert raw[span.start : span.end].decode("utf-8") == quote

    # "POL-7" occurs twice with multi-byte prefixes before each occurrence
    pol_spans = sam.find_all_byte_spans("POL-7")
    assert len(pol_spans) == 2
    assert sam.slice_bytes(pol_spans[0]) == "POL-7"
    assert sam.slice_bytes(pol_spans[1]) == "POL-7"
    assert pol_spans[0].start > 10  # "नीति " is 13 UTF-8 bytes


def test_suffix_automaton_whitespace_collapsed_alignment_back_to_original_bytes() -> None:
    text = (
        "  नीति   POL-42\n\tलागू    करती है   Compliance\n   Team   review.\n"
        "Second block:\n  नीति\tPOL-42   लागू करती है\n"
    )
    sam = SuffixAutomaton.from_text(text)
    raw = text.encode("utf-8")

    # Query has single ASCII spaces while original has tabs, newlines, and repeated spaces
    quote_1 = "नीति POL-42 लागू करती है Compliance Team review."
    span_1 = sam.resolve_byte_span(quote_1, occurrence=1)
    assert span_1 is not None
    sliced_1 = raw[span_1.start : span_1.end].decode("utf-8")
    assert " ".join(sliced_1.split()) == quote_1
    assert sliced_1.startswith("नीति")
    assert sliced_1.endswith("review.")

    # Occurrence=2 resolves strictly to the second whitespace-collapsed occurrence
    quote_rep = "नीति POL-42 लागू करती है"
    s1 = sam.resolve_byte_span(quote_rep, occurrence=1)
    s2 = sam.resolve_byte_span(quote_rep, occurrence=2)
    assert s1 is not None and s2 is not None
    assert s1.end < s2.start
    assert " ".join(sam.slice_bytes(s1).split()) == quote_rep
    assert " ".join(sam.slice_bytes(s2).split()) == quote_rep


def test_suffix_automaton_gbnf_export() -> None:
    text = 'Policy "POL-1" requires Finance Team approval.\nEffective 2026-03-01.\n'
    sam = SuffixAutomaton.from_text(text)

    gbnf = sam.export_gbnf_substring_rule(rule_name="episode-quote", max_spans=12)
    assert gbnf.startswith("episode-quote ::= ")
    assert gbnf.endswith("\n")
    # Quotes inside literals must be properly escaped
    assert '\\"POL-1\\"' in gbnf

    # Count emitted alternatives <= max_spans
    rhs = gbnf.split("::=", 1)[1].strip()
    alts = [part.strip() for part in rhs.split(" | ")]
    assert 1 <= len(alts) <= 12
    for alt in alts:
        assert alt.startswith('"') and alt.endswith('"')
        unescaped = json.loads(alt)
        assert sam.contains(unescaped)

    # Empty text emits valid empty literal rule
    empty_gbnf = SuffixAutomaton.from_text("   ").export_gbnf_substring_rule()
    assert empty_gbnf == 'episode-quote ::= ""\n'

    with pytest.raises(ValueError):
        sam.export_gbnf_substring_rule(rule_name="bad rule name!")


# ── OpenAICompatibleExtractor Verbatim-Quote Anchoring Tests ─────────────────


class _FakeHttpResponse:
    def __init__(self, body_dict: dict[str, Any]) -> None:
        self._buf = io.BytesIO(json.dumps(body_dict).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def test_openai_extractor_strict_schema_thinking_off_and_sam_anchoring() -> None:
    episode_text = (
        "नीति नोट: Policy POL-10 requires Compliance Team approval effective 2026-04-01.\n"
        "Later addendum: Policy POL-10 supersedes Policy POL-09 until 2027-01-01.\n"
    )
    captured_requests: list[dict[str, Any]] = []

    llm_json = {
        "entities": [
            {
                "name": "Policy POL-10",
                "entity_type": "Policy",
                "aliases": ["POL-10"],
                "verbatim_quote": "Policy POL-10",
                "occurrence": 2,
                # Bogus raw integer offsets must be ignored!
                "byte_start": 9999,
                "byte_end": 10050,
            },
            {
                "name": "Ghost Entity",
                "entity_type": "Entity",
                "aliases": [],
                "verbatim_quote": "This entity never appears in text",
                "occurrence": 1,
            },
        ],
        "triples": [
            {
                "subject": "Policy POL-10",
                "subject_type": "Policy",
                "predicate": "REQUIRES",
                "obj": "Compliance Team",
                "object_type": "OrgUnit",
                "confidence": 0.93,
                "verbatim_quote": "Policy POL-10 requires Compliance Team approval",
                "occurrence": 1,
                "temporal_hint": "2026-04-01",
                # Bogus raw integer offsets must be ignored!
                "byte_start": 0,
                "byte_end": 5,
            },
            {
                "subject": "Policy POL-10",
                "subject_type": "Policy",
                "predicate": "SUPERSEDES",
                "obj": "Policy POL-09",
                "object_type": "Policy",
                "confidence": 0.91,
                # Whitespace-different quote should still align to original bytes!
                "verbatim_quote": "Policy   POL-10   supersedes   Policy POL-09",
                "occurrence": 1,
                "temporal_hint": "2027-01-01",
            },
            {
                "subject": "Policy POL-10",
                "subject_type": "Policy",
                "predicate": "GRANTS",
                "obj": "Unlimited Refund",
                "object_type": "Entity",
                "confidence": 0.99,
                # Fabricated quote not present in episode -> MUST be rejected!
                "verbatim_quote": "Policy POL-10 grants Unlimited Refund to everyone",
                "occurrence": 1,
                "temporal_hint": None,
            },
        ],
        "temporal_hints": [
            {
                "text": "effective 2026-04-01",
                "kind": "effective_from",
                "normalized": "2026-04-01",
                "verbatim_quote": "effective 2026-04-01",
                "occurrence": 1,
            },
            {
                "text": "2099-01-01",
                "kind": "point_in_time",
                "normalized": "2099-01-01",
                "verbatim_quote": "2099-01-01",
                "occurrence": 1,
            },
        ],
    }

    def fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHttpResponse:
        del timeout
        captured_requests.append(json.loads(req.data.decode("utf-8")))
        return _FakeHttpResponse(
            {"choices": [{"message": {"content": json.dumps(llm_json)}}]}
        )

    backend = OpenAICompatibleExtractor(
        base_url="http://127.0.0.1:8000",
        model="qwen3-4b-local",
    )
    assert backend.enable_thinking is False

    extractor = SinglePassExtractor(backend)
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        ep_1 = extractor.extract_episode(
            episode_text, group_id="acme", source_uri="policies/pol10.txt"
        )
        ep_2 = extractor.extract_episode(
            episode_text, group_id="acme", source_uri="policies/pol10.txt"
        )

    # Single-pass invariant & HTTP request contract
    assert len(captured_requests) == 2
    assert ep_1.llm_calls_made == 1
    assert extractor.total_llm_calls == 2

    req_payload = captured_requests[0]
    assert req_payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert req_payload["response_format"]["type"] == "json_schema"
    assert req_payload["response_format"]["json_schema"]["strict"] is True
    assert req_payload["response_format"]["json_schema"]["schema"] == EXTRACTION_JSON_SCHEMA

    # Fabricated triple rejected; only the 2 SAM-anchored triples survive
    assert len(ep_1.triples) == 2
    preds = [t.predicate for t in ep_1.triples]
    assert preds == ["REQUIRES", "SUPERSEDES"]

    raw = episode_text.encode("utf-8")
    for tr in ep_1.triples:
        sliced = raw[tr.span.start : tr.span.end].decode("utf-8")
        if tr.predicate == "REQUIRES":
            assert sliced == "Policy POL-10 requires Compliance Team approval"
        else:
            assert sliced == "Policy POL-10 supersedes Policy POL-09"

    # Occurrence=2 for Policy POL-10 entity must point to second occurrence in bytes
    sam = SuffixAutomaton.from_text(episode_text)
    expected_second_pol10 = sam.resolve_byte_span("Policy POL-10", occurrence=2)
    pol10_ents = [e for e in ep_1.entities if e.name == "Policy POL-10"]
    assert len(pol10_ents) == 1
    assert pol10_ents[0].span == expected_second_pol10
    assert all(e.name != "Ghost Entity" for e in ep_1.entities)

    # Unanchored temporal hint dropped; valid one anchored
    assert len(ep_1.temporal_hints) == 1
    th = ep_1.temporal_hints[0]
    assert raw[th.span.start : th.span.end].decode("utf-8") == "effective 2026-04-01"

    # Deterministic canonical output & snapshot ID parity
    assert ep_1 == ep_2
    assert compute_episodes_snapshot_id([ep_1]) == compute_episodes_snapshot_id([ep_2])


# ── GLiNEROnnxExtractor Tests ────────────────────────────────────────────────


def test_gliner_onnx_extractor_zero_llm_calls_calibration_and_utf8_spans() -> None:
    text = "नीति POL-88 के लिए Finance Team को 2026-08-15 तक मंजूरी देनी होगी।"
    raw = text.encode("utf-8")
    finance_char_start = text.index("Finance Team")
    finance_char_end = finance_char_start + len("Finance Team")

    def fake_predict(inp: str, labels: Any) -> list[Any]:
        assert inp == text
        assert "Policy" in labels
        return [
            # Text-only span -> resolved via SuffixAutomaton over multi-byte Devanagari
            GLiNERSpan(text="नीति POL-88", label="Policy", score=2.2, is_logit=True),
            # Char-offset span -> converted to exact UTF-8 byte span
            GLiNERSpan(
                text="Finance Team",
                label="OrgUnit",
                score=0.92,
                char_start=finance_char_start,
                char_end=finance_char_end,
            ),
            # Date span -> extracted as temporal hint
            {"text": "2026-08-15", "label": "Date", "score": 0.95},
            # Below threshold -> filtered out
            GLiNERSpan(text="मंजूरी", label="Entity", score=0.25),
            # Unanchored hallucinated span -> rejected
            GLiNERSpan(text="Nonexistent Span", label="OrgUnit", score=0.99),
        ]

    gliner = GLiNEROnnxExtractor(
        predict_fn=fake_predict,
        threshold=0.55,
        temperature=1.25,
    )
    assert isinstance(gliner, ChunkExtractorBackend)

    # Direct extraction: strictly 0 LLM calls
    ep_direct = gliner.extract_episode(text, group_id="acme", source_uri="docs/hi.txt")
    assert ep_direct.llm_calls_made == 0
    assert len(ep_direct.entities) == 2
    assert len(ep_direct.temporal_hints) == 1
    assert ep_direct.temporal_hints[0].normalized == "2026-08-15"

    for ent in ep_direct.entities:
        assert raw[ent.span.start : ent.span.end].decode("utf-8") == ent.name

    # Through SinglePassExtractor: still strictly 0 LLM calls
    sp = SinglePassExtractor(gliner)
    ep_wrapped = sp.extract_episode(text, group_id="acme", source_uri="docs/hi.txt")
    assert ep_wrapped.llm_calls_made == 0
    assert sp.total_llm_calls == 0
    assert ep_wrapped == ep_direct

    # Calibrated confidence score verification
    chunk = gliner.extract_chunk(text, group_id="acme", source_uri="docs/hi.txt")
    assert chunk["llm_calls_made"] == 0
    pol_item = next(e for e in chunk["entities"] if e["entity_type"] == "Policy")
    expected_cal = calibrate_confidence(2.2, temperature=1.25, is_logit=True)
    assert pol_item["confidence"] == expected_cal
    assert 0.55 <= pol_item["confidence"] <= 1.0

    # Base geomem never imports onnxruntime unless an actual ONNX model path is loaded
    assert "onnxruntime" not in sys.modules


def test_gliner_onnx_missing_runtime_gives_clean_error(tmp_path: Path) -> None:
    fake_model = tmp_path / "gliner.onnx"
    fake_model.write_bytes(b"fake-onnx-bytes")
    gliner = GLiNEROnnxExtractor(model_path=fake_model)

    with patch.dict(sys.modules, {"onnxruntime": None}):
        with pytest.raises(RuntimeError, match="onnxruntime"):
            gliner.extract_chunk("Policy POL-1", group_id="acme", source_uri="a.txt")

    with pytest.raises(ValueError, match="model_path"):
        GLiNEROnnxExtractor()
