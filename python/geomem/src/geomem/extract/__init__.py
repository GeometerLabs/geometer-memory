# Purpose: Package exports for geomem.extract (clean-licence document parsers
#          and single-pass structured open-triple + temporal-hint extraction).
# Architectural layer: python/geomem (geomem.extract).
# Created: 2026-12-07.

from __future__ import annotations

from .gliner_onnx import (
    DEFAULT_GLINER_LABELS,
    GLiNEROnnxExtractor,
    GLiNERSpan,
    calibrate_confidence,
)
from .parsers import (
    Heading,
    ParsedDocument,
    parse_docx,
    parse_file,
    parse_html,
    parse_markdown,
    parse_pdf,
    parse_text,
)
from .single_pass import (
    EXTRACTION_JSON_SCHEMA,
    ByteSpan,
    ChunkExtractorBackend,
    ExtractedEntity,
    ExtractedEpisode,
    OfflineRuleExtractor,
    OpenAICompatibleExtractor,
    OpenTriple,
    SinglePassExtractor,
    TemporalHint,
    compute_episodes_snapshot_id,
    write_extracted_episodes_artifact_v2,
)
from .suffix_fst import SuffixAutomaton

__all__ = [
    "ByteSpan",
    "ChunkExtractorBackend",
    "DEFAULT_GLINER_LABELS",
    "EXTRACTION_JSON_SCHEMA",
    "ExtractedEntity",
    "ExtractedEpisode",
    "GLiNEROnnxExtractor",
    "GLiNERSpan",
    "Heading",
    "OfflineRuleExtractor",
    "OpenAICompatibleExtractor",
    "OpenTriple",
    "ParsedDocument",
    "SinglePassExtractor",
    "SuffixAutomaton",
    "TemporalHint",
    "calibrate_confidence",
    "compute_episodes_snapshot_id",
    "parse_docx",
    "parse_file",
    "parse_html",
    "parse_markdown",
    "parse_pdf",
    "parse_text",
    "write_extracted_episodes_artifact_v2",
]
