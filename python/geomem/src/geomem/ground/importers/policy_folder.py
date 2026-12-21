# Purpose: Phase 4b policy folder importer — walks Markdown/TXT/HTML/DOCX/PDF
#          folders, computes SHA-256 digests, parses clean text via
#          `geomem.extract.parsers`, runs single-pass extraction, and emits
#          deterministic ingestion batches.
# Architectural layer: python/geomem (geomem.ground.importers).
# Created: 2026-12-07.

"""Policy folder importer (`geomem.ground.importers.policy_folder`)."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

from ...extract.parsers import ParsedDocument, parse_file
from ...extract.single_pass import (
    ExtractedEpisode,
    SinglePassExtractor,
    compute_episodes_snapshot_id,
    write_extracted_episodes_artifact_v2,
)
from ..models import _check_identifier

SUPPORTED_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".html", ".htm", ".docx", ".pdf"})


@dataclass(frozen=True)
class PolicyFolderDocument:
    """One parsed and extracted document from a policy folder."""

    relative_path: str
    format: str
    raw_sha256: str
    parsed: ParsedDocument
    extracted: ExtractedEpisode


@dataclass(frozen=True)
class PolicyFolderBatch:
    """Deterministic batch produced by walking a policy folder."""

    group_id: str
    root_folder: str
    memory_snapshot_id: str
    n_documents: int
    total_llm_calls: int
    documents: list[PolicyFolderDocument]
    ingest_payload: dict[str, Any]
    artifact_dir: Optional[str] = None


def import_policy_folder(
    folder_path: Union[str, Path],
    *,
    group_id: str,
    extractor: Optional[SinglePassExtractor] = None,
    recursive: bool = True,
    extensions: frozenset[str] = SUPPORTED_EXTENSIONS,
    corpus_id: str = "policy-folder-import",
    output_dir: Optional[Union[str, Path]] = None,
    reference_time: Optional[datetime.datetime] = None,
    write_parquet: Optional[bool] = None,
) -> PolicyFolderBatch:
    """Walk a policy folder in deterministic sorted order, compute raw SHA-256
    digests, parse clean text, run single-pass extraction, and emit a
    deterministic ingestion batch."""
    _check_identifier(group_id, "group_id")
    root = Path(folder_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"policy folder does not exist: {root}")

    ext_set = {e.lower() for e in extensions}
    if recursive:
        candidate_files = [
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in ext_set
        ]
    else:
        candidate_files = [
            p for p in root.iterdir() if p.is_file() and p.suffix.lower() in ext_set
        ]
    candidate_files.sort(key=lambda p: p.relative_to(root).as_posix())

    active_extractor = extractor or SinglePassExtractor()
    calls_before = active_extractor.total_llm_calls

    docs: list[PolicyFolderDocument] = []
    episodes: list[ExtractedEpisode] = []
    ingest_episodes: list[dict[str, Any]] = []

    for fpath in candidate_files:
        rel = fpath.relative_to(root).as_posix()
        parsed = parse_file(fpath, source_uri=f"file://{rel}")
        extracted = active_extractor.extract_episode(
            parsed.text,
            group_id=group_id,
            source_uri=parsed.source_uri,
        )
        docs.append(
            PolicyFolderDocument(
                relative_path=rel,
                format=parsed.format,
                raw_sha256=parsed.sha256,
                parsed=parsed,
                extracted=extracted,
            )
        )
        episodes.append(extracted)
        ingest_episodes.append(
            {
                "episode_id": extracted.episode_id,
                "relative_path": rel,
                "format": parsed.format,
                "raw_sha256": parsed.sha256,
                "episode_sha256": extracted.episode_sha256,
                "parser_name": parsed.parser_name,
                "extractor_id": extracted.extractor_id,
                "llm_calls_made": extracted.llm_calls_made,
                "headings": [
                    {"level": h.level, "text": h.text, "byte_offset": h.byte_offset}
                    for h in parsed.headings
                ],
                "n_entities": len(extracted.entities),
                "n_triples": len(extracted.triples),
                "triples": [
                    {
                        "subject": t.subject,
                        "subject_type": t.subject_type,
                        "predicate": t.predicate,
                        "object": t.obj,
                        "object_type": t.object_type,
                        "confidence": t.confidence,
                        "byte_span": [t.span.start, t.span.end],
                        "temporal_hint": t.temporal_hint,
                    }
                    for t in extracted.triples
                ],
                "temporal_hints": [
                    {
                        "text": th.text,
                        "kind": th.kind,
                        "normalized": th.normalized,
                        "byte_span": [th.span.start, th.span.end],
                    }
                    for th in extracted.temporal_hints
                ],
            }
        )

    artifact_dir: Optional[str] = None
    if output_dir is not None:
        manifest = write_extracted_episodes_artifact_v2(
            episodes,
            base_path=output_dir,
            corpus_id=corpus_id,
            reference_time=reference_time,
            write_parquet=write_parquet,
        )
        snapshot_id = manifest.memory_snapshot_id
        artifact_dir = str(Path(output_dir) / corpus_id / "2")
    else:
        snapshot_id = compute_episodes_snapshot_id(
            episodes,
            corpus_id=corpus_id,
            reference_time=reference_time,
        )

    total_calls = active_extractor.total_llm_calls - calls_before
    ingest_payload = {
        "schema_version": "v1/ingest",
        "group_id": group_id,
        "source": "importer:policy_folder",
        "memory_snapshot_id": snapshot_id,
        "n_documents": len(docs),
        "total_llm_calls": total_calls,
        "episodes": ingest_episodes,
    }
    return PolicyFolderBatch(
        group_id=group_id,
        root_folder=str(root),
        memory_snapshot_id=snapshot_id,
        n_documents=len(docs),
        total_llm_calls=total_calls,
        documents=docs,
        ingest_payload=ingest_payload,
        artifact_dir=artifact_dir,
    )
