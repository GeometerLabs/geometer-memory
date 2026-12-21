# Purpose: Phase 4b importer for existing RAG collections (pgvector / Chroma /
#          LanceDB / JSONL) into `opinion` / `observation` (`extracted_proposed`
#          tier 1) with mandatory provenance (`episode_sha256`, byte spans,
#          extractor ID).
# Architectural layer: python/geomem (geomem.ground.importers).
# Created: 2026-12-07.

"""RAG collection importer (`geomem.ground.importers.rag_collections`)."""

from __future__ import annotations

import datetime
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

from ..artifact_v2 import (
    CorpusArtifactWriterV2,
    Episode,
    LocalArtifactIO,
    Node,
    content_hash_v2,
    open_writer_v2,
    stable_id,
)
from ..models import _check_identifier


@dataclass(frozen=True)
class RagRecord:
    """Normalized record exported from pgvector, Chroma, LanceDB, or JSONL."""

    record_id: str
    text: str
    source_uri: str = ""
    memory_kind: str = "observation"  # "observation" | "opinion"
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: Optional[list[float]] = None


@dataclass(frozen=True)
class RagImportBatch:
    """Imported RAG batch at `extracted_proposed` (tier 1) with mandatory provenance."""

    group_id: str
    source_system: str
    extractor_id: str
    authority: str
    authority_tier: int
    memory_snapshot_id: str
    n_records: int
    ingest_payload: dict[str, Any]
    artifact_dir: Optional[str] = None


def _coerce_rag_record(raw: Union[RagRecord, Mapping[str, Any]], idx: int) -> RagRecord:
    if isinstance(raw, RagRecord):
        return raw
    # Support pgvector (`content`/`text`), Chroma (`document`), LanceDB (`text`/`chunk_text`)
    text = (
        raw.get("text")
        or raw.get("document")
        or raw.get("content")
        or raw.get("chunk_text")
        or ""
    )
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"RAG record at index {idx} is missing non-empty text/document content")
    rec_id = str(raw.get("id") or raw.get("record_id") or raw.get("chunk_id") or f"rag-{idx}")
    meta = dict(raw.get("metadata") or {})
    source_uri = str(raw.get("source_uri") or meta.get("source_uri") or meta.get("source") or f"rag://{rec_id}")
    memory_kind = str(raw.get("memory_kind") or meta.get("memory_kind") or "observation")
    if memory_kind not in ("observation", "opinion"):
        memory_kind = "observation"
    emb_raw = raw.get("embedding") or raw.get("vector")
    emb = [float(x) for x in emb_raw] if emb_raw is not None else None
    return RagRecord(
        record_id=rec_id,
        text=text,
        source_uri=source_uri,
        memory_kind=memory_kind,
        metadata=meta,
        embedding=emb,
    )


def load_rag_jsonl(path: Union[str, Path]) -> list[RagRecord]:
    """Load RAG records from a JSONL export file."""
    p = Path(path)
    out: list[RagRecord] = []
    for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        out.append(_coerce_rag_record(json.loads(line), idx))
    return out


def import_rag_collection(
    records_or_path: Union[str, Path, Iterable[Union[RagRecord, Mapping[str, Any]]]],
    *,
    group_id: str,
    source_system: str = "jsonl",
    extractor_id: str = "geomem-rag-importer-v1",
    corpus_id: str = "rag-import",
    output_dir: Optional[Union[str, Path]] = None,
    reference_time: Optional[datetime.datetime] = None,
    write_parquet: Optional[bool] = None,
) -> RagImportBatch:
    """Import RAG chunks into `opinion`/`observation` items at authority tier 1
    (`extracted_proposed`) with mandatory provenance (`episode_sha256`, exact
    UTF-8 byte spans, and `extractor_id`)."""
    _check_identifier(group_id, "group_id")
    if not extractor_id or not extractor_id.strip():
        raise ValueError("extractor_id is mandatory for RAG provenance")

    if isinstance(records_or_path, (str, Path)):
        records = load_rag_jsonl(records_or_path)
    else:
        records = [_coerce_rag_record(r, idx) for idx, r in enumerate(records_or_path)]

    records.sort(key=lambda r: (r.record_id, r.source_uri))

    ref_time = reference_time or datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    now = datetime.datetime.now(datetime.timezone.utc)

    if output_dir is not None:
        writer = open_writer_v2(output_dir, corpus_id, source=f"importer:rag:{source_system}")
    else:
        writer = CorpusArtifactWriterV2(
            LocalArtifactIO("."), corpus_id, source=f"importer:rag:{source_system}"
        )

    items: list[dict[str, Any]] = []
    for rec in records:
        text_bytes = rec.text.encode("utf-8")
        ep_sha = hashlib.sha256(text_bytes).hexdigest()
        byte_span = [0, len(text_bytes)]
        ep_id = stable_id("rag_ep", group_id, source_system, rec.record_id, ep_sha)
        node_id = stable_id("rag_obs", group_id, rec.memory_kind, rec.record_id, ep_sha)

        provenance = {
            "episode_id": ep_id,
            "episode_sha256": ep_sha,
            "byte_span": byte_span,
            "extractor_id": extractor_id,
            "source_system": source_system,
            "source_uri": rec.source_uri,
        }

        writer.add_episode(
            Episode(
                episode_id=ep_id,
                group_id=group_id,
                source_type="text",
                source_uri=rec.source_uri,
                source_version="1",
                content_hash=ep_sha,
                reference_time=ref_time,
                ingested_at=now,
                metadata_json=json.dumps(
                    {
                        **provenance,
                        "record_id": rec.record_id,
                        "authority": "extracted_proposed",
                        "authority_tier": 1,
                    },
                    sort_keys=True,
                ),
            )
        )
        writer.add_node(
            Node(
                node_id=node_id,
                external_uuid=rec.record_id,
                group_id=group_id,
                node_types=[rec.memory_kind.capitalize()],
                canonical_name=rec.record_id,
                aliases=[],
                summary=rec.text[:512],
                created_at=now,
                valid_from=None,
                valid_to=None,
                source_ids=[ep_id],
            )
        )
        items.append(
            {
                "item_id": node_id,
                "record_id": rec.record_id,
                "memory_kind": rec.memory_kind,
                "authority": "extracted_proposed",
                "authority_tier": 1,
                "status": "proposed",
                "text": rec.text,
                "provenance": provenance,
                "metadata": rec.metadata,
                "has_embedding": rec.embedding is not None,
            }
        )

    snapshot_id = writer.memory_snapshot_id()
    artifact_dir: Optional[str] = None
    if output_dir is not None:
        writer.commit(backend=f"rag-importer:{source_system}", write_parquet=write_parquet)
        artifact_dir = str(Path(output_dir) / corpus_id / "2")

    ingest_payload = {
        "schema_version": "v1/ingest",
        "group_id": group_id,
        "source_system": source_system,
        "extractor_id": extractor_id,
        "authority": "extracted_proposed",
        "authority_tier": 1,
        "memory_snapshot_id": snapshot_id,
        "items": items,
    }
    return RagImportBatch(
        group_id=group_id,
        source_system=source_system,
        extractor_id=extractor_id,
        authority="extracted_proposed",
        authority_tier=1,
        memory_snapshot_id=snapshot_id,
        n_records=len(items),
        ingest_payload=ingest_payload,
        artifact_dir=artifact_dir,
    )
