# Purpose: Project a promoted v2 hierarchy into a clean v1 single-parent tree
#          artifact layout while always returning the explicit ProjectionLossReport.
# Architectural layer: python/geomem (geomem.ground).
# Origin: Clean-room v1 single-parent tree projection for Geometer Memory.
# Date: 2026-12-07
# Changes:
#   - Removed all graphiti_core references and `geoingest.artifact` dependency.
#   - Implemented self-contained v1 artifact dataclasses (`Section`,
#     `DocumentRecord`, `V1Edge`, `ManifestV1`) written as deterministic JSONL
#     + `manifest.json` (plus optional Parquet when `pyarrow` is installed).

"""v1 single-parent tree projection (`geomem.ground.project_v1`)."""

from __future__ import annotations

import datetime
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Union

from . import promote
from .artifact_v2 import (
    HAS_PYARROW,
    CorpusArtifactReaderV2,
    LocalArtifactIO,
    content_hash_v2,
)
from .promote import ProjectionLossReport

VIEW_TYPE_TO_KIND = {
    "taxonomy": "taxonomy",
    "containment": "folder",
    "workflow": "folder",
    "dependency": "folder",
}


@dataclass(frozen=True)
class Section:
    id: str
    parent_id: Optional[str]
    heading_text: str
    depth: int
    char_start: int = 0
    char_end: int = 0
    page: int = 0
    confidence: float = 1.0


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    source_uri: str
    format: str
    content_hash: str
    parser_version: str
    ocr_confidence: float
    structure_confidence: float
    sections: list[Section]
    page_count: int = 0
    license: str = ""


@dataclass(frozen=True)
class V1Edge:
    parent_id: str
    child_id: str
    kind: str
    confidence: float


@dataclass(frozen=True)
class ManifestV1:
    corpus_id: str
    artifact_version: str
    schema_version: str
    source: str
    parser_version: str
    license: str
    n_docs: int
    n_edges: int
    content_hash_rollup: str
    created_at: str


def project_to_v1(
    reader: CorpusArtifactReaderV2,
    base_path: Union[str, Path],
    corpus_id: str,
    view_type: str = "containment",
    promotion_version: str = "geomem-v1-projection-0",
    write_parquet: Optional[bool] = None,
) -> tuple[ManifestV1, ProjectionLossReport]:
    """Read a v2 artifact's accepted relations, promote them into hierarchy
    views, and write a v1 single-parent artifact with explicit loss reporting."""
    if view_type not in VIEW_TYPE_TO_KIND:
        raise ValueError(
            f"unknown view_type {view_type!r}; must be one of {sorted(VIEW_TYPE_TO_KIND)}"
        )
    kind = VIEW_TYPE_TO_KIND[view_type]

    nodes = {row["node_id"]: row for row in reader.nodes_rows()}
    relations = reader.relations_rows()
    relation_confidence = {row["edge_id"]: row["confidence"] for row in relations}

    views, loss_report = promote.build_hierarchy_views(
        relations,
        view_type,
        promotion_version=promotion_version,
        memory_snapshot_id=reader.manifest().memory_snapshot_id,
    )

    referenced_node_ids = {v.parent_id for v in views} | {v.child_id for v in views}
    depth_by_node = {v.child_id: v.depth for v in views}
    primary_parent_by_child = {
        v.child_id: v.parent_id for v in views if v.is_primary_parent
    }

    sections = []
    for node_id in sorted(referenced_node_ids):
        node = nodes.get(node_id)
        heading = node["canonical_name"] if node is not None else node_id
        sections.append(
            Section(
                id=node_id,
                parent_id=primary_parent_by_child.get(node_id),
                heading_text=heading,
                depth=depth_by_node.get(node_id, 0),
            )
        )

    doc_id = f"geomem:{corpus_id}"
    doc = DocumentRecord(
        doc_id=doc_id,
        source_uri=f"geomem://{corpus_id}",
        format="geomem-v2-projection",
        content_hash=content_hash_v2(
            {"doc_id": doc_id, "node_ids": sorted(referenced_node_ids)}
        ),
        parser_version=promotion_version,
        ocr_confidence=1.0,
        structure_confidence=1.0,
        sections=sections,
        page_count=0,
    )

    edges = [
        V1Edge(
            parent_id=v.parent_id,
            child_id=v.child_id,
            kind=kind,
            confidence=float(relation_confidence.get(v.edge_id, 1.0)),
        )
        for v in views
        if v.is_primary_parent
    ]
    edges.sort(key=lambda e: (e.parent_id, e.child_id, e.kind))

    io = LocalArtifactIO(Path(base_path) / corpus_id / "1")
    io.write_jsonl("documents.jsonl", [asdict(doc)])
    io.write_jsonl("edges.jsonl", [asdict(e) for e in edges])

    emit_parquet = HAS_PYARROW if write_parquet is None else bool(write_parquet)
    if emit_parquet and HAS_PYARROW:
        import pyarrow as pa  # type: ignore[import-not-found]

        edge_schema = pa.schema(
            [
                pa.field("parent_id", pa.string()),
                pa.field("child_id", pa.string()),
                pa.field("kind", pa.string()),
                pa.field("confidence", pa.float32()),
            ]
        )
        if edges:
            tbl = pa.Table.from_pylist([asdict(e) for e in edges], schema=edge_schema)
        else:
            tbl = pa.table({f.name: pa.array([], type=f.type) for f in edge_schema})
        io.write_parquet("edges.parquet", tbl)

    manifest = ManifestV1(
        corpus_id=corpus_id,
        artifact_version="1",
        schema_version="1.0",
        source="geomem:v1-projection",
        parser_version=promotion_version,
        license=reader.manifest().license,
        n_docs=1,
        n_edges=len(edges),
        content_hash_rollup=content_hash_v2([doc.content_hash]),
        created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    io.write_text("manifest.json", json.dumps(asdict(manifest), indent=2))
    return manifest, loss_report
