# Purpose: Deterministic Artifact v2 writer/reader with wall-clock-independent
#          `memory_snapshot_id` / `graph_snapshot_id`, JSONL+manifest storage,
#          and optional Apache Parquet output via pyarrow.
# Architectural layer: python/geomem (geomem.ground).
# Origin: Clean-room Artifact v2 deterministic storage layout for Geometer Memory.
# Date: 2026-12-07
# Changes:
#   - Removed all graphiti_core references and replaced external `ArtifactIO`
#     dependency with local `LocalArtifactIO` supporting stdlib JSONL + manifest
#     and optional Parquet when `pyarrow` is installed.
#   - Added `memory_snapshot_id()` (with `graph_snapshot_id()` alias) and
#     renamed `graphiti_*` fields to clean engine-neutral names (`engine_version`,
#     `engine_commit`, `external_uuid`) with backward-compatible properties.

"""Artifact v2: deterministic memory corpus artifact layout.

A v2 artifact directory contains:

    <corpus_id>/2/
    ├── manifest.json             # corpus metadata + counts + snapshot id
    ├── episodes.jsonl            # episode provenance records (+ optional .parquet)
    ├── nodes.jsonl               # entity nodes (+ optional .parquet)
    ├── relations.jsonl           # typed edges (+ optional .parquet)
    ├── hierarchy_views.jsonl     # promoted parent/child projections (+ optional .parquet)
    └── memory_snapshot.json      # immutable snapshot identity + backend info

`memory_snapshot_id` (also exposed as `graph_snapshot_id`) is a SHA-256 content
hash over identity-bearing node, relation, and episode fields sorted by primary
key, strictly excluding wall-clock fields (`created_at`, `ingested_at`), so
repeated runs over the same input always yield the identical snapshot ID.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

try:
    import pyarrow as pa  # type: ignore[import-not-found]
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    HAS_PYARROW = True
except ImportError:  # pragma: no cover - exercised in stdlib-only envs
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]
    HAS_PYARROW = False

ARTIFACT_VERSION_V2 = "2"
ARTIFACT_SCHEMA_VERSION_V2 = "2.0"


# ── Canonical serialization + stable IDs ─────────────────────────────────────


def canonical_json(obj: Any) -> str:
    """Sorted-key, separator-normalized JSON for content hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def content_hash_v2(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def stable_id(*identity_parts: str) -> str:
    """Deterministic content-hash ID from ordered source-identity parts."""
    if not identity_parts:
        raise ValueError("stable_id requires at least one identity part")
    joined = "\x1f".join(identity_parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]


def _iso(dt: Optional[datetime.datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.isoformat()


def _parse_iso(val: Optional[str]) -> Optional[datetime.datetime]:
    if val is None or val == "":
        return None
    dt = datetime.datetime.fromisoformat(val)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt


# ── Optional Arrow schemas ───────────────────────────────────────────────────

if HAS_PYARROW:
    EPISODE_SCHEMA = pa.schema(
        [
            pa.field("episode_id", pa.string()),
            pa.field("group_id", pa.string()),
            pa.field("source_type", pa.string()),
            pa.field("source_uri", pa.string()),
            pa.field("source_version", pa.string()),
            pa.field("content_hash", pa.string()),
            pa.field("reference_time", pa.timestamp("us", tz="UTC")),
            pa.field("ingested_at", pa.timestamp("us", tz="UTC")),
            pa.field("metadata_json", pa.string()),
        ]
    )

    NODE_SCHEMA = pa.schema(
        [
            pa.field("node_id", pa.string()),
            pa.field("external_uuid", pa.string()),
            pa.field("group_id", pa.string()),
            pa.field("node_types", pa.list_(pa.string())),
            pa.field("canonical_name", pa.string()),
            pa.field("aliases", pa.list_(pa.string())),
            pa.field("summary", pa.string()),
            pa.field("created_at", pa.timestamp("us", tz="UTC")),
            pa.field("valid_from", pa.timestamp("us", tz="UTC")),
            pa.field("valid_to", pa.timestamp("us", tz="UTC")),
            pa.field("source_ids", pa.list_(pa.string())),
            pa.field("semantic_encoder_version", pa.string()),
        ]
    )

    RELATION_SCHEMA = pa.schema(
        [
            pa.field("edge_id", pa.string()),
            pa.field("source_node_id", pa.string()),
            pa.field("target_node_id", pa.string()),
            pa.field("relation_type", pa.string()),
            pa.field("authority", pa.string()),
            pa.field("status", pa.string()),
            pa.field("confidence", pa.float32()),
            pa.field("episode_ids", pa.list_(pa.string())),
            pa.field("valid_from", pa.timestamp("us", tz="UTC")),
            pa.field("valid_to", pa.timestamp("us", tz="UTC")),
            pa.field("extractor_version", pa.string()),
            pa.field("acceptance_reason", pa.string()),
            pa.field("attributes_json", pa.string()),
        ]
    )

    HIERARCHY_VIEW_SCHEMA = pa.schema(
        [
            pa.field("view_id", pa.string()),
            pa.field("view_type", pa.string()),
            pa.field("memory_snapshot_id", pa.string()),
            pa.field("parent_id", pa.string()),
            pa.field("child_id", pa.string()),
            pa.field("is_primary_parent", pa.bool_()),
            pa.field("edge_id", pa.string()),
            pa.field("depth", pa.int32()),
            pa.field("component_id", pa.string()),
            pa.field("promotion_version", pa.string()),
        ]
    )
else:  # pragma: no cover - stdlib-only envs
    EPISODE_SCHEMA = None
    NODE_SCHEMA = None
    RELATION_SCHEMA = None
    HIERARCHY_VIEW_SCHEMA = None


# ── Row dataclasses ──────────────────────────────────────────────────────────


@dataclass
class Episode:
    episode_id: str
    group_id: str
    source_type: str
    source_uri: str
    source_version: str
    content_hash: str
    reference_time: datetime.datetime
    ingested_at: datetime.datetime
    metadata_json: str = "{}"

    def to_json_row(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "group_id": self.group_id,
            "source_type": self.source_type,
            "source_uri": self.source_uri,
            "source_version": self.source_version,
            "content_hash": self.content_hash,
            "reference_time": _iso(self.reference_time),
            "ingested_at": _iso(self.ingested_at),
            "metadata_json": self.metadata_json,
        }


@dataclass
class Node:
    node_id: str
    external_uuid: str
    group_id: str
    node_types: list[str]
    canonical_name: str
    aliases: list[str]
    summary: str
    created_at: datetime.datetime
    valid_from: Optional[datetime.datetime]
    valid_to: Optional[datetime.datetime]
    source_ids: list[str]
    semantic_encoder_version: str = ""

    def to_json_row(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "external_uuid": self.external_uuid,
            "group_id": self.group_id,
            "node_types": list(self.node_types),
            "canonical_name": self.canonical_name,
            "aliases": list(self.aliases),
            "summary": self.summary,
            "created_at": _iso(self.created_at),
            "valid_from": _iso(self.valid_from),
            "valid_to": _iso(self.valid_to),
            "source_ids": list(self.source_ids),
            "semantic_encoder_version": self.semantic_encoder_version,
        }


@dataclass
class Relation:
    edge_id: str
    source_node_id: str
    target_node_id: str
    relation_type: str
    authority: str
    status: str
    confidence: float
    episode_ids: list[str]
    valid_from: Optional[datetime.datetime]
    valid_to: Optional[datetime.datetime]
    extractor_version: str = ""
    acceptance_reason: str = ""
    attributes_json: str = "{}"

    def to_json_row(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_node_id": self.source_node_id,
            "target_node_id": self.target_node_id,
            "relation_type": self.relation_type,
            "authority": self.authority,
            "status": self.status,
            "confidence": float(self.confidence),
            "episode_ids": list(self.episode_ids),
            "valid_from": _iso(self.valid_from),
            "valid_to": _iso(self.valid_to),
            "extractor_version": self.extractor_version,
            "acceptance_reason": self.acceptance_reason,
            "attributes_json": self.attributes_json,
        }


@dataclass
class HierarchyView:
    view_id: str
    view_type: str
    memory_snapshot_id: str
    parent_id: str
    child_id: str
    is_primary_parent: bool
    edge_id: str
    depth: int
    component_id: str
    promotion_version: str

    @property
    def graph_snapshot_id(self) -> str:
        return self.memory_snapshot_id

    def to_json_row(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "view_type": self.view_type,
            "memory_snapshot_id": self.memory_snapshot_id,
            "parent_id": self.parent_id,
            "child_id": self.child_id,
            "is_primary_parent": self.is_primary_parent,
            "edge_id": self.edge_id,
            "depth": self.depth,
            "component_id": self.component_id,
            "promotion_version": self.promotion_version,
        }


@dataclass
class MemorySnapshotInfo:
    memory_snapshot_id: str
    group_ids: list[str]
    engine_version: str
    engine_commit: str
    backend: str
    backend_schema_version: str
    created_at: str

    @property
    def graph_snapshot_id(self) -> str:
        return self.memory_snapshot_id


GraphSnapshotInfo = MemorySnapshotInfo


@dataclass
class ManifestV2:
    corpus_id: str
    artifact_version: str
    schema_version: str
    source: str
    license: str
    n_episodes: int
    n_nodes: int
    n_relations: int
    n_hierarchy_views: int
    n_structural_coordinates: int
    group_ids: list[str]
    engine_version: str
    engine_commit: str
    backend: str
    memory_snapshot_id: str
    created_at: str

    @property
    def graph_snapshot_id(self) -> str:
        return self.memory_snapshot_id


# ── Local Artifact IO ────────────────────────────────────────────────────────


class LocalArtifactIO:
    """Minimal local filesystem artifact IO supporting JSON, JSONL, and optional Parquet."""

    def __init__(self, root: Union[str, Path]):
        self.root = Path(root)

    def path(self, name: str) -> Path:
        return self.root / name

    def exists(self, name: str) -> bool:
        return self.path(name).is_file()

    def write_text(self, name: str, content: str) -> None:
        target = self.path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def read_text(self, name: str) -> str:
        return self.path(name).read_text(encoding="utf-8")

    def write_jsonl(self, name: str, rows: list[dict[str, Any]]) -> None:
        lines = [json.dumps(r, sort_keys=True, separators=(",", ":")) for r in rows]
        self.write_text(name, ("\n".join(lines) + "\n") if lines else "")

    def read_jsonl(self, name: str) -> list[dict[str, Any]]:
        text = self.read_text(name)
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def write_parquet(self, name: str, table: Any) -> None:
        if not HAS_PYARROW:  # pragma: no cover
            raise RuntimeError("pyarrow is required to write Parquet artifacts")
        target = self.path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target)

    def read_parquet(self, name: str) -> Any:
        if not HAS_PYARROW:  # pragma: no cover
            raise RuntimeError("pyarrow is required to read Parquet artifacts")
        return pq.read_table(self.path(name))


# ── Writer ───────────────────────────────────────────────────────────────────


class CorpusArtifactWriterV2:
    """Accumulate episodes, nodes, relations, and hierarchy views; commit() writes
    the v2 artifact and computes the idempotent `memory_snapshot_id`."""

    def __init__(self, io: LocalArtifactIO, corpus_id: str, source: str, license: str = ""):
        self._io = io
        self._corpus_id = corpus_id
        self._source = source
        self._license = license

        self._episodes: list[Episode] = []
        self._nodes: list[Node] = []
        self._relations: list[Relation] = []
        self._hierarchy_views: list[HierarchyView] = []

        self._seen_episode_ids: set[str] = set()
        self._seen_node_ids: set[str] = set()
        self._seen_edge_ids: set[str] = set()

    def add_episode(self, episode: Episode) -> bool:
        """Returns False if this episode_id was already added."""
        if episode.episode_id in self._seen_episode_ids:
            return False
        self._seen_episode_ids.add(episode.episode_id)
        self._episodes.append(episode)
        return True

    def add_node(self, node: Node) -> bool:
        """Returns False if this node_id was already added."""
        if node.node_id in self._seen_node_ids:
            return False
        self._seen_node_ids.add(node.node_id)
        self._nodes.append(node)
        return True

    def add_relation(self, relation: Relation) -> bool:
        """Returns False if this edge_id was already added."""
        if relation.edge_id in self._seen_edge_ids:
            return False
        self._seen_edge_ids.add(relation.edge_id)
        self._relations.append(relation)
        return True

    def add_hierarchy_view(self, view: HierarchyView) -> None:
        self._hierarchy_views.append(view)

    def memory_snapshot_id(self) -> str:
        """Content hash over identity-bearing node/relation/episode fields,
        sorted by primary key, excluding wall-clock fields (`created_at`,
        `ingested_at`) so reruns of the same input are strictly idempotent."""
        node_rows = sorted(
            (
                {
                    "node_id": n.node_id,
                    "external_uuid": n.external_uuid,
                    "group_id": n.group_id,
                    "node_types": sorted(n.node_types),
                    "canonical_name": n.canonical_name,
                    "aliases": sorted(n.aliases),
                    "summary": n.summary,
                    "valid_from": _iso(n.valid_from),
                    "valid_to": _iso(n.valid_to),
                    "source_ids": sorted(n.source_ids),
                    "semantic_encoder_version": n.semantic_encoder_version,
                }
                for n in self._nodes
            ),
            key=lambda r: r["node_id"],
        )
        relation_rows = sorted(
            (
                {
                    "edge_id": r.edge_id,
                    "source_node_id": r.source_node_id,
                    "target_node_id": r.target_node_id,
                    "relation_type": r.relation_type,
                    "authority": r.authority,
                    "status": r.status,
                    "confidence": float(r.confidence),
                    "episode_ids": sorted(r.episode_ids),
                    "valid_from": _iso(r.valid_from),
                    "valid_to": _iso(r.valid_to),
                    "extractor_version": r.extractor_version,
                    "acceptance_reason": r.acceptance_reason,
                    "attributes_json": r.attributes_json,
                }
                for r in self._relations
            ),
            key=lambda r: r["edge_id"],
        )
        episode_rows = sorted(
            (
                {
                    "episode_id": e.episode_id,
                    "group_id": e.group_id,
                    "source_type": e.source_type,
                    "source_uri": e.source_uri,
                    "source_version": e.source_version,
                    "content_hash": e.content_hash,
                    "reference_time": _iso(e.reference_time),
                    "metadata_json": e.metadata_json,
                }
                for e in self._episodes
            ),
            key=lambda r: r["episode_id"],
        )
        return content_hash_v2(
            {
                "nodes": node_rows,
                "relations": relation_rows,
                "episodes": episode_rows,
            }
        )

    def graph_snapshot_id(self) -> str:
        """Backward-compatible alias for `memory_snapshot_id()`."""
        return self.memory_snapshot_id()

    def commit(
        self,
        *,
        engine_version: str = "geomem-0.1.0",
        engine_commit: str = "dev",
        backend: str = "geomem-local",
        backend_schema_version: str = "2.0",
        write_parquet: Optional[bool] = None,
    ) -> ManifestV2:
        snapshot_id = self.memory_snapshot_id()
        group_ids = sorted(
            {n.group_id for n in self._nodes} | {e.group_id for e in self._episodes}
        )

        # Always write deterministic JSONL files (zero external dependency).
        self._io.write_jsonl(
            "episodes.jsonl",
            [e.to_json_row() for e in sorted(self._episodes, key=lambda x: x.episode_id)],
        )
        self._io.write_jsonl(
            "nodes.jsonl",
            [n.to_json_row() for n in sorted(self._nodes, key=lambda x: x.node_id)],
        )
        self._io.write_jsonl(
            "relations.jsonl",
            [r.to_json_row() for r in sorted(self._relations, key=lambda x: x.edge_id)],
        )
        self._io.write_jsonl(
            "hierarchy_views.jsonl",
            [v.to_json_row() for v in sorted(self._hierarchy_views, key=lambda x: x.view_id)],
        )

        # Optionally emit Parquet alongside JSONL when pyarrow is available.
        emit_parquet = HAS_PYARROW if write_parquet is None else bool(write_parquet)
        if emit_parquet:
            if not HAS_PYARROW:
                raise RuntimeError("pyarrow is required when write_parquet=True")

            def _table(rows: list[Any], schema: Any) -> Any:
                if not rows:
                    return pa.table({f.name: pa.array([], type=f.type) for f in schema})
                return pa.Table.from_pylist([asdict(r) for r in rows], schema=schema)

            self._io.write_parquet("episodes.parquet", _table(self._episodes, EPISODE_SCHEMA))
            self._io.write_parquet("nodes.parquet", _table(self._nodes, NODE_SCHEMA))
            self._io.write_parquet("relations.parquet", _table(self._relations, RELATION_SCHEMA))
            self._io.write_parquet(
                "hierarchy_views.parquet",
                _table(self._hierarchy_views, HIERARCHY_VIEW_SCHEMA),
            )

        created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        snapshot = MemorySnapshotInfo(
            memory_snapshot_id=snapshot_id,
            group_ids=group_ids,
            engine_version=engine_version,
            engine_commit=engine_commit,
            backend=backend,
            backend_schema_version=backend_schema_version,
            created_at=created_at,
        )
        self._io.write_text("memory_snapshot.json", json.dumps(asdict(snapshot), indent=2))

        manifest = ManifestV2(
            corpus_id=self._corpus_id,
            artifact_version=ARTIFACT_VERSION_V2,
            schema_version=ARTIFACT_SCHEMA_VERSION_V2,
            source=self._source,
            license=self._license,
            n_episodes=len(self._episodes),
            n_nodes=len(self._nodes),
            n_relations=len(self._relations),
            n_hierarchy_views=len(self._hierarchy_views),
            n_structural_coordinates=0,
            group_ids=group_ids,
            engine_version=engine_version,
            engine_commit=engine_commit,
            backend=backend,
            memory_snapshot_id=snapshot_id,
            created_at=created_at,
        )
        self._io.write_text("manifest.json", json.dumps(asdict(manifest), indent=2))
        return manifest


# ── Reader ───────────────────────────────────────────────────────────────────


class CorpusArtifactReaderV2:
    """Read a committed v2 corpus artifact (JSONL primary, Parquet optional)."""

    def __init__(self, io: LocalArtifactIO):
        self._io = io
        self._manifest: Optional[ManifestV2] = None

    def manifest(self) -> ManifestV2:
        if self._manifest is None:
            d = json.loads(self._io.read_text("manifest.json"))
            self._manifest = ManifestV2(**d)
        return self._manifest

    def memory_snapshot(self) -> MemorySnapshotInfo:
        d = json.loads(self._io.read_text("memory_snapshot.json"))
        return MemorySnapshotInfo(**d)

    def graph_snapshot(self) -> MemorySnapshotInfo:
        return self.memory_snapshot()

    def episodes_rows(self) -> list[dict[str, Any]]:
        if self._io.exists("episodes.jsonl"):
            return self._io.read_jsonl("episodes.jsonl")
        return self._io.read_parquet("episodes.parquet").to_pylist()

    def nodes_rows(self) -> list[dict[str, Any]]:
        if self._io.exists("nodes.jsonl"):
            return self._io.read_jsonl("nodes.jsonl")
        return self._io.read_parquet("nodes.parquet").to_pylist()

    def relations_rows(self) -> list[dict[str, Any]]:
        if self._io.exists("relations.jsonl"):
            return self._io.read_jsonl("relations.jsonl")
        return self._io.read_parquet("relations.parquet").to_pylist()

    def hierarchy_views_rows(self) -> list[dict[str, Any]]:
        if self._io.exists("hierarchy_views.jsonl"):
            return self._io.read_jsonl("hierarchy_views.jsonl")
        return self._io.read_parquet("hierarchy_views.parquet").to_pylist()

    def episodes_parquet(self) -> Any:
        return self._io.read_parquet("episodes.parquet")

    def nodes_parquet(self) -> Any:
        return self._io.read_parquet("nodes.parquet")

    def relations_parquet(self) -> Any:
        return self._io.read_parquet("relations.parquet")

    def hierarchy_views_parquet(self) -> Any:
        return self._io.read_parquet("hierarchy_views.parquet")

    def has_parquet(self) -> bool:
        return self._io.exists("nodes.parquet") and self._io.exists("relations.parquet")


def open_writer_v2(
    base_path: Union[str, Path],
    corpus_id: str,
    source: str,
    license: str = "",
) -> CorpusArtifactWriterV2:
    uri = Path(base_path) / corpus_id / ARTIFACT_VERSION_V2
    return CorpusArtifactWriterV2(LocalArtifactIO(uri), corpus_id, source, license)


def open_reader_v2(
    base_path: Union[str, Path],
    corpus_id: str,
    version: str = ARTIFACT_VERSION_V2,
) -> CorpusArtifactReaderV2:
    uri = Path(base_path) / corpus_id / version
    return CorpusArtifactReaderV2(LocalArtifactIO(uri))
