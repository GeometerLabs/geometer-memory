# Purpose: Phase 4b SQL table-to-`world` (supplied authority tier 4) idempotent
#          sync exporter supporting DB-API 2.0 connections (Postgres/MySQL/SQLite)
#          and SQLite paths, emitting deterministic artifact_v2 and /v1/ingest payloads.
# Architectural layer: python/geomem (geomem.ground.importers).
# Created: 2026-12-07.

"""SQL table-to-`world` (`supplied`, authority tier 4) idempotent sync exporter."""

from __future__ import annotations

import datetime
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from ..artifact_v2 import (
    CorpusArtifactWriterV2,
    Episode,
    LocalArtifactIO,
    Node,
    Relation,
    content_hash_v2,
    open_writer_v2,
    stable_id,
)
from ..models import IdentifierValidationError, _check_identifier

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _check_sql_ident(name: str, kind: str) -> str:
    if not _SQL_IDENT_RE.match(name):
        raise IdentifierValidationError(f"unsafe SQL {kind} identifier: {name!r}")
    return name


def _parse_optional_dt(val: Any) -> Optional[datetime.datetime]:
    if val is None or val == "":
        return None
    if isinstance(val, datetime.datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=datetime.timezone.utc)
    if isinstance(val, datetime.date):
        return datetime.datetime(val.year, val.month, val.day, tzinfo=datetime.timezone.utc)
    dt = datetime.datetime.fromisoformat(str(val))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=datetime.timezone.utc)


@dataclass(frozen=True)
class SqlTableMapping:
    """Declarative mapping from a client SQL table into Geometer Memory `world` facts."""

    table: str
    entity_id_col: str
    label_col: str
    group_id: str
    node_type: str = "Entity"
    parent_col: Optional[str] = None
    relation_type: str = "PART_OF"
    valid_from_col: Optional[str] = None
    valid_to_col: Optional[str] = None
    extra_attr_cols: tuple[str, ...] = ()
    source_uri: str = ""
    corpus_id: str = "sql-world-sync"


@dataclass(frozen=True)
class WorldSyncBatch:
    """Deterministic `world` (`supplied` tier 4) export payload + snapshot identity."""

    group_id: str
    table: str
    memory_snapshot_id: str
    authority: str
    authority_tier: int
    n_entities: int
    n_relations: int
    ingest_payload: dict[str, Any]
    artifact_dir: Optional[str] = None


def export_sql_table_to_world(
    conn_or_sqlite_path: Union[str, Path, Any],
    mapping: SqlTableMapping,
    *,
    output_dir: Optional[Union[str, Path]] = None,
    reference_time: Optional[datetime.datetime] = None,
    write_parquet: Optional[bool] = None,
) -> WorldSyncBatch:
    """Read a client SQL table via DB-API 2.0 (or SQLite file path) and emit a
    deterministic, idempotent `world` (`supplied`, tier 4) sync batch."""
    _check_identifier(mapping.group_id, "group_id")
    _check_identifier(mapping.node_type, "node_type")
    _check_identifier(mapping.relation_type, "relation_type")
    table = _check_sql_ident(mapping.table, "table")

    cols: list[str] = [
        _check_sql_ident(mapping.entity_id_col, "entity_id_col"),
        _check_sql_ident(mapping.label_col, "label_col"),
    ]
    if mapping.parent_col:
        cols.append(_check_sql_ident(mapping.parent_col, "parent_col"))
    if mapping.valid_from_col:
        cols.append(_check_sql_ident(mapping.valid_from_col, "valid_from_col"))
    if mapping.valid_to_col:
        cols.append(_check_sql_ident(mapping.valid_to_col, "valid_to_col"))
    for extra in mapping.extra_attr_cols:
        col = _check_sql_ident(extra, "extra_attr_col")
        if col not in cols:
            cols.append(col)

    select_sql = f"SELECT {', '.join(cols)} FROM {table} ORDER BY {cols[0]} ASC"

    close_conn = False
    if isinstance(conn_or_sqlite_path, (str, Path)):
        conn = sqlite3.connect(str(conn_or_sqlite_path))
        close_conn = True
    else:
        conn = conn_or_sqlite_path

    try:
        cur = conn.cursor()
        cur.execute(select_sql)
        raw_rows = cur.fetchall()
    finally:
        if close_conn:
            conn.close()

    rows = [dict(zip(cols, r)) for r in raw_rows]
    rows.sort(key=lambda r: str(r[mapping.entity_id_col]))

    source_uri = mapping.source_uri or f"sql://{table}"
    ref_time = reference_time or datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    now = datetime.datetime.now(datetime.timezone.utc)

    table_digest = content_hash_v2(
        {
            "table": table,
            "group_id": mapping.group_id,
            "rows": [
                {k: (None if v is None else str(v)) for k, v in row.items()}
                for row in rows
            ],
        }
    )
    episode_id = stable_id("sql_sync", mapping.group_id, table, table_digest)

    if output_dir is not None:
        writer = open_writer_v2(
            output_dir, mapping.corpus_id, source=f"importer:sql:{table}"
        )
    else:
        writer = CorpusArtifactWriterV2(
            LocalArtifactIO("."), mapping.corpus_id, source=f"importer:sql:{table}"
        )

    writer.add_episode(
        Episode(
            episode_id=episode_id,
            group_id=mapping.group_id,
            source_type="supplied",
            source_uri=source_uri,
            source_version="1",
            content_hash=table_digest,
            reference_time=ref_time,
            ingested_at=now,
            metadata_json=json.dumps(
                {"table": table, "authority": "supplied", "authority_tier": 4},
                sort_keys=True,
            ),
        )
    )

    node_id_by_ext: dict[str, str] = {}
    ingest_entities: list[dict[str, Any]] = []
    ingest_facts: list[dict[str, Any]] = []

    for row in rows:
        ext_id = str(row[mapping.entity_id_col])
        label = str(row[mapping.label_col])
        vf = _parse_optional_dt(row.get(mapping.valid_from_col)) if mapping.valid_from_col else None
        vt = _parse_optional_dt(row.get(mapping.valid_to_col)) if mapping.valid_to_col else None
        nid = stable_id("world", mapping.group_id, mapping.node_type, ext_id)
        node_id_by_ext[ext_id] = nid

        extra_attrs = {
            c: row[c] for c in mapping.extra_attr_cols if c in row and row[c] is not None
        }
        writer.add_node(
            Node(
                node_id=nid,
                external_uuid=ext_id,
                group_id=mapping.group_id,
                node_types=[mapping.node_type],
                canonical_name=label,
                aliases=[ext_id] if ext_id != label else [],
                summary="",
                created_at=now,
                valid_from=vf,
                valid_to=vt,
                source_ids=[episode_id],
            )
        )
        ingest_entities.append(
            {
                "node_id": nid,
                "external_id": ext_id,
                "canonical_name": label,
                "node_type": mapping.node_type,
                "attributes": extra_attrs,
            }
        )

    for row in rows:
        if not mapping.parent_col:
            continue
        parent_ext = row.get(mapping.parent_col)
        if parent_ext is None or str(parent_ext) == "":
            continue
        child_ext = str(row[mapping.entity_id_col])
        parent_key = str(parent_ext)
        if parent_key not in node_id_by_ext:
            continue
        src_id = node_id_by_ext[child_ext]
        dst_id = node_id_by_ext[parent_key]
        if src_id == dst_id:
            continue
        vf = _parse_optional_dt(row.get(mapping.valid_from_col)) if mapping.valid_from_col else None
        vt = _parse_optional_dt(row.get(mapping.valid_to_col)) if mapping.valid_to_col else None
        edge_id = stable_id("edge", mapping.group_id, src_id, mapping.relation_type, dst_id)
        writer.add_relation(
            Relation(
                edge_id=edge_id,
                source_node_id=src_id,
                target_node_id=dst_id,
                relation_type=mapping.relation_type,
                authority="supplied",
                status="accepted",
                confidence=1.0,
                episode_ids=[episode_id],
                valid_from=vf,
                valid_to=vt,
                extractor_version="sql-table-sync-v1",
                acceptance_reason="supplied_world_tier4",
                attributes_json=json.dumps(
                    {"supplied_primary_parent": True, "authority_tier": 4},
                    sort_keys=True,
                ),
            )
        )
        ingest_facts.append(
            {
                "edge_id": edge_id,
                "subject": src_id,
                "predicate": mapping.relation_type,
                "object": dst_id,
                "memory_kind": "world",
                "authority": "supplied",
                "authority_tier": 4,
                "confidence": 1.0,
                "valid_from": vf.isoformat() if vf else None,
                "valid_to": vt.isoformat() if vt else None,
                "episode_id": episode_id,
            }
        )

    snapshot_id = writer.memory_snapshot_id()
    artifact_dir: Optional[str] = None
    if output_dir is not None:
        writer.commit(
            backend="sql-table-importer",
            write_parquet=write_parquet,
        )
        artifact_dir = str(Path(output_dir) / mapping.corpus_id / "2")

    ingest_payload = {
        "schema_version": "v1/ingest",
        "group_id": mapping.group_id,
        "memory_kind": "world",
        "authority": "supplied",
        "authority_tier": 4,
        "episode_id": episode_id,
        "episode_sha256": table_digest,
        "source_uri": source_uri,
        "memory_snapshot_id": snapshot_id,
        "entities": ingest_entities,
        "facts": ingest_facts,
    }
    return WorldSyncBatch(
        group_id=mapping.group_id,
        table=table,
        memory_snapshot_id=snapshot_id,
        authority="supplied",
        authority_tier=4,
        n_entities=len(ingest_entities),
        n_relations=len(ingest_facts),
        ingest_payload=ingest_payload,
        artifact_dir=artifact_dir,
    )
