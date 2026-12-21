# Purpose: No-code SaaS and document folder-tree connectors for Geometer Memory:
#          (1) `FolderTreeConnector` mapping Google Drive, SharePoint, Notion, and Confluence
#              folder hierarchies (local export directory or JSON metadata payload) directly into
#              ETC `taxonomy_nodes` + `world` (`supplied`, tier 4) policy documents with SHA-256
#              provenance and exact UTF-8 byte spans;
#          (2) `SaasRecordConnector` mapping Shopify, Zendesk, and HubSpot JSON payloads into
#              deterministic `world` (`supplied`, tier 4) facts, episodes, and associative links
#              with mandatory `subject_id` tagging on customer records and PII warnings when PII
#              fields appear without a `subject_id`.
# Architectural layer: python/geomem (geomem.ground.importers; permissive stdlib-only connectors).

"""No-code SaaS & folder-tree connectors (`geomem.ground.importers.saas_connectors`)."""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from ...etc.compiler import TaxonomyNodeInput, TaxonomySkeleton
from ...extract.parsers import parse_file
from ..artifact_v2 import (
    CorpusArtifactWriterV2,
    Episode,
    LocalArtifactIO,
    Node,
    Relation,
    canonical_json,
    content_hash_v2,
    open_writer_v2,
    stable_id,
)
from ..models import _check_identifier

SUPPORTED_FOLDER_PROVIDERS = frozenset(
    {"google_drive", "sharepoint", "notion", "confluence", "local_folder"}
)
SUPPORTED_SAAS_PROVIDERS = frozenset({"shopify", "zendesk", "hubspot"})

FOLDER_DOC_EXTENSIONS = frozenset(
    {".md", ".markdown", ".txt", ".html", ".htm", ".docx", ".json", ".csv"}
)

PII_FIELD_NAMES = frozenset(
    {
        "email",
        "email_address",
        "phone",
        "phone_number",
        "mobile",
        "mobile_phone",
        "ssn",
        "social_security_number",
        "tax_id",
        "pan",
        "aadhaar",
        "passport_number",
        "national_id",
        "address",
        "street_address",
        "billing_address",
        "shipping_address",
        "home_address",
        "date_of_birth",
        "dob",
        "full_name",
        "first_name",
        "last_name",
        "customer_name",
        "requester_name",
        "contact_name",
        "ip_address",
        "credit_card",
        "bank_account",
    }
)

_EMAIL_VALUE_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_HEADING_MD_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _slug(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._:/-]+", "_", raw.strip())
    return cleaned.strip("_") or "unnamed"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_optional_dt(val: Any) -> Optional[datetime.datetime]:
    if val is None or val == "":
        return None
    if isinstance(val, datetime.datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=datetime.timezone.utc)
    if isinstance(val, datetime.date):
        return datetime.datetime(val.year, val.month, val.day, tzinfo=datetime.timezone.utc)
    raw = str(val).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(raw)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        return None


def _compute_section_spans(text: str) -> tuple[dict[str, Any], ...]:
    """Compute exact UTF-8 byte spans for Markdown headings/sections (or whole body if none)."""
    text_bytes = text.encode("utf-8")
    if not text_bytes:
        return ()

    headings: list[tuple[int, int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        m = _HEADING_MD_RE.match(line.rstrip("\r\n"))
        if m:
            headings.append((offset, len(m.group(1)), m.group(2).strip()))
        offset += len(line.encode("utf-8"))

    if not headings:
        return (
            {
                "heading": "document",
                "level": 0,
                "start": 0,
                "end": len(text_bytes),
            },
        )

    spans: list[dict[str, Any]] = []
    for idx, (start, level, title) in enumerate(headings):
        end = headings[idx + 1][0] if idx + 1 < len(headings) else len(text_bytes)
        spans.append(
            {
                "heading": title,
                "level": level,
                "start": start,
                "end": end,
            }
        )
    return tuple(spans)


def _detect_pii_fields(record: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Recursively detect PII field names (and embedded email addresses) inside a JSON record."""
    found: set[str] = set()
    for key, value in record.items():
        if value is None or value == "":
            continue
        key_str = str(key)
        key_norm = key_str.strip().lower()
        dotted = f"{prefix}.{key_str}" if prefix else key_str

        if key_norm in PII_FIELD_NAMES:
            found.add(dotted)
        elif isinstance(value, Mapping):
            found.update(_detect_pii_fields(value, prefix=dotted))
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                if isinstance(item, Mapping):
                    found.update(_detect_pii_fields(item, prefix=f"{dotted}[{idx}]"))
                elif isinstance(item, str) and _EMAIL_VALUE_RE.search(item):
                    found.add(dotted)
        elif isinstance(value, str) and _EMAIL_VALUE_RE.search(value):
            found.add(dotted)

    return sorted(found)


# ---------------------------------------------------------------------------
# 1. FolderTreeConnector (Google Drive / SharePoint / Notion / Confluence)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FolderPolicyDocument:
    """One `world` (`supplied`, tier 4) policy document anchored to an ETC folder branch."""

    document_id: str
    title: str
    relative_path: str
    source_uri: str
    branch_node_uuid: str
    branch_prefix_hex: str
    content_sha256: str
    byte_span: tuple[int, int]
    section_spans: tuple[dict[str, Any], ...]
    format: str
    content_text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FolderTreeSyncBatch:
    """Deterministic ETC taxonomy + `world` (`supplied`) document batch from a folder tree."""

    group_id: str
    provider: str
    memory_snapshot_id: str
    taxonomy_snapshot_id: str
    authority: str
    authority_tier: int
    taxonomy_nodes: list[TaxonomyNodeInput]
    compiled_skeleton: TaxonomySkeleton
    documents: list[FolderPolicyDocument]
    ingest_payload: dict[str, Any]
    artifact_dir: Optional[str] = None


@dataclass
class _RawDocSpec:
    doc_key: str
    title: str
    relative_path: str
    source_uri: str
    branch_node_uuid: str
    fmt: str
    content_text: str
    content_sha256: str
    metadata: dict[str, Any]


class FolderTreeConnector:
    """Maps Google Drive, SharePoint, Notion, or Confluence folder hierarchies
    (from a local export directory OR JSON metadata payload) directly into ETC
    `taxonomy_nodes` and `world` (`supplied`, authority tier 4) policy documents
    with SHA-256 provenance and exact UTF-8 byte spans."""

    def __init__(
        self,
        provider: str = "google_drive",
        *,
        root_label: Optional[str] = None,
        extensions: frozenset[str] = FOLDER_DOC_EXTENSIONS,
    ) -> None:
        prov = provider.strip().lower()
        if prov not in SUPPORTED_FOLDER_PROVIDERS:
            raise ValueError(
                f"unsupported folder provider {provider!r}; expected one of {sorted(SUPPORTED_FOLDER_PROVIDERS)}"
            )
        self.provider = prov
        self.root_label = root_label
        self.extensions = frozenset(e.lower() for e in extensions)

    def sync(
        self,
        source: Union[str, Path, Mapping[str, Any], Sequence[Mapping[str, Any]]],
        *,
        group_id: str,
        corpus_id: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        reference_time: Optional[datetime.datetime] = None,
        write_parquet: Optional[bool] = None,
    ) -> FolderTreeSyncBatch:
        """Sync either a local export directory or a JSON metadata payload."""
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.is_dir():
                return self.sync_directory(
                    path,
                    group_id=group_id,
                    corpus_id=corpus_id,
                    output_dir=output_dir,
                    reference_time=reference_time,
                    write_parquet=write_parquet,
                )
            if path.is_file():
                payload = json.loads(path.read_text(encoding="utf-8"))
                return self.sync_payload(
                    payload,
                    group_id=group_id,
                    corpus_id=corpus_id,
                    output_dir=output_dir,
                    reference_time=reference_time,
                    write_parquet=write_parquet,
                )
            raise FileNotFoundError(f"folder connector source does not exist: {path}")

        return self.sync_payload(
            source,
            group_id=group_id,
            corpus_id=corpus_id,
            output_dir=output_dir,
            reference_time=reference_time,
            write_parquet=write_parquet,
        )

    def sync_directory(
        self,
        folder_path: Union[str, Path],
        *,
        group_id: str,
        corpus_id: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        reference_time: Optional[datetime.datetime] = None,
        write_parquet: Optional[bool] = None,
    ) -> FolderTreeSyncBatch:
        """Walk a local export directory (Google Drive / SharePoint / Notion / Confluence export)
        and map folders to ETC `taxonomy_nodes` and files to `world` (`supplied`) documents."""
        _check_identifier(group_id, "group_id")
        root = Path(folder_path).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"folder does not exist: {root}")

        root_uuid = f"{self.provider}:root"
        root_label = self.root_label or root.name or self.provider
        node_inputs: dict[str, TaxonomyNodeInput] = {
            root_uuid: TaxonomyNodeInput(
                node_uuid=root_uuid,
                label=root_label,
                parent_uuid=None,
                rules={"provider": self.provider, "relative_path": "/"},
            )
        }

        all_dirs = sorted(
            (p for p in root.rglob("*") if p.is_dir() and not p.name.startswith(".")),
            key=lambda p: p.relative_to(root).as_posix(),
        )
        for dpath in all_dirs:
            rel = dpath.relative_to(root).as_posix()
            parent_rel = dpath.parent.relative_to(root).as_posix()
            parent_uuid = root_uuid if parent_rel == "." else f"{self.provider}:{parent_rel}"
            node_uuid = f"{self.provider}:{rel}"
            rules: dict[str, Any] = {"provider": self.provider, "relative_path": rel}
            rules_file = dpath / "_rules.json"
            if rules_file.is_file():
                extra_rules = json.loads(rules_file.read_text(encoding="utf-8"))
                if isinstance(extra_rules, dict):
                    rules.update(extra_rules)
            node_inputs[node_uuid] = TaxonomyNodeInput(
                node_uuid=node_uuid,
                label=dpath.name,
                parent_uuid=parent_uuid,
                rules=rules,
            )

        all_files = sorted(
            (
                p
                for p in root.rglob("*")
                if p.is_file()
                and not p.name.startswith(".")
                and p.name != "_rules.json"
                and p.suffix.lower() in self.extensions
            ),
            key=lambda p: p.relative_to(root).as_posix(),
        )

        raw_docs: list[_RawDocSpec] = []
        for fpath in all_files:
            rel = fpath.relative_to(root).as_posix()
            parent_rel = fpath.parent.relative_to(root).as_posix()
            branch_uuid = root_uuid if parent_rel == "." else f"{self.provider}:{parent_rel}"
            suffix = fpath.suffix.lower()
            source_uri = f"{self.provider}://{rel}"
            if suffix in {".md", ".markdown", ".txt", ".html", ".htm", ".docx"}:
                parsed = parse_file(fpath, source_uri=source_uri)
                content_text = parsed.text
                content_sha = _sha256_bytes(content_text.encode("utf-8"))
                fmt = parsed.format
                meta: dict[str, Any] = {
                    "raw_file_sha256": parsed.sha256,
                    "parser_name": parsed.parser_name,
                    "provider": self.provider,
                }
            else:
                raw_bytes = fpath.read_bytes()
                content_text = raw_bytes.decode("utf-8", errors="replace")
                content_sha = _sha256_bytes(content_text.encode("utf-8"))
                fmt = suffix.lstrip(".")
                meta = {"raw_file_sha256": _sha256_bytes(raw_bytes), "provider": self.provider}

            raw_docs.append(
                _RawDocSpec(
                    doc_key=rel,
                    title=fpath.stem,
                    relative_path=rel,
                    source_uri=source_uri,
                    branch_node_uuid=branch_uuid,
                    fmt=fmt,
                    content_text=content_text,
                    content_sha256=content_sha,
                    metadata=meta,
                )
            )

        return self._finalize_batch(
            group_id=group_id,
            node_inputs=list(node_inputs.values()),
            raw_docs=raw_docs,
            corpus_id=corpus_id or f"folder-{self.provider}",
            output_dir=output_dir,
            reference_time=reference_time,
            write_parquet=write_parquet,
        )

    def sync_payload(
        self,
        payload: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
        *,
        group_id: str,
        corpus_id: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        reference_time: Optional[datetime.datetime] = None,
        write_parquet: Optional[bool] = None,
    ) -> FolderTreeSyncBatch:
        """Convert a JSON metadata export from Google Drive, SharePoint, Notion, or Confluence
        into compiled ETC `taxonomy_nodes` and `world` (`supplied`, tier 4) policy documents."""
        _check_identifier(group_id, "group_id")

        root_uuid = f"{self.provider}:root"
        root_label = self.root_label or f"{self.provider.replace('_', ' ').title()} Root"

        folders_raw: list[Mapping[str, Any]] = []
        docs_raw: list[Mapping[str, Any]] = []

        if isinstance(payload, Mapping):
            if "root_label" in payload and not self.root_label:
                root_label = str(payload["root_label"])
            for key in ("spaces", "sites", "workspaces", "folders"):
                val = payload.get(key)
                if isinstance(val, list):
                    folders_raw.extend(val)
            for key in ("files", "documents"):
                val = payload.get(key)
                if isinstance(val, list):
                    docs_raw.extend(val)

            # Unified `items` (Google Drive / SharePoint) or `pages` (Notion / Confluence).
            if isinstance(payload.get("items"), list):
                for item in payload["items"]:
                    if self._is_folder_item(item):
                        folders_raw.append(item)
                    else:
                        docs_raw.append(item)

            if isinstance(payload.get("pages"), list):
                pages = list(payload["pages"])
                parent_refs = {
                    str(p.get("parent_id"))
                    for p in pages
                    if p.get("parent_id") is not None and str(p.get("parent_id")) != ""
                }
                for page in pages:
                    pid = str(page.get("id") or page.get("page_id") or "")
                    has_children = pid in parent_refs or bool(page.get("children"))
                    has_content = bool(
                        str(
                            page.get("content")
                            or page.get("markdown")
                            or page.get("body")
                            or page.get("text")
                            or ""
                        ).strip()
                    )
                    if has_children or self._is_folder_item(page) or not has_content:
                        folders_raw.append(page)
                    if has_content:
                        docs_raw.append(page)
        else:
            for item in payload:
                if self._is_folder_item(item):
                    folders_raw.append(item)
                else:
                    docs_raw.append(item)

        node_inputs: dict[str, TaxonomyNodeInput] = {}

        def _ensure_root() -> str:
            if root_uuid not in node_inputs:
                node_inputs[root_uuid] = TaxonomyNodeInput(
                    node_uuid=root_uuid,
                    label=root_label,
                    parent_uuid=None,
                    rules={"provider": self.provider},
                )
            return root_uuid

        def _ensure_path_nodes(rel_dir_path: str) -> str:
            parts = [p for p in rel_dir_path.strip("/").split("/") if p]
            if not parts:
                return _ensure_root()
            parent = _ensure_root()
            acc: list[str] = []
            for part in parts:
                acc.append(part)
                cur_rel = "/".join(acc)
                nid = f"{self.provider}:path:{cur_rel}"
                if nid not in node_inputs:
                    node_inputs[nid] = TaxonomyNodeInput(
                        node_uuid=nid,
                        label=part,
                        parent_uuid=parent,
                        rules={"provider": self.provider, "relative_path": cur_rel},
                    )
                parent = nid
            return parent

        # Normalize folder IDs deterministically.
        folder_id_map: dict[str, str] = {}
        raw_folder_entries: list[tuple[str, str, Optional[str], dict[str, Any]]] = []
        for idx, fobj in enumerate(folders_raw):
            raw_id = str(
                fobj.get("id")
                or fobj.get("folder_id")
                or fobj.get("page_id")
                or fobj.get("space_key")
                or fobj.get("key")
                or f"folder-{idx}"
            )
            label = str(fobj.get("name") or fobj.get("title") or fobj.get("label") or raw_id)
            parent_raw = self._extract_parent_id(fobj)
            rules = dict(fobj.get("rules") or {})
            rules.setdefault("provider", self.provider)
            if fobj.get("path"):
                rules.setdefault("relative_path", str(fobj["path"]))
            node_uuid = f"{self.provider}:{_slug(raw_id)}"
            folder_id_map[raw_id] = node_uuid
            raw_folder_entries.append((raw_id, label, parent_raw, rules))

        raw_folder_entries.sort(key=lambda item: item[0])

        # First pass: create root if needed (when any folder has no parent or references unknown parent).
        top_level_folders = [
            e for e in raw_folder_entries if e[2] is None or e[2] not in folder_id_map
        ]
        need_synthetic_root = len(top_level_folders) != 1 or len(raw_folder_entries) == 0
        if need_synthetic_root:
            _ensure_root()

        for raw_id, label, parent_raw, rules in raw_folder_entries:
            node_uuid = folder_id_map[raw_id]
            if parent_raw is not None and parent_raw in folder_id_map:
                parent_uuid: Optional[str] = folder_id_map[parent_raw]
            elif need_synthetic_root:
                parent_uuid = _ensure_root()
            else:
                parent_uuid = None
            node_inputs[node_uuid] = TaxonomyNodeInput(
                node_uuid=node_uuid,
                label=label,
                parent_uuid=parent_uuid,
                rules=rules,
            )

        # Normalize documents and bind each document to its enclosing ETC branch.
        raw_docs: list[_RawDocSpec] = []
        for idx, dobj in enumerate(docs_raw):
            raw_id = str(dobj.get("id") or dobj.get("file_id") or dobj.get("page_id") or f"doc-{idx}")
            title = str(dobj.get("title") or dobj.get("name") or raw_id)
            content_text = str(
                dobj.get("content")
                or dobj.get("markdown")
                or dobj.get("body")
                or dobj.get("text")
                or ""
            )
            if not content_text.strip():
                raise ValueError(f"{self.provider} document {raw_id!r} has empty content")

            # Determine enclosing ETC branch:
            # 1) If this page itself was registered as a folder/branch node, anchor to itself.
            # 2) Else if parent_id matches a folder node, anchor to that parent folder.
            # 3) Else if `path` is provided, materialize intermediate folder nodes from path.
            # 4) Else anchor to root.
            rel_path = str(dobj.get("path") or dobj.get("relative_path") or title)
            parent_raw = self._extract_parent_id(dobj)
            if raw_id in folder_id_map:
                branch_uuid = folder_id_map[raw_id]
            elif parent_raw is not None and parent_raw in folder_id_map:
                branch_uuid = folder_id_map[parent_raw]
            elif "/" in rel_path.strip("/"):
                dir_part = "/".join(rel_path.strip("/").split("/")[:-1])
                branch_uuid = _ensure_path_nodes(dir_part)
            else:
                if node_inputs:
                    # Pick the single root if present, otherwise ensure synthetic root.
                    roots = [n.node_uuid for n in node_inputs.values() if n.parent_uuid is None]
                    branch_uuid = roots[0] if len(roots) == 1 else _ensure_root()
                else:
                    branch_uuid = _ensure_root()

            source_uri = str(
                dobj.get("source_uri")
                or dobj.get("url")
                or dobj.get("webUrl")
                or f"{self.provider}://{_slug(raw_id)}"
            )
            fmt = str(dobj.get("format") or dobj.get("mimeType") or "markdown")
            content_sha = _sha256_bytes(content_text.encode("utf-8"))
            meta = dict(dobj.get("metadata") or {})
            meta.setdefault("provider", self.provider)
            meta.setdefault("external_id", raw_id)
            if dobj.get("modified_at") or dobj.get("updated_at"):
                meta["updated_at"] = str(dobj.get("modified_at") or dobj.get("updated_at"))

            raw_docs.append(
                _RawDocSpec(
                    doc_key=raw_id,
                    title=title,
                    relative_path=rel_path,
                    source_uri=source_uri,
                    branch_node_uuid=branch_uuid,
                    fmt=fmt,
                    content_text=content_text,
                    content_sha256=content_sha,
                    metadata=meta,
                )
            )

        return self._finalize_batch(
            group_id=group_id,
            node_inputs=sorted(node_inputs.values(), key=lambda n: n.node_uuid),
            raw_docs=raw_docs,
            corpus_id=corpus_id or f"folder-{self.provider}",
            output_dir=output_dir,
            reference_time=reference_time,
            write_parquet=write_parquet,
        )

    @staticmethod
    def _is_folder_item(item: Mapping[str, Any]) -> bool:
        kind = str(item.get("kind") or item.get("type") or "").lower()
        mime = str(item.get("mimeType") or item.get("mime_type") or "").lower()
        return (
            kind in {"folder", "directory", "space", "site", "workspace"}
            or mime == "application/vnd.google-apps.folder"
            or bool(item.get("is_folder"))
        )

    @staticmethod
    def _extract_parent_id(obj: Mapping[str, Any]) -> Optional[str]:
        if obj.get("parent_id"):
            return str(obj["parent_id"])
        if obj.get("space_key"):
            return str(obj["space_key"])
        parents = obj.get("parents")
        if isinstance(parents, list) and parents:
            return str(parents[0])
        parent_obj = obj.get("parent")
        if isinstance(parent_obj, Mapping):
            for key in ("page_id", "folder_id", "database_id", "space_key", "id"):
                if parent_obj.get(key):
                    return str(parent_obj[key])
        ancestors = obj.get("ancestors")
        if isinstance(ancestors, list) and ancestors:
            last = ancestors[-1]
            if isinstance(last, Mapping) and last.get("id"):
                return str(last["id"])
            if isinstance(last, str):
                return last
        return None

    def _finalize_batch(
        self,
        *,
        group_id: str,
        node_inputs: list[TaxonomyNodeInput],
        raw_docs: list[_RawDocSpec],
        corpus_id: str,
        output_dir: Optional[Union[str, Path]],
        reference_time: Optional[datetime.datetime],
        write_parquet: Optional[bool],
    ) -> FolderTreeSyncBatch:
        sorted_inputs = sorted(node_inputs, key=lambda n: n.node_uuid)
        skeleton = TaxonomySkeleton.compile(sorted_inputs)

        ref_time = reference_time or datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        now = datetime.datetime.now(datetime.timezone.utc)

        if output_dir is not None:
            writer = open_writer_v2(
                output_dir, corpus_id, source=f"connector:folder:{self.provider}"
            )
        else:
            writer = CorpusArtifactWriterV2(
                LocalArtifactIO("."), corpus_id, source=f"connector:folder:{self.provider}"
            )

        # Record compiled taxonomy tree episode + nodes + PART_OF relations.
        tax_ep_id = stable_id(
            "folder_tax_ep", group_id, self.provider, skeleton.taxonomy_snapshot_id
        )
        writer.add_episode(
            Episode(
                episode_id=tax_ep_id,
                group_id=group_id,
                source_type="supplied",
                source_uri=f"{self.provider}://taxonomy",
                source_version="1",
                content_hash=skeleton.taxonomy_snapshot_id,
                reference_time=ref_time,
                ingested_at=now,
                metadata_json=canonical_json(
                    {
                        "provider": self.provider,
                        "taxonomy_snapshot_id": skeleton.taxonomy_snapshot_id,
                        "authority": "supplied",
                        "authority_tier": 4,
                    }
                ),
            )
        )

        branch_artifact_id: dict[str, str] = {}
        for node_uuid, compiled in sorted(skeleton.nodes.items()):
            nid = stable_id("etc_branch", group_id, node_uuid)
            branch_artifact_id[node_uuid] = nid
            writer.add_node(
                Node(
                    node_id=nid,
                    external_uuid=node_uuid,
                    group_id=group_id,
                    node_types=["TaxonomyBranch"],
                    canonical_name=compiled.label,
                    aliases=[node_uuid],
                    summary=f"ETC branch {compiled.prefix.to_hex() or 'root'} ({self.provider})",
                    created_at=now,
                    valid_from=ref_time,
                    valid_to=None,
                    source_ids=[tax_ep_id],
                )
            )

        for node_uuid, compiled in sorted(skeleton.nodes.items()):
            if compiled.parent_uuid is None or compiled.parent_uuid not in branch_artifact_id:
                continue
            src = branch_artifact_id[node_uuid]
            dst = branch_artifact_id[compiled.parent_uuid]
            edge_id = stable_id("etc_parent", group_id, src, "PART_OF", dst)
            writer.add_relation(
                Relation(
                    edge_id=edge_id,
                    source_node_id=src,
                    target_node_id=dst,
                    relation_type="PART_OF",
                    authority="supplied",
                    status="accepted",
                    confidence=1.0,
                    episode_ids=[tax_ep_id],
                    valid_from=ref_time,
                    valid_to=None,
                    extractor_version=f"folder-connector-{self.provider}-v1",
                    acceptance_reason="supplied_world_tier4",
                    attributes_json=canonical_json(
                        {
                            "branch_prefix_hex": compiled.prefix.to_hex(),
                            "authority_tier": 4,
                        }
                    ),
                )
            )

        # Sort documents deterministically so shuffled inputs yield identical snapshot IDs.
        raw_docs_sorted = sorted(
            raw_docs,
            key=lambda d: (d.branch_node_uuid, d.relative_path, d.doc_key, d.content_sha256),
        )

        policy_docs: list[FolderPolicyDocument] = []
        ingest_docs: list[dict[str, Any]] = []
        ingest_facts: list[dict[str, Any]] = []
        ingest_episodes: list[dict[str, Any]] = []

        for spec in raw_docs_sorted:
            compiled_branch = skeleton.nodes[spec.branch_node_uuid]
            prefix_hex = compiled_branch.prefix.to_hex()
            text_bytes = spec.content_text.encode("utf-8")
            byte_span = (0, len(text_bytes))
            section_spans = _compute_section_spans(spec.content_text)

            doc_id = stable_id(
                "policy_doc", group_id, self.provider, spec.branch_node_uuid, spec.doc_key
            )
            ep_id = stable_id("policy_ep", group_id, self.provider, doc_id, spec.content_sha256)

            writer.add_episode(
                Episode(
                    episode_id=ep_id,
                    group_id=group_id,
                    source_type="supplied",
                    source_uri=spec.source_uri,
                    source_version="1",
                    content_hash=spec.content_sha256,
                    reference_time=ref_time,
                    ingested_at=now,
                    metadata_json=canonical_json(
                        {
                            "document_id": doc_id,
                            "provider": self.provider,
                            "branch_node_uuid": spec.branch_node_uuid,
                            "branch_prefix_hex": prefix_hex,
                            "byte_span": list(byte_span),
                            "authority": "supplied",
                            "authority_tier": 4,
                        }
                    ),
                )
            )
            writer.add_node(
                Node(
                    node_id=doc_id,
                    external_uuid=spec.doc_key,
                    group_id=group_id,
                    node_types=["PolicyDocument"],
                    canonical_name=spec.title,
                    aliases=[spec.relative_path],
                    summary=spec.content_text[:512],
                    created_at=now,
                    valid_from=ref_time,
                    valid_to=None,
                    source_ids=[ep_id],
                )
            )
            branch_nid = branch_artifact_id[spec.branch_node_uuid]
            link_id = stable_id("doc_branch", group_id, doc_id, "PART_OF", branch_nid)
            writer.add_relation(
                Relation(
                    edge_id=link_id,
                    source_node_id=doc_id,
                    target_node_id=branch_nid,
                    relation_type="PART_OF",
                    authority="supplied",
                    status="accepted",
                    confidence=1.0,
                    episode_ids=[ep_id],
                    valid_from=ref_time,
                    valid_to=None,
                    extractor_version=f"folder-connector-{self.provider}-v1",
                    acceptance_reason="supplied_world_tier4",
                    attributes_json=canonical_json(
                        {
                            "content_sha256": spec.content_sha256,
                            "byte_span": list(byte_span),
                            "branch_prefix_hex": prefix_hex,
                        }
                    ),
                )
            )

            doc_record = FolderPolicyDocument(
                document_id=doc_id,
                title=spec.title,
                relative_path=spec.relative_path,
                source_uri=spec.source_uri,
                branch_node_uuid=spec.branch_node_uuid,
                branch_prefix_hex=prefix_hex,
                content_sha256=spec.content_sha256,
                byte_span=byte_span,
                section_spans=section_spans,
                format=spec.fmt,
                content_text=spec.content_text,
                metadata=spec.metadata,
            )
            policy_docs.append(doc_record)

            provenance = {
                "episode_id": ep_id,
                "episode_sha256": spec.content_sha256,
                "byte_span": list(byte_span),
                "section_spans": list(section_spans),
                "source_uri": spec.source_uri,
                "provider": self.provider,
            }
            ingest_episodes.append(
                {
                    "episode_id": ep_id,
                    "source_uri": spec.source_uri,
                    "content_sha256": spec.content_sha256,
                    "byte_span": list(byte_span),
                    "branch_node_uuid": spec.branch_node_uuid,
                    "branch_prefix_hex": prefix_hex,
                }
            )
            ingest_docs.append(
                {
                    "document_id": doc_id,
                    "title": spec.title,
                    "relative_path": spec.relative_path,
                    "branch_node_uuid": spec.branch_node_uuid,
                    "branch_prefix_hex": prefix_hex,
                    "memory_kind": "world",
                    "authority": "supplied",
                    "authority_tier": 4,
                    "content_sha256": spec.content_sha256,
                    "byte_span": list(byte_span),
                    "section_spans": list(section_spans),
                    "provenance": provenance,
                    "metadata": spec.metadata,
                }
            )
            ingest_facts.append(
                {
                    "entity_id": doc_id,
                    "predicate": "policy_document_text",
                    "value": spec.content_text,
                    "plane": "world",
                    "memory_kind": "world",
                    "authority": "supplied",
                    "authority_tier": 4,
                    "branch_node_uuid": spec.branch_node_uuid,
                    "branch_prefix_hex": prefix_hex,
                    "provenance": provenance,
                }
            )

        snapshot_id = writer.memory_snapshot_id()
        artifact_dir: Optional[str] = None
        if output_dir is not None:
            writer.commit(
                backend=f"folder-connector:{self.provider}",
                write_parquet=write_parquet,
            )
            artifact_dir = str(Path(output_dir) / corpus_id / "2")

        ingest_payload = {
            "schema_version": "v1/ingest",
            "group_id": group_id,
            "provider": self.provider,
            "memory_kind": "world",
            "authority": "supplied",
            "authority_tier": 4,
            "memory_snapshot_id": snapshot_id,
            "taxonomy_snapshot_id": skeleton.taxonomy_snapshot_id,
            "taxonomy_nodes": [
                skeleton.nodes[u].to_dict() for u in sorted(skeleton.nodes.keys())
            ],
            "documents": ingest_docs,
            "facts": ingest_facts,
            "episodes": ingest_episodes,
        }
        return FolderTreeSyncBatch(
            group_id=group_id,
            provider=self.provider,
            memory_snapshot_id=snapshot_id,
            taxonomy_snapshot_id=skeleton.taxonomy_snapshot_id,
            authority="supplied",
            authority_tier=4,
            taxonomy_nodes=sorted_inputs,
            compiled_skeleton=skeleton,
            documents=policy_docs,
            ingest_payload=ingest_payload,
            artifact_dir=artifact_dir,
        )


# ---------------------------------------------------------------------------
# 2. SaasRecordConnector (Shopify / Zendesk / HubSpot)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PiiWarning:
    """Warning emitted when PII fields appear in a SaaS record without a `subject_id`."""

    provider: str
    record_type: str
    record_id: str
    pii_fields: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class SaasSyncBatch:
    """Deterministic `world` (`supplied`, tier 4) facts + episodes + associative links from SaaS JSON."""

    group_id: str
    provider: str
    memory_snapshot_id: str
    authority: str
    authority_tier: int
    n_facts: int
    n_episodes: int
    n_links: int
    subject_ids: list[str]
    warnings: list[PiiWarning]
    facts: list[dict[str, Any]]
    episodes: list[dict[str, Any]]
    links: list[dict[str, Any]]
    ingest_payload: dict[str, Any]
    artifact_dir: Optional[str] = None


class SaasRecordConnector:
    """Maps Shopify (customers/orders/refund policies), Zendesk (tickets/requesters),
    and HubSpot (companies/contacts/tiers) JSON payloads into deterministic `world`
    (`supplied`, authority tier 4) facts, episodes, and associative links.

    Enforces `subject_id` tagging on customer records and warns whenever PII fields
    appear without a `subject_id` (required for DPDP §12 / GDPR Art. 17 erasure)."""

    def __init__(
        self,
        provider: str,
        *,
        auto_tag_subject_id: bool = True,
        strict_pii_subject_id: bool = False,
        emit_python_warnings: bool = True,
    ) -> None:
        prov = provider.strip().lower()
        if prov not in SUPPORTED_SAAS_PROVIDERS:
            raise ValueError(
                f"unsupported SaaS provider {provider!r}; expected one of {sorted(SUPPORTED_SAAS_PROVIDERS)}"
            )
        self.provider = prov
        self.auto_tag_subject_id = auto_tag_subject_id
        self.strict_pii_subject_id = strict_pii_subject_id
        self.emit_python_warnings = emit_python_warnings

    def sync(
        self,
        payload_or_path: Union[str, Path, Mapping[str, Any]],
        *,
        group_id: str,
        corpus_id: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        reference_time: Optional[datetime.datetime] = None,
        write_parquet: Optional[bool] = None,
    ) -> SaasSyncBatch:
        """Transform a Shopify, Zendesk, or HubSpot JSON payload into deterministic
        `world` (`supplied`, tier 4) facts, episodes, and associative links."""
        _check_identifier(group_id, "group_id")
        if isinstance(payload_or_path, (str, Path)):
            payload = json.loads(Path(payload_or_path).read_text(encoding="utf-8"))
        else:
            payload = payload_or_path
        if not isinstance(payload, Mapping):
            raise ValueError(f"{self.provider} payload must be a JSON object")

        ref_time = reference_time or datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        now = datetime.datetime.now(datetime.timezone.utc)
        cid = corpus_id or f"saas-{self.provider}"

        if output_dir is not None:
            writer = open_writer_v2(output_dir, cid, source=f"connector:saas:{self.provider}")
        else:
            writer = CorpusArtifactWriterV2(
                LocalArtifactIO("."), cid, source=f"connector:saas:{self.provider}"
            )

        facts: list[dict[str, Any]] = []
        episodes: list[dict[str, Any]] = []
        links: list[dict[str, Any]] = []
        pii_warnings: list[PiiWarning] = []
        subject_id_set: set[str] = set()
        node_registry: dict[str, str] = {}

        def _register_node(
            key: str,
            *,
            ext_id: str,
            node_type: str,
            label: str,
            summary: str,
            episode_id: str,
            valid_from: Optional[datetime.datetime] = None,
        ) -> str:
            if key in node_registry:
                return node_registry[key]
            nid = stable_id("saas_node", group_id, self.provider, node_type, ext_id)
            node_registry[key] = nid
            writer.add_node(
                Node(
                    node_id=nid,
                    external_uuid=ext_id,
                    group_id=group_id,
                    node_types=[node_type],
                    canonical_name=label,
                    aliases=[ext_id] if ext_id != label else [],
                    summary=summary[:512],
                    created_at=now,
                    valid_from=valid_from or ref_time,
                    valid_to=None,
                    source_ids=[episode_id],
                )
            )
            return nid

        def _add_episode(
            record_type: str,
            record_id: str,
            record: Mapping[str, Any],
            *,
            subject_id: Optional[str],
            source_uri: str,
            occurred_at: Optional[datetime.datetime] = None,
        ) -> tuple[str, str, list[int]]:
            canon = canonical_json(record)
            canon_bytes = canon.encode("utf-8")
            sha = _sha256_bytes(canon_bytes)
            span = [0, len(canon_bytes)]
            ep_id = stable_id("saas_ep", group_id, self.provider, record_type, record_id, sha)
            ep_ref = occurred_at or ref_time
            writer.add_episode(
                Episode(
                    episode_id=ep_id,
                    group_id=group_id,
                    source_type="supplied",
                    source_uri=source_uri,
                    source_version="1",
                    content_hash=sha,
                    reference_time=ep_ref,
                    ingested_at=now,
                    metadata_json=canonical_json(
                        {
                            "provider": self.provider,
                            "record_type": record_type,
                            "record_id": record_id,
                            "subject_id": subject_id,
                            "byte_span": span,
                            "authority": "supplied",
                            "authority_tier": 4,
                        }
                    ),
                )
            )
            episodes.append(
                {
                    "episode_id": ep_id,
                    "provider": self.provider,
                    "record_type": record_type,
                    "record_id": record_id,
                    "source_uri": source_uri,
                    "content_sha256": sha,
                    "byte_span": span,
                    "subject_id": subject_id,
                    "authority": "supplied",
                    "authority_tier": 4,
                }
            )
            return ep_id, sha, span

        def _add_fact(
            *,
            entity_id: str,
            predicate: str,
            value: Any,
            subject_id: Optional[str],
            episode_id: str,
            episode_sha256: str,
            byte_span: list[int],
            source_uri: str,
            valid_from: Optional[datetime.datetime] = None,
        ) -> None:
            if value is None or value == "":
                return
            facts.append(
                {
                    "fact_id": stable_id(
                        "saas_fact",
                        group_id,
                        self.provider,
                        entity_id,
                        predicate,
                        canonical_json(value),
                    ),
                    "entity_id": entity_id,
                    "predicate": predicate,
                    "value": value,
                    "plane": "world",
                    "memory_kind": "world",
                    "authority": "supplied",
                    "authority_tier": 4,
                    "subject_id": subject_id,
                    "valid_from": (valid_from or ref_time).isoformat(),
                    "provenance": {
                        "episode_id": episode_id,
                        "episode_sha256": episode_sha256,
                        "byte_span": byte_span,
                        "source_uri": source_uri,
                        "provider": self.provider,
                    },
                }
            )

        def _add_link(
            *,
            src_key: str,
            dst_key: str,
            relation_type: str,
            episode_id: str,
            subject_id: Optional[str],
            attributes: Optional[dict[str, Any]] = None,
        ) -> None:
            if src_key not in node_registry or dst_key not in node_registry:
                return
            src_nid = node_registry[src_key]
            dst_nid = node_registry[dst_key]
            if src_nid == dst_nid:
                return
            edge_id = stable_id("saas_link", group_id, src_nid, relation_type, dst_nid)
            attrs = dict(attributes or {})
            if subject_id:
                attrs["subject_id"] = subject_id
            writer.add_relation(
                Relation(
                    edge_id=edge_id,
                    source_node_id=src_nid,
                    target_node_id=dst_nid,
                    relation_type=relation_type,
                    authority="supplied",
                    status="accepted",
                    confidence=1.0,
                    episode_ids=[episode_id],
                    valid_from=ref_time,
                    valid_to=None,
                    extractor_version=f"saas-connector-{self.provider}-v1",
                    acceptance_reason="supplied_world_tier4",
                    attributes_json=canonical_json(attrs),
                )
            )
            links.append(
                {
                    "edge_id": edge_id,
                    "source_node_id": src_nid,
                    "target_node_id": dst_nid,
                    "relation_type": relation_type,
                    "authority": "supplied",
                    "authority_tier": 4,
                    "subject_id": subject_id,
                    "episode_id": episode_id,
                    "attributes": attrs,
                }
            )

        def _resolve_subject_id(
            record: Mapping[str, Any],
            *,
            record_type: str,
            record_id: str,
            is_customer_record: bool,
            linked_customer_id: Optional[str] = None,
        ) -> Optional[str]:
            # Explicit `"subject_id": None` or `""` opts out of auto-tagging so missing-tag tests work.
            if "subject_id" in record:
                raw_sub = record.get("subject_id")
                sub: Optional[str] = str(raw_sub).strip() if raw_sub else None
            elif self.auto_tag_subject_id and is_customer_record and record.get("id") not in (None, ""):
                sub = f"customer:{self.provider}:{record['id']}"
            elif self.auto_tag_subject_id and linked_customer_id:
                sub = f"customer:{self.provider}:{linked_customer_id}"
            else:
                sub = None

            if sub:
                subject_id_set.add(sub)
                return sub

            # Warn whenever PII fields appear on a record without a `subject_id`.
            pii_found = _detect_pii_fields(record)
            if pii_found:
                msg = (
                    f"PII fields {pii_found} detected on {self.provider} {record_type} "
                    f"record {record_id!r} without a `subject_id`; attach `subject_id` "
                    f"to enable DPDP/GDPR cryptographic erasure."
                )
                pii_warnings.append(
                    PiiWarning(
                        provider=self.provider,
                        record_type=record_type,
                        record_id=record_id,
                        pii_fields=tuple(pii_found),
                        message=msg,
                    )
                )
                if self.emit_python_warnings:
                    warnings.warn(msg, UserWarning, stacklevel=3)
                if self.strict_pii_subject_id:
                    raise ValueError(msg)
            return None

        if self.provider == "shopify":
            self._sync_shopify(
                payload,
                _register_node=_register_node,
                _add_episode=_add_episode,
                _add_fact=_add_fact,
                _add_link=_add_link,
                _resolve_subject_id=_resolve_subject_id,
            )
        elif self.provider == "zendesk":
            self._sync_zendesk(
                payload,
                _register_node=_register_node,
                _add_episode=_add_episode,
                _add_fact=_add_fact,
                _add_link=_add_link,
                _resolve_subject_id=_resolve_subject_id,
            )
        elif self.provider == "hubspot":
            self._sync_hubspot(
                payload,
                _register_node=_register_node,
                _add_episode=_add_episode,
                _add_fact=_add_fact,
                _add_link=_add_link,
                _resolve_subject_id=_resolve_subject_id,
            )

        # Deterministic sorting across all collections for snapshot parity.
        facts.sort(key=lambda f: (f["entity_id"], f["predicate"], f["fact_id"]))
        episodes.sort(key=lambda e: (e["record_type"], e["record_id"], e["episode_id"]))
        links.sort(key=lambda l: (l["source_node_id"], l["relation_type"], l["target_node_id"]))
        pii_warnings.sort(key=lambda w: (w.record_type, w.record_id))
        sorted_subjects = sorted(subject_id_set)

        snapshot_id = writer.memory_snapshot_id()
        artifact_dir: Optional[str] = None
        if output_dir is not None:
            writer.commit(backend=f"saas-connector:{self.provider}", write_parquet=write_parquet)
            artifact_dir = str(Path(output_dir) / cid / "2")

        ingest_payload = {
            "schema_version": "v1/ingest",
            "group_id": group_id,
            "provider": self.provider,
            "memory_kind": "world",
            "authority": "supplied",
            "authority_tier": 4,
            "memory_snapshot_id": snapshot_id,
            "subject_ids": sorted_subjects,
            "warnings": [
                {
                    "provider": w.provider,
                    "record_type": w.record_type,
                    "record_id": w.record_id,
                    "pii_fields": list(w.pii_fields),
                    "message": w.message,
                }
                for w in pii_warnings
            ],
            "facts": facts,
            "episodes": episodes,
            "links": links,
        }
        return SaasSyncBatch(
            group_id=group_id,
            provider=self.provider,
            memory_snapshot_id=snapshot_id,
            authority="supplied",
            authority_tier=4,
            n_facts=len(facts),
            n_episodes=len(episodes),
            n_links=len(links),
            subject_ids=sorted_subjects,
            warnings=pii_warnings,
            facts=facts,
            episodes=episodes,
            links=links,
            ingest_payload=ingest_payload,
            artifact_dir=artifact_dir,
        )

    def _sync_shopify(
        self,
        payload: Mapping[str, Any],
        *,
        _register_node: Any,
        _add_episode: Any,
        _add_fact: Any,
        _add_link: Any,
        _resolve_subject_id: Any,
    ) -> None:
        # 1. Refund policies
        raw_policies = list(payload.get("refund_policies") or payload.get("policies") or [])
        raw_policies.sort(key=lambda r: str(r.get("id") or r.get("handle") or r.get("title") or ""))
        first_policy_key: Optional[str] = None

        for idx, pol in enumerate(raw_policies):
            pid = str(pol.get("id") or pol.get("handle") or f"refund-policy-{idx}")
            uri = str(pol.get("url") or f"shopify://policies/{pid}")
            sub = _resolve_subject_id(
                pol, record_type="refund_policy", record_id=pid, is_customer_record=False
            )
            ep_id, sha, span = _add_episode(
                "refund_policy",
                pid,
                pol,
                subject_id=sub,
                source_uri=uri,
                occurred_at=_parse_optional_dt(pol.get("updated_at")),
            )
            pkey = f"policy:{pid}"
            if first_policy_key is None:
                first_policy_key = pkey
            nid = _register_node(
                pkey,
                ext_id=pid,
                node_type="RefundPolicy",
                label=str(pol.get("title") or pid),
                summary=str(pol.get("body") or pol.get("summary") or ""),
                episode_id=ep_id,
                valid_from=_parse_optional_dt(pol.get("effective_from") or pol.get("updated_at")),
            )
            for field_name in ("title", "return_window_days", "restocking_fee_pct", "body"):
                if pol.get(field_name) is not None:
                    _add_fact(
                        entity_id=nid,
                        predicate=f"policy_{field_name}",
                        value=pol[field_name],
                        subject_id=sub,
                        episode_id=ep_id,
                        episode_sha256=sha,
                        byte_span=span,
                        source_uri=uri,
                        valid_from=_parse_optional_dt(pol.get("effective_from")),
                    )

        # 2. Customers
        raw_customers = list(payload.get("customers") or [])
        raw_customers.sort(key=lambda r: str(r.get("id") or r.get("email") or ""))
        customer_subject_by_id: dict[str, Optional[str]] = {}

        for idx, cust in enumerate(raw_customers):
            cid = str(cust.get("id") or f"anonymous-customer-{idx}")
            uri = f"shopify://customers/{cid}"
            sub = _resolve_subject_id(
                cust, record_type="customer", record_id=cid, is_customer_record=True
            )
            customer_subject_by_id[cid] = sub
            ep_id, sha, span = _add_episode(
                "customer",
                cid,
                cust,
                subject_id=sub,
                source_uri=uri,
                occurred_at=_parse_optional_dt(cust.get("created_at")),
            )
            label = (
                f"{cust.get('first_name', '')} {cust.get('last_name', '')}".strip()
                or str(cust.get("name") or cust.get("email") or cid)
            )
            nid = _register_node(
                f"customer:{cid}",
                ext_id=cid,
                node_type="Customer",
                label=label,
                summary=f"Shopify customer {cid}",
                episode_id=ep_id,
                valid_from=_parse_optional_dt(cust.get("created_at")),
            )
            for field_name in (
                "email",
                "phone",
                "tier",
                "tags",
                "state",
                "total_spent",
                "currency",
                "orders_count",
            ):
                if cust.get(field_name) is not None:
                    _add_fact(
                        entity_id=nid,
                        predicate=f"customer_{field_name}",
                        value=cust[field_name],
                        subject_id=sub,
                        episode_id=ep_id,
                        episode_sha256=sha,
                        byte_span=span,
                        source_uri=uri,
                        valid_from=_parse_optional_dt(cust.get("created_at")),
                    )

        # 3. Orders
        raw_orders = list(payload.get("orders") or [])
        raw_orders.sort(key=lambda r: str(r.get("id") or r.get("order_number") or ""))

        for idx, order in enumerate(raw_orders):
            oid = str(order.get("id") or f"order-{idx}")
            uri = f"shopify://orders/{oid}"
            cust_id_raw = order.get("customer_id")
            if cust_id_raw is None and isinstance(order.get("customer"), Mapping):
                cust_id_raw = order["customer"].get("id")
            cust_id = str(cust_id_raw) if cust_id_raw not in (None, "") else None

            if cust_id and cust_id in customer_subject_by_id and "subject_id" not in order:
                sub = customer_subject_by_id[cust_id]
                if sub is None:
                    # Customer explicitly suppressed subject_id; run PII check on order too.
                    sub = _resolve_subject_id(
                        order,
                        record_type="order",
                        record_id=oid,
                        is_customer_record=False,
                        linked_customer_id=None,
                    )
            else:
                sub = _resolve_subject_id(
                    order,
                    record_type="order",
                    record_id=oid,
                    is_customer_record=False,
                    linked_customer_id=cust_id,
                )

            ep_id, sha, span = _add_episode(
                "order",
                oid,
                order,
                subject_id=sub,
                source_uri=uri,
                occurred_at=_parse_optional_dt(order.get("created_at")),
            )
            nid = _register_node(
                f"order:{oid}",
                ext_id=oid,
                node_type="Order",
                label=str(order.get("name") or order.get("order_number") or oid),
                summary=f"Shopify order {oid} ({order.get('financial_status', 'unknown')})",
                episode_id=ep_id,
                valid_from=_parse_optional_dt(order.get("created_at")),
            )
            for field_name in (
                "order_number",
                "total_price",
                "currency",
                "financial_status",
                "fulfillment_status",
                "refund_status",
            ):
                if order.get(field_name) is not None:
                    _add_fact(
                        entity_id=nid,
                        predicate=f"order_{field_name}",
                        value=order[field_name],
                        subject_id=sub,
                        episode_id=ep_id,
                        episode_sha256=sha,
                        byte_span=span,
                        source_uri=uri,
                        valid_from=_parse_optional_dt(order.get("created_at")),
                    )

            if cust_id:
                _add_link(
                    src_key=f"order:{oid}",
                    dst_key=f"customer:{cust_id}",
                    relation_type="ORDER_FOR_CUSTOMER",
                    episode_id=ep_id,
                    subject_id=sub,
                )
            pol_id = order.get("refund_policy_id") or order.get("policy_id")
            pol_key = f"policy:{pol_id}" if pol_id else first_policy_key
            if pol_key:
                _add_link(
                    src_key=f"order:{oid}",
                    dst_key=pol_key,
                    relation_type="ORDER_GOVERNED_BY_POLICY",
                    episode_id=ep_id,
                    subject_id=sub,
                )

    def _sync_zendesk(
        self,
        payload: Mapping[str, Any],
        *,
        _register_node: Any,
        _add_episode: Any,
        _add_fact: Any,
        _add_link: Any,
        _resolve_subject_id: Any,
    ) -> None:
        # 1. Requesters / Users
        raw_reqs = list(payload.get("requesters") or payload.get("users") or [])
        raw_reqs.sort(key=lambda r: str(r.get("id") or r.get("email") or ""))
        req_subject_by_id: dict[str, Optional[str]] = {}

        for idx, req in enumerate(raw_reqs):
            rid = str(req.get("id") or f"anonymous-requester-{idx}")
            uri = f"zendesk://users/{rid}"
            sub = _resolve_subject_id(
                req, record_type="requester", record_id=rid, is_customer_record=True
            )
            req_subject_by_id[rid] = sub
            ep_id, sha, span = _add_episode(
                "requester",
                rid,
                req,
                subject_id=sub,
                source_uri=uri,
                occurred_at=_parse_optional_dt(req.get("created_at")),
            )
            nid = _register_node(
                f"requester:{rid}",
                ext_id=rid,
                node_type="Requester",
                label=str(req.get("name") or req.get("email") or rid),
                summary=f"Zendesk requester {rid}",
                episode_id=ep_id,
                valid_from=_parse_optional_dt(req.get("created_at")),
            )
            for field_name in ("name", "email", "phone", "role", "organization_id", "locale", "tags"):
                if req.get(field_name) is not None:
                    _add_fact(
                        entity_id=nid,
                        predicate=f"requester_{field_name}",
                        value=req[field_name],
                        subject_id=sub,
                        episode_id=ep_id,
                        episode_sha256=sha,
                        byte_span=span,
                        source_uri=uri,
                        valid_from=_parse_optional_dt(req.get("created_at")),
                    )

        # 2. Tickets
        raw_tickets = list(payload.get("tickets") or [])
        raw_tickets.sort(key=lambda r: str(r.get("id") or ""))

        for idx, ticket in enumerate(raw_tickets):
            tid = str(ticket.get("id") or f"ticket-{idx}")
            uri = f"zendesk://tickets/{tid}"
            req_id_raw = ticket.get("requester_id")
            req_id = str(req_id_raw) if req_id_raw not in (None, "") else None

            if req_id and req_id in req_subject_by_id and "subject_id" not in ticket:
                sub = req_subject_by_id[req_id]
                if sub is None:
                    sub = _resolve_subject_id(
                        ticket,
                        record_type="ticket",
                        record_id=tid,
                        is_customer_record=False,
                        linked_customer_id=None,
                    )
            else:
                sub = _resolve_subject_id(
                    ticket,
                    record_type="ticket",
                    record_id=tid,
                    is_customer_record=False,
                    linked_customer_id=req_id,
                )

            ep_id, sha, span = _add_episode(
                "ticket",
                tid,
                ticket,
                subject_id=sub,
                source_uri=uri,
                occurred_at=_parse_optional_dt(ticket.get("created_at")),
            )
            nid = _register_node(
                f"ticket:{tid}",
                ext_id=tid,
                node_type="SupportTicket",
                label=str(ticket.get("subject") or f"Ticket #{tid}"),
                summary=str(ticket.get("description") or ticket.get("subject") or ""),
                episode_id=ep_id,
                valid_from=_parse_optional_dt(ticket.get("created_at")),
            )
            for field_name in (
                "subject",
                "status",
                "priority",
                "channel",
                "tags",
                "assignee_id",
                "organization_id",
                "description",
            ):
                if ticket.get(field_name) is not None:
                    _add_fact(
                        entity_id=nid,
                        predicate=f"ticket_{field_name}",
                        value=ticket[field_name],
                        subject_id=sub,
                        episode_id=ep_id,
                        episode_sha256=sha,
                        byte_span=span,
                        source_uri=uri,
                        valid_from=_parse_optional_dt(ticket.get("created_at")),
                    )

            if req_id:
                _add_link(
                    src_key=f"ticket:{tid}",
                    dst_key=f"requester:{req_id}",
                    relation_type="TICKET_REQUESTED_BY",
                    episode_id=ep_id,
                    subject_id=sub,
                )

    def _sync_hubspot(
        self,
        payload: Mapping[str, Any],
        *,
        _register_node: Any,
        _add_episode: Any,
        _add_fact: Any,
        _add_link: Any,
        _resolve_subject_id: Any,
    ) -> None:
        # 1. Tiers
        raw_tiers = list(payload.get("tiers") or [])
        raw_tiers.sort(key=lambda r: str(r.get("id") or r.get("name") or ""))
        tier_key_by_name: dict[str, str] = {}

        for idx, tier in enumerate(raw_tiers):
            tid = str(tier.get("id") or tier.get("name") or f"tier-{idx}")
            uri = f"hubspot://tiers/{_slug(tid)}"
            sub = _resolve_subject_id(
                tier, record_type="tier", record_id=tid, is_customer_record=False
            )
            ep_id, sha, span = _add_episode(
                "tier", tid, tier, subject_id=sub, source_uri=uri
            )
            tkey = f"tier:{tid}"
            tier_key_by_name[tid.lower()] = tkey
            if tier.get("name"):
                tier_key_by_name[str(tier["name"]).lower()] = tkey
            nid = _register_node(
                tkey,
                ext_id=tid,
                node_type="AccountTier",
                label=str(tier.get("name") or tid),
                summary=str(tier.get("description") or f"HubSpot tier {tid}"),
                episode_id=ep_id,
            )
            for field_name in (
                "name",
                "sla_hours",
                "max_discount_pct",
                "support_channel",
                "description",
            ):
                if tier.get(field_name) is not None:
                    _add_fact(
                        entity_id=nid,
                        predicate=f"tier_{field_name}",
                        value=tier[field_name],
                        subject_id=sub,
                        episode_id=ep_id,
                        episode_sha256=sha,
                        byte_span=span,
                        source_uri=uri,
                    )

        # 2. Companies
        raw_companies = list(payload.get("companies") or [])
        raw_companies.sort(key=lambda r: str(r.get("id") or r.get("name") or ""))

        for idx, comp in enumerate(raw_companies):
            cid = str(comp.get("id") or f"company-{idx}")
            props = comp.get("properties") if isinstance(comp.get("properties"), Mapping) else comp
            uri = f"hubspot://companies/{cid}"
            sub = _resolve_subject_id(
                comp, record_type="company", record_id=cid, is_customer_record=False
            )
            ep_id, sha, span = _add_episode(
                "company",
                cid,
                comp,
                subject_id=sub,
                source_uri=uri,
                occurred_at=_parse_optional_dt(props.get("created_at") or comp.get("created_at")),
            )
            nid = _register_node(
                f"company:{cid}",
                ext_id=cid,
                node_type="Company",
                label=str(props.get("name") or cid),
                summary=f"HubSpot company {props.get('name') or cid}",
                episode_id=ep_id,
                valid_from=_parse_optional_dt(props.get("created_at") or comp.get("created_at")),
            )
            for field_name in ("name", "domain", "industry", "tier", "arr", "country", "owner_id"):
                if props.get(field_name) is not None:
                    _add_fact(
                        entity_id=nid,
                        predicate=f"company_{field_name}",
                        value=props[field_name],
                        subject_id=sub,
                        episode_id=ep_id,
                        episode_sha256=sha,
                        byte_span=span,
                        source_uri=uri,
                    )

            tier_ref = props.get("tier_id") or props.get("tier") or comp.get("tier_id") or comp.get("tier")
            if tier_ref is not None:
                tkey = tier_key_by_name.get(str(tier_ref).lower())
                if tkey:
                    _add_link(
                        src_key=f"company:{cid}",
                        dst_key=tkey,
                        relation_type="COMPANY_HAS_TIER",
                        episode_id=ep_id,
                        subject_id=sub,
                    )

        # 3. Contacts
        raw_contacts = list(payload.get("contacts") or [])
        raw_contacts.sort(key=lambda r: str(r.get("id") or r.get("email") or ""))

        for idx, contact in enumerate(raw_contacts):
            cid = str(contact.get("id") or f"anonymous-contact-{idx}")
            props = (
                contact.get("properties")
                if isinstance(contact.get("properties"), Mapping)
                else contact
            )
            uri = f"hubspot://contacts/{cid}"
            sub = _resolve_subject_id(
                contact, record_type="contact", record_id=cid, is_customer_record=True
            )
            ep_id, sha, span = _add_episode(
                "contact",
                cid,
                contact,
                subject_id=sub,
                source_uri=uri,
                occurred_at=_parse_optional_dt(
                    props.get("created_at") or contact.get("created_at")
                ),
            )
            label = (
                f"{props.get('first_name', '')} {props.get('last_name', '')}".strip()
                or str(props.get("email") or cid)
            )
            nid = _register_node(
                f"contact:{cid}",
                ext_id=cid,
                node_type="Contact",
                label=label,
                summary=f"HubSpot contact {cid}",
                episode_id=ep_id,
                valid_from=_parse_optional_dt(
                    props.get("created_at") or contact.get("created_at")
                ),
            )
            for field_name in (
                "email",
                "phone",
                "first_name",
                "last_name",
                "job_title",
                "lifecycle_stage",
                "company_id",
            ):
                if props.get(field_name) is not None:
                    _add_fact(
                        entity_id=nid,
                        predicate=f"contact_{field_name}",
                        value=props[field_name],
                        subject_id=sub,
                        episode_id=ep_id,
                        episode_sha256=sha,
                        byte_span=span,
                        source_uri=uri,
                    )

            comp_id = props.get("company_id") or contact.get("company_id")
            if comp_id not in (None, ""):
                _add_link(
                    src_key=f"contact:{cid}",
                    dst_key=f"company:{comp_id}",
                    relation_type="CONTACT_BELONGS_TO_COMPANY",
                    episode_id=ep_id,
                    subject_id=sub,
                )


__all__ = [
    "FOLDER_DOC_EXTENSIONS",
    "PII_FIELD_NAMES",
    "SUPPORTED_FOLDER_PROVIDERS",
    "SUPPORTED_SAAS_PROVIDERS",
    "FolderPolicyDocument",
    "FolderTreeConnector",
    "FolderTreeSyncBatch",
    "PiiWarning",
    "SaasRecordConnector",
    "SaasSyncBatch",
]
