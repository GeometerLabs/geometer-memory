# Purpose: Exact Taxonomy Compiler (ETC) — produces `taxonomy_bundle_v1` containing
#          BOTH the Exact Ultrametric Prefix Skeleton (byte-identical to Rust
#          `memory-core::taxonomy::PrefixCode`) AND Sarkar c=1.0 Lorentz coordinates,
#          plus JSON/YAML/CSV/SKOS-RDF loaders and hyperbolic oracle auditor.
# Architectural layer: python/geomem (geomem.etc).
# Reference: crates/memory-core/src/taxonomy.rs (ADR 0002), 2026-12-07.

"""Exact Taxonomy Compiler (`geomem.etc.compiler`).

Compiles hierarchical taxonomies from JSON, YAML, CSV, or SKOS-RDF (Turtle /
N-Triples, via optional `pyoxigraph` or built-in zero-dependency SKOS parser)
into a deterministic `taxonomy_bundle_v1` artifact containing:
  1. The Exact Ultrametric Prefix Skeleton (`PrefixCode`, byte-for-byte
     compatible with `crates/memory-core/src/taxonomy.rs`).
  2. Combinatorial `c = 1.0` Sarkar Lorentz hyperboloid coordinates (`dim + 1`).
  3. An oracle audit (`audit_tree`) verifying hyperboloid manifold fidelity,
     Poincare/Lorentz isometric agreement, geometric ancestor recall, and
     exact discrete `is_ancestor` / `lca` correctness.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Union

from . import _hypmath
from .construct import TreeCorpus, poincare_to_lorentz, sarkar_construct

# Must match `crates/memory-core/src/taxonomy.rs` byte-for-byte.
TAXONOMY_SNAPSHOT_DOMAIN = b"geometer-taxonomy-snapshot/1\x00"

_RANGE_1_MAX = 127
_RANGE_2_BASE = 128
_RANGE_2_MAX = _RANGE_2_BASE + (1 << 14) - 1  # 16_511
_RANGE_3_BASE = _RANGE_2_MAX + 1  # 16_512
_RANGE_3_MAX = _RANGE_3_BASE + (1 << 21) - 1  # 2_113_663
_RANGE_4_BASE = _RANGE_3_MAX + 1  # 2_113_664
_RANGE_4_MAX = _RANGE_4_BASE + (1 << 28) - 1  # 270_549_119
_U32_MAX = (1 << 32) - 1


class TaxonomyError(ValueError):
    """Error raised during prefix encoding/decoding or taxonomy compilation."""


def _segment_len(first_byte: int) -> Optional[int]:
    if first_byte < 0x80:
        return 1
    if first_byte < 0xC0:
        return 2
    if first_byte < 0xE0:
        return 3
    if first_byte < 0xF0:
        return 4
    if first_byte == 0xF0:
        return 5
    return None


def encode_segment(value: int) -> bytes:
    """Encode a single u32 child index as a prefix-free order-preserving varint."""
    if value < 0 or value > _U32_MAX:
        raise TaxonomyError(f"child index out of u32 range: {value}")
    if value <= _RANGE_1_MAX:
        return bytes([value])
    if value <= _RANGE_2_MAX:
        d = value - _RANGE_2_BASE
        return bytes([0x80 | (d >> 8), d & 0xFF])
    if value <= _RANGE_3_MAX:
        d = value - _RANGE_3_BASE
        return bytes([0xC0 | (d >> 16), (d >> 8) & 0xFF, d & 0xFF])
    if value <= _RANGE_4_MAX:
        d = value - _RANGE_4_BASE
        return bytes(
            [
                0xE0 | (d >> 24),
                (d >> 16) & 0xFF,
                (d >> 8) & 0xFF,
                d & 0xFF,
            ]
        )
    return bytes([0xF0]) + value.to_bytes(4, "big")


def decode_segment(data: bytes, offset: int = 0) -> tuple[int, int]:
    """Decode one varint segment starting at `offset`, returning `(value, length)`."""
    if offset >= len(data):
        raise TaxonomyError("unexpected end of prefix")
    first = data[offset]
    length = _segment_len(first)
    if length is None:
        raise TaxonomyError(f"invalid leading byte 0x{first:02x}")
    if offset + length > len(data):
        raise TaxonomyError(
            f"truncated segment: expected {length} bytes, got {len(data) - offset}"
        )
    if length == 1:
        val = first
    elif length == 2:
        d = ((first & 0x3F) << 8) | data[offset + 1]
        val = _RANGE_2_BASE + d
    elif length == 3:
        d = ((first & 0x1F) << 16) | (data[offset + 1] << 8) | data[offset + 2]
        val = _RANGE_3_BASE + d
    elif length == 4:
        d = (
            ((first & 0x0F) << 24)
            | (data[offset + 1] << 16)
            | (data[offset + 2] << 8)
            | data[offset + 3]
        )
        val = _RANGE_4_BASE + d
    else:
        raw = int.from_bytes(data[offset + 1 : offset + 5], "big")
        if raw <= _RANGE_4_MAX:
            raise TaxonomyError(f"non-canonical 5-byte encoding for {raw}")
        val = raw
    return val, length


@dataclass(frozen=True, order=True)
class PrefixCode:
    """Exact ultrametric positional prefix code matching `memory-core::taxonomy::PrefixCode`."""

    raw: bytes = b""

    @classmethod
    def root(cls) -> PrefixCode:
        return cls(b"")

    @classmethod
    def encode_path(cls, path: Iterable[int]) -> PrefixCode:
        buf = bytearray()
        for idx in path:
            buf.extend(encode_segment(int(idx)))
        return cls(bytes(buf))

    @classmethod
    def from_hex(cls, hex_str: str) -> PrefixCode:
        return cls(bytes.fromhex(hex_str))

    def is_empty(self) -> bool:
        return len(self.raw) == 0

    def as_bytes(self) -> bytes:
        return self.raw

    def to_hex(self) -> str:
        return self.raw.hex()

    def push_child(self, child_index: int) -> PrefixCode:
        return PrefixCode(self.raw + encode_segment(child_index))

    def decode_path(self) -> list[int]:
        path: list[int] = []
        pos = 0
        while pos < len(self.raw):
            val, length = decode_segment(self.raw, pos)
            path.append(val)
            pos += length
        return path

    def is_ancestor_of(self, other: PrefixCode) -> bool:
        return other.raw.startswith(self.raw)

    def depth(self) -> int:
        count = 0
        pos = 0
        while pos < len(self.raw):
            length = _segment_len(self.raw[pos])
            if length is None or pos + length > len(self.raw):
                break
            count += 1
            pos += length
        return count

    def lca(self, other: PrefixCode) -> PrefixCode:
        pos = 0
        a, b = self.raw, other.raw
        while pos < len(a) and pos < len(b):
            la = _segment_len(a[pos])
            lb = _segment_len(b[pos])
            if la is None or lb is None or la != lb:
                break
            if pos + la > len(a) or pos + lb > len(b):
                break
            if a[pos : pos + la] != b[pos : pos + lb]:
                break
            pos += la
        return PrefixCode(a[:pos])

    def subtree_range(self) -> tuple[bytes, Optional[bytes]]:
        lo = self.raw
        if not lo:
            return lo, None
        hi = bytearray(lo)
        while hi:
            last = hi.pop()
            if last < 0xFF:
                hi.append(last + 1)
                return lo, bytes(hi)
        return lo, None


@dataclass(frozen=True)
class TaxonomyNodeInput:
    """Uncompiled taxonomy node descriptor."""

    node_uuid: str
    label: str
    parent_uuid: Optional[str] = None
    secondary_parents: tuple[str, ...] = ()
    rules: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaxonomyNode:
    """Compiled taxonomy node on the Exact Ultrametric Prefix Skeleton."""

    node_uuid: str
    label: str
    parent_uuid: Optional[str]
    secondary_parents: tuple[str, ...]
    prefix: PrefixCode
    depth: int
    rules: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_uuid": self.node_uuid,
            "label": self.label,
            "parent_uuid": self.parent_uuid,
            "secondary_parents": list(self.secondary_parents),
            "prefix_hex": self.prefix.to_hex(),
            "depth": self.depth,
            "rules": self.rules,
        }


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _detect_cycles(by_id: Mapping[str, TaxonomyNodeInput]) -> None:
    state: dict[str, int] = {}
    path: list[str] = []

    def dfs(node_id: str) -> None:
        state[node_id] = 1
        path.append(node_id)
        node = by_id[node_id]
        parents: list[str] = []
        if node.parent_uuid is not None:
            parents.append(node.parent_uuid)
        parents.extend(node.secondary_parents)
        for p in parents:
            st = state.get(p, 0)
            if st == 1:
                idx = path.index(p)
                raise TaxonomyError(f"cycle detected involving nodes: {path[idx:] + [p]}")
            if st == 0:
                dfs(p)
        path.pop()
        state[node_id] = 2

    for nid in sorted(by_id.keys()):
        if state.get(nid, 0) == 0:
            dfs(nid)


def _compute_taxonomy_snapshot_id(nodes: Mapping[str, TaxonomyNode]) -> str:
    canonical_records = [
        {
            "node_uuid": n.node_uuid,
            "label": n.label,
            "parent_uuid": n.parent_uuid,
            "secondary_parents": list(n.secondary_parents),
            "prefix_hex": n.prefix.to_hex(),
            "depth": n.depth,
            "rules": n.rules,
        }
        for _, n in sorted(nodes.items(), key=lambda kv: kv[0])
    ]
    h = hashlib.sha256()
    h.update(TAXONOMY_SNAPSHOT_DOMAIN)
    h.update(_canonical_json_bytes(canonical_records))
    return h.hexdigest()


@dataclass
class TaxonomySkeleton:
    """Compiled deterministic Exact Ultrametric Prefix Skeleton."""

    taxonomy_snapshot_id: str
    has_virtual_forest_root: bool
    nodes: dict[str, TaxonomyNode]
    prefix_to_uuid: dict[PrefixCode, str]
    roots: list[str]

    @classmethod
    def compile(cls, inputs: Iterable[TaxonomyNodeInput]) -> TaxonomySkeleton:
        raw_list = list(inputs)
        if not raw_list:
            raise TaxonomyError("taxonomy cannot be empty")

        by_id: dict[str, TaxonomyNodeInput] = {}
        for item in raw_list:
            if item.node_uuid in by_id:
                raise TaxonomyError(f"duplicate taxonomy node uuid: {item.node_uuid}")
            sec = tuple(sorted(set(item.secondary_parents)))
            by_id[item.node_uuid] = TaxonomyNodeInput(
                node_uuid=item.node_uuid,
                label=item.label,
                parent_uuid=item.parent_uuid,
                secondary_parents=sec,
                rules=dict(item.rules),
            )

        for nid, node in by_id.items():
            if node.parent_uuid is not None:
                if node.parent_uuid == nid:
                    raise TaxonomyError(f"self-loop detected on node {nid!r}")
                if node.parent_uuid not in by_id:
                    raise TaxonomyError(
                        f"node {nid!r} references missing parent {node.parent_uuid!r}"
                    )
            for sp in node.secondary_parents:
                if sp == nid:
                    raise TaxonomyError(f"self-loop detected on node {nid!r}")
                if sp not in by_id:
                    raise TaxonomyError(f"node {nid!r} references missing parent {sp!r}")

        _detect_cycles(by_id)

        children: dict[str, list[str]] = {}
        roots: list[str] = []
        for nid in sorted(by_id.keys()):
            node = by_id[nid]
            if node.parent_uuid is None:
                roots.append(nid)
            else:
                children.setdefault(node.parent_uuid, []).append(nid)
        roots.sort()
        for kids in children.values():
            kids.sort()

        if not roots:
            raise TaxonomyError(f"cycle detected involving nodes: {sorted(by_id.keys())}")

        has_virtual_forest_root = len(roots) > 1
        compiled_nodes: dict[str, TaxonomyNode] = {}
        prefix_to_uuid: dict[PrefixCode, str] = {}

        stack: list[tuple[str, PrefixCode, int]] = []
        if has_virtual_forest_root:
            for idx in range(len(roots) - 1, -1, -1):
                stack.append((roots[idx], PrefixCode.encode_path([idx]), 1))
        else:
            stack.append((roots[0], PrefixCode.root(), 0))

        while stack:
            nid, prefix, depth = stack.pop()
            inp = by_id[nid]
            kids = children.get(nid, [])
            for idx in range(len(kids) - 1, -1, -1):
                stack.append((kids[idx], prefix.push_child(idx), depth + 1))
            compiled = TaxonomyNode(
                node_uuid=inp.node_uuid,
                label=inp.label,
                parent_uuid=inp.parent_uuid,
                secondary_parents=inp.secondary_parents,
                prefix=prefix,
                depth=depth,
                rules=dict(inp.rules),
            )
            prefix_to_uuid[prefix] = nid
            compiled_nodes[nid] = compiled

        if len(compiled_nodes) != len(by_id):
            unvisited = sorted(k for k in by_id if k not in compiled_nodes)
            raise TaxonomyError(f"cycle detected involving nodes: {unvisited}")

        ordered_nodes = {k: compiled_nodes[k] for k in sorted(compiled_nodes.keys())}
        snapshot_id = _compute_taxonomy_snapshot_id(ordered_nodes)
        return cls(
            taxonomy_snapshot_id=snapshot_id,
            has_virtual_forest_root=has_virtual_forest_root,
            nodes=ordered_nodes,
            prefix_to_uuid=prefix_to_uuid,
            roots=roots,
        )

    def get(self, node_uuid: str) -> Optional[TaxonomyNode]:
        return self.nodes.get(node_uuid)

    def is_ancestor(self, ancestor_id: str, descendant_id: str) -> bool:
        a = self.nodes.get(ancestor_id)
        b = self.nodes.get(descendant_id)
        if a is None or b is None:
            return False
        return a.prefix.is_ancestor_of(b.prefix)

    def lca(self, a_id: str, b_id: str) -> Optional[str]:
        a = self.nodes.get(a_id)
        b = self.nodes.get(b_id)
        if a is None or b is None:
            return None
        return self.prefix_to_uuid.get(a.prefix.lca(b.prefix))

    def depth(self, node_uuid: str) -> Optional[int]:
        n = self.nodes.get(node_uuid)
        return n.depth if n is not None else None

    def within_branch(
        self,
        branch_id: str,
        candidate_id: str,
        max_depth_delta: Optional[int] = None,
    ) -> bool:
        branch = self.nodes.get(branch_id)
        cand = self.nodes.get(candidate_id)
        if branch is None or cand is None:
            return False
        if not branch.prefix.is_ancestor_of(cand.prefix):
            return False
        if max_depth_delta is not None:
            return max(0, cand.depth - branch.depth) <= max_depth_delta
        return True

    def subtree_members(self, branch_id: str) -> list[str]:
        branch = self.nodes.get(branch_id)
        if branch is None:
            return []
        lo, hi = branch.prefix.subtree_range()
        out: list[tuple[bytes, str]] = []
        for pcode, nid in self.prefix_to_uuid.items():
            raw = pcode.raw
            if raw >= lo and (hi is None or raw < hi):
                out.append((raw, nid))
        out.sort(key=lambda item: item[0])
        return [nid for _, nid in out]

    def ancestors_root_to_leaf(self, node_id: str) -> Optional[list[TaxonomyNode]]:
        cur = self.nodes.get(node_id)
        if cur is None:
            return None
        chain = [cur]
        while cur.parent_uuid is not None:
            cur = self.nodes.get(cur.parent_uuid)
            if cur is None:
                return None
            chain.append(cur)
        chain.reverse()
        return chain

    def resolve_effective_rules(
        self,
        node_id: str,
        strictest_min_keys: Iterable[str] = (),
    ) -> Optional[dict[str, Any]]:
        chain = self.ancestors_root_to_leaf(node_id)
        if chain is None:
            return None
        strict_set = set(strictest_min_keys)
        folded: dict[str, Any] = {}
        for node in chain:
            for key, val in node.rules.items():
                if (
                    key in strict_set
                    and key in folded
                    and isinstance(folded[key], (int, float))
                    and isinstance(val, (int, float))
                ):
                    if float(val) < float(folded[key]):
                        folded[key] = val
                else:
                    folded[key] = val
        return folded


# ----------------------------------------------------------------------------
# Loaders: JSON / CSV / YAML / SKOS-RDF (Turtle & N-Triples)
# ----------------------------------------------------------------------------


def _read_text_or_path(source: Union[str, Path]) -> str:
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8")
    if "\n" not in source and len(source) < 512:
        p = Path(source)
        if p.is_file():
            return p.read_text(encoding="utf-8")
    return source


def _record_to_input(rec: Mapping[str, Any]) -> TaxonomyNodeInput:
    node_uuid = str(rec.get("node_uuid") or rec.get("id") or "").strip()
    if not node_uuid:
        raise TaxonomyError("taxonomy record missing 'node_uuid' or 'id'")
    label = str(rec.get("label") or rec.get("prefLabel") or node_uuid)
    raw_parent = rec.get("parent_uuid") if "parent_uuid" in rec else rec.get("parent")
    parent_uuid = str(raw_parent).strip() if raw_parent not in (None, "") else None
    sec_raw = rec.get("secondary_parents") or []
    if isinstance(sec_raw, str):
        sec = tuple(s.strip() for s in sec_raw.split("|") if s.strip())
    else:
        sec = tuple(str(s).strip() for s in sec_raw if str(s).strip())
    rules_raw = rec.get("rules") or {}
    if isinstance(rules_raw, str):
        rules = json.loads(rules_raw) if rules_raw.strip() else {}
    else:
        rules = dict(rules_raw)
    return TaxonomyNodeInput(
        node_uuid=node_uuid,
        label=label,
        parent_uuid=parent_uuid,
        secondary_parents=sec,
        rules=rules,
    )


def load_taxonomy_json(source: Union[str, Path]) -> list[TaxonomyNodeInput]:
    """Load taxonomy nodes from a JSON file path or JSON string."""
    raw = json.loads(_read_text_or_path(source))
    items = raw["nodes"] if isinstance(raw, dict) and "nodes" in raw else raw
    if not isinstance(items, list):
        raise TaxonomyError("JSON taxonomy must be a list of nodes or {'nodes': [...]}")
    return [_record_to_input(item) for item in items]


def load_taxonomy_csv(source: Union[str, Path]) -> list[TaxonomyNodeInput]:
    """Load taxonomy nodes from CSV (`node_uuid`/`id`, `label`, `parent_uuid`/`parent`)."""
    text = _read_text_or_path(source)
    reader = csv.DictReader(io.StringIO(text))
    out: list[TaxonomyNodeInput] = []
    for row in reader:
        rec: dict[str, Any] = dict(row)
        if "rules_json" in rec and "rules" not in rec:
            rec["rules"] = rec["rules_json"]
        out.append(_record_to_input(rec))
    return out


def _parse_simple_yaml_nodes(text: str) -> list[dict[str, Any]]:
    """Zero-dependency fallback parser for simple list-of-mappings YAML taxonomies."""
    items: list[dict[str, Any]] = []
    current: Optional[dict[str, Any]] = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.lstrip()
        if stripped == "nodes:":
            continue
        if stripped.startswith("- "):
            if current is not None:
                items.append(current)
            current = {}
            rest = stripped[2:].strip()
            if ":" in rest:
                k, v = rest.split(":", 1)
                current[k.strip()] = _parse_yaml_scalar(v.strip())
        elif current is not None and ":" in stripped:
            k, v = stripped.split(":", 1)
            current[k.strip()] = _parse_yaml_scalar(v.strip())
    if current is not None:
        items.append(current)
    return items


def _parse_yaml_scalar(val: str) -> Any:
    if val in ("", "null", "Null", "NULL", "~"):
        return None
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part.strip()) for part in inner.split(",")]
    if val.startswith("{") and val.endswith("}"):
        return json.loads(val)
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def load_taxonomy_yaml(source: Union[str, Path]) -> list[TaxonomyNodeInput]:
    """Load taxonomy nodes from YAML (uses PyYAML if installed, else built-in parser)."""
    text = _read_text_or_path(source)
    try:
        import yaml  # type: ignore[import-not-found]

        data = yaml.safe_load(text)
        items = data["nodes"] if isinstance(data, dict) and "nodes" in data else data
    except ImportError:
        items = _parse_simple_yaml_nodes(text)
    if not isinstance(items, list):
        raise TaxonomyError("YAML taxonomy must contain a list of nodes")
    return [_record_to_input(item) for item in items]


_SKOS_BROADER = "http://www.w3.org/2004/02/skos/core#broader"
_SKOS_NARROWER = "http://www.w3.org/2004/02/skos/core#narrower"
_SKOS_PREF_LABEL = "http://www.w3.org/2004/02/skos/core#prefLabel"
_RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
_RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
_SKOS_CONCEPT = "http://www.w3.org/2004/02/skos/core#Concept"

_PREFIX_DECL_RE = re.compile(
    r"^\s*(?:@prefix|PREFIX)\s+([A-Za-z0-9_-]*):\s*<([^>]+)>\s*\.?\s*$",
    re.IGNORECASE,
)


def _expand_rdf_term(token: str, prefixes: Mapping[str, str]) -> str:
    token = token.strip()
    if token == "a":
        return _RDF_TYPE
    if token.startswith("<") and token.endswith(">"):
        return token[1:-1]
    if token.startswith('"'):
        # Extract literal string value, dropping @lang or ^^datatype
        m = re.match(r'^"((?:\\.|[^"\\])*)"', token)
        if m:
            return m.group(1).replace('\\"', '"').replace("\\\\", "\\")
    if ":" in token:
        pfx, local = token.split(":", 1)
        if pfx in prefixes:
            return prefixes[pfx] + local
    return token


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    in_iri = False
    escape = False
    for ch in text:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if in_quotes:
            buf.append(ch)
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_quotes = False
            continue
        if in_iri:
            buf.append(ch)
            if ch == ">":
                in_iri = False
            continue
        if ch == '"':
            in_quotes = True
            buf.append(ch)
        elif ch == "<":
            in_iri = True
            buf.append(ch)
        elif ch == sep:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_rdf_triples_builtin(text: str) -> list[tuple[str, str, str]]:
    """Zero-dependency Turtle / N-Triples parser supporting SKOS vocabularies."""
    prefixes: dict[str, str] = {
        "skos": "http://www.w3.org/2004/02/skos/core#",
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    }
    body_lines: list[str] = []
    for raw in text.splitlines():
        # Strip comments outside quotes / IRIs
        line = _strip_turtle_comment(raw).strip()
        if not line:
            continue
        m = _PREFIX_DECL_RE.match(line)
        if m:
            prefixes[m.group(1)] = m.group(2)
            continue
        body_lines.append(line)

    body = " ".join(body_lines)
    triples: list[tuple[str, str, str]] = []
    for stmt in _split_top_level(body, "."):
        if not stmt:
            continue
        # Subject is the first token
        subj_tok, rest = _pop_first_rdf_token(stmt)
        if not subj_tok or not rest:
            continue
        subj = _expand_rdf_term(subj_tok, prefixes)
        for po_group in _split_top_level(rest, ";"):
            if not po_group:
                continue
            pred_tok, obj_list_str = _pop_first_rdf_token(po_group)
            if not pred_tok or not obj_list_str:
                continue
            pred = _expand_rdf_term(pred_tok, prefixes)
            for obj_tok in _split_top_level(obj_list_str, ","):
                if not obj_tok:
                    continue
                obj = _expand_rdf_term(obj_tok, prefixes)
                triples.append((subj, pred, obj))
    return triples


def _strip_turtle_comment(line: str) -> str:
    in_quotes = False
    in_iri = False
    escape = False
    for idx, ch in enumerate(line):
        if escape:
            escape = False
            continue
        if in_quotes:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_quotes = False
            continue
        if in_iri:
            if ch == ">":
                in_iri = False
            continue
        if ch == '"':
            in_quotes = True
        elif ch == "<":
            in_iri = True
        elif ch == "#":
            return line[:idx]
    return line


def _pop_first_rdf_token(text: str) -> tuple[str, str]:
    s = text.lstrip()
    if not s:
        return "", ""
    if s.startswith("<"):
        end = s.find(">")
        if end == -1:
            return s, ""
        return s[: end + 1], s[end + 1 :].strip()
    if s.startswith('"'):
        escape = False
        for idx in range(1, len(s)):
            ch = s[idx]
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                # Consume optional @lang or ^^datatype
                end = idx + 1
                while end < len(s) and not s[end].isspace():
                    end += 1
                return s[:end], s[end:].strip()
        return s, ""
    parts = s.split(None, 1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1].strip()


def _iri_short_id(iri: str) -> str:
    if "#" in iri:
        return iri.rsplit("#", 1)[1]
    if "/" in iri:
        return iri.rstrip("/").rsplit("/", 1)[1]
    return iri


def load_taxonomy_skos(
    source: Union[str, Path],
    *,
    rdf_format: str = "turtle",
    short_ids: bool = True,
) -> list[TaxonomyNodeInput]:
    """Load a SKOS taxonomy from Turtle or N-Triples RDF.

    Uses `pyoxigraph` when installed and falls back cleanly to the built-in
    zero-dependency SKOS Turtle/N-Triples parser otherwise.
    """
    text = _read_text_or_path(source)
    triples: list[tuple[str, str, str]] = []
    used_oxigraph = False
    try:
        import pyoxigraph  # type: ignore[import-not-found]

        fmt_map = {
            "turtle": pyoxigraph.RdfFormat.TURTLE,
            "ttl": pyoxigraph.RdfFormat.TURTLE,
            "nt": pyoxigraph.RdfFormat.N_TRIPLES,
            "ntriples": pyoxigraph.RdfFormat.N_TRIPLES,
        }
        fmt = fmt_map.get(rdf_format.lower(), pyoxigraph.RdfFormat.TURTLE)
        for quad in pyoxigraph.parse(input=text.encode("utf-8"), format=fmt):
            s = quad.subject.value
            p = quad.predicate.value
            o = quad.object.value
            triples.append((s, p, o))
        used_oxigraph = True
    except ImportError:
        pass

    if not used_oxigraph:
        triples = _parse_rdf_triples_builtin(text)

    concepts: set[str] = set()
    labels: dict[str, str] = {}
    broader_map: dict[str, list[str]] = {}

    for s, p, o in triples:
        if p == _RDF_TYPE and o == _SKOS_CONCEPT:
            concepts.add(s)
        elif p == _SKOS_PREF_LABEL:
            concepts.add(s)
            labels[s] = o
        elif p == _RDFS_LABEL:
            concepts.add(s)
            labels.setdefault(s, o)
        elif p == _SKOS_BROADER:
            concepts.add(s)
            concepts.add(o)
            broader_map.setdefault(s, []).append(o)
        elif p == _SKOS_NARROWER:
            concepts.add(s)
            concepts.add(o)
            broader_map.setdefault(o, []).append(s)

    if not concepts:
        raise TaxonomyError("no SKOS concepts found in RDF input")

    def norm_id(iri: str) -> str:
        return _iri_short_id(iri) if short_ids else iri

    inputs: list[TaxonomyNodeInput] = []
    for iri in sorted(concepts):
        parents = sorted(set(broader_map.get(iri, [])))
        primary = norm_id(parents[0]) if parents else None
        secondary = tuple(norm_id(p) for p in parents[1:])
        nid = norm_id(iri)
        inputs.append(
            TaxonomyNodeInput(
                node_uuid=nid,
                label=labels.get(iri, nid),
                parent_uuid=primary,
                secondary_parents=secondary,
            )
        )
    return inputs


# ----------------------------------------------------------------------------
# Taxonomy Bundle v1 Compiler & Oracle Auditor
# ----------------------------------------------------------------------------


def auto_scale_for_depth(max_depth: int) -> float:
    """Choose a safe per-edge Sarkar tangent scale so deep trees avoid float64 boundary saturation."""
    if max_depth <= 1:
        return 0.25
    # Keep max embedded radius strictly < 0.99 with wide float64 headroom.
    return max(0.05, min(0.22, 0.72 / float(max_depth)))


@dataclass
class TaxonomyBundleV1:
    """`taxonomy_bundle_v1`: Exact Ultrametric Prefix Skeleton + Sarkar c=1.0 Lorentz coordinates."""

    schema_version: str
    taxonomy_snapshot_id: str
    skeleton: TaxonomySkeleton
    dim: int
    scale: float
    seed: int
    curvature: float
    poincare_coords: dict[str, list[float]]
    lorentz_coords: dict[str, list[float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "taxonomy_snapshot_id": self.taxonomy_snapshot_id,
            "has_virtual_forest_root": self.skeleton.has_virtual_forest_root,
            "roots": list(self.skeleton.roots),
            "geometry": {
                "model": "lorentz",
                "curvature": self.curvature,
                "dim": self.dim,
                "lorentz_dim": self.dim + 1,
                "scale": self.scale,
                "seed": self.seed,
            },
            "nodes": [
                {
                    **node.to_dict(),
                    "poincare": self.poincare_coords[nid],
                    "lorentz": self.lorentz_coords[nid],
                }
                for nid, node in sorted(self.skeleton.nodes.items())
            ],
        }

    def write_json(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return out_path


def compile_taxonomy_bundle(
    inputs: Iterable[TaxonomyNodeInput],
    *,
    dim: int = 64,
    scale: Optional[float] = None,
    seed: int = 0,
) -> TaxonomyBundleV1:
    """Compile raw taxonomy inputs into a deterministic `taxonomy_bundle_v1`."""
    skeleton = TaxonomySkeleton.compile(inputs)
    max_depth = max((n.depth for n in skeleton.nodes.values()), default=0)
    chosen_scale = auto_scale_for_depth(max_depth) if scale is None else float(scale)

    parent_map = {nid: node.parent_uuid for nid, node in skeleton.nodes.items()}
    corpus = TreeCorpus.from_parent_map(parent_map)
    poincare_raw = sarkar_construct(corpus, dim=dim, scale=chosen_scale, seed=seed)
    lorentz_raw = poincare_to_lorentz(poincare_raw)

    poincare_coords: dict[str, list[float]] = {}
    lorentz_coords: dict[str, list[float]] = {}
    for idx, nid in enumerate(corpus.node_ids):
        p_row = poincare_raw[idx]
        l_row = lorentz_raw[idx]
        poincare_coords[nid] = [float(v) for v in p_row]
        lorentz_coords[nid] = [float(v) for v in l_row]

    return TaxonomyBundleV1(
        schema_version="taxonomy_bundle_v1",
        taxonomy_snapshot_id=skeleton.taxonomy_snapshot_id,
        skeleton=skeleton,
        dim=dim,
        scale=chosen_scale,
        seed=seed,
        curvature=1.0,
        poincare_coords=poincare_coords,
        lorentz_coords=lorentz_coords,
    )


@dataclass(frozen=True)
class TreeAuditReport:
    """Oracle fidelity report for a compiled `taxonomy_bundle_v1`."""

    n_nodes: int
    max_depth: int
    max_radius: float
    lorentz_hyperboloid_max_err: float
    poincare_lorentz_max_diff: float
    ancestor_oracle_recall: float
    mean_distortion: float
    prefix_ancestor_exactness: float
    prefix_lca_exactness: float


def _ground_truth_ancestors(skeleton: TaxonomySkeleton, nid: str) -> list[str]:
    chain: list[str] = []
    cur: Optional[str] = nid
    while cur is not None:
        chain.append(cur)
        cur = skeleton.nodes[cur].parent_uuid
    return chain


def _ground_truth_lca(skeleton: TaxonomySkeleton, a: str, b: str) -> Optional[str]:
    anc_a = set(_ground_truth_ancestors(skeleton, a))
    for node in _ground_truth_ancestors(skeleton, b):
        if node in anc_a:
            return node
    return None


def _tree_distance(skeleton: TaxonomySkeleton, a: str, b: str) -> int:
    lca = _ground_truth_lca(skeleton, a, b)
    if lca is None:
        return skeleton.nodes[a].depth + skeleton.nodes[b].depth
    return (skeleton.nodes[a].depth - skeleton.nodes[lca].depth) + (
        skeleton.nodes[b].depth - skeleton.nodes[lca].depth
    )


def audit_tree(
    bundle: TaxonomyBundleV1,
    *,
    sample_pairs: int = 400,
    seed: int = 0,
) -> TreeAuditReport:
    """Audit a compiled `taxonomy_bundle_v1` against `_hypmath.py` and exact tree truth.

    Measures:
      - `lorentz_hyperboloid_max_err`: max |<u, u>_L + 1| across all nodes.
      - `poincare_lorentz_max_diff`: max |d_P(x, y) - d_L(phi(x), phi(y))| over sampled pairs.
      - `ancestor_oracle_recall`: fraction of non-root nodes whose true parent is the
        unique closest node in Lorentz geodesic distance among all strictly-shallower
        nodes (`depth(q) < depth(u)`).
      - `mean_distortion`: mean normalized relative distortion across sampled pairs.
      - `prefix_ancestor_exactness`: exact agreement between `PrefixCode.is_ancestor_of`
        and ground-truth tree ancestry over all sampled pairs.
      - `prefix_lca_exactness`: exact agreement between `PrefixCode.lca` and ground-truth
        tree LCA over all sampled pairs.
    """
    skeleton = bundle.skeleton
    nids = sorted(skeleton.nodes.keys())
    n = len(nids)
    max_depth = max((skeleton.nodes[nid].depth for nid in nids), default=0)

    p_rows = [bundle.poincare_coords[nid] for nid in nids]
    l_rows = [bundle.lorentz_coords[nid] for nid in nids]

    radii = [float(r) for r in _hypmath.radial_norm(p_rows)]
    max_radius = max(radii) if radii else 0.0

    minkowski_self = [float(v) for v in _hypmath.lorentz_product(l_rows, l_rows)]
    lorentz_err = max((abs(v + 1.0) for v in minkowski_self), default=0.0)

    # Geometric ancestor oracle recall: for each non-root node u, check whether its
    # true parent is the closest node in Lorentz distance among all nodes with depth < depth(u).
    idx_by_id = {nid: idx for idx, nid in enumerate(nids)}
    depths = [skeleton.nodes[nid].depth for nid in nids]
    non_roots = [idx for idx, nid in enumerate(nids) if skeleton.nodes[nid].parent_uuid is not None]

    hits = 0
    for u_idx in non_roots:
        u_id = nids[u_idx]
        u_depth = depths[u_idx]
        true_parent_id = skeleton.nodes[u_id].parent_uuid
        assert true_parent_id is not None
        p_idx = idx_by_id[true_parent_id]
        shallower = [q_idx for q_idx in range(n) if depths[q_idx] < u_depth]
        u_vec = l_rows[u_idx]
        cand_vecs = [l_rows[q_idx] for q_idx in shallower]
        dists = [float(d) for d in _hypmath.lorentz_dist([u_vec] * len(shallower), cand_vecs)]
        best_q = shallower[min(range(len(shallower)), key=lambda i: dists[i])]
        if best_q == p_idx:
            hits += 1
    ancestor_recall = (hits / len(non_roots)) if non_roots else 1.0

    # Pairwise audit: isometric agreement, distortion, and discrete prefix exactness.
    rng = random.Random(seed)
    pairs: list[tuple[int, int]] = []
    if n <= 30:
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((i, j))
    else:
        seen_pairs: set[tuple[int, int]] = set()
        # Always include parent-child pairs plus random pairs up to sample_pairs.
        for u_idx in non_roots[: min(len(non_roots), sample_pairs // 2)]:
            p_idx = idx_by_id[skeleton.nodes[nids[u_idx]].parent_uuid]  # type: ignore[index]
            pair = (min(u_idx, p_idx), max(u_idx, p_idx))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                pairs.append(pair)
        attempts = 0
        while len(pairs) < sample_pairs and attempts < sample_pairs * 10:
            attempts += 1
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i == j:
                continue
            pair = (min(i, j), max(i, j))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                pairs.append(pair)

    if pairs:
        px = [p_rows[i] for i, _ in pairs]
        py = [p_rows[j] for _, j in pairs]
        lx = [l_rows[i] for i, _ in pairs]
        ly = [l_rows[j] for _, j in pairs]
        dp = [float(d) for d in _hypmath.poincare_distance(px, py, c=1.0)]
        dl = [float(d) for d in _hypmath.lorentz_dist(lx, ly)]
        poincare_lorentz_max_diff = max(abs(a - b) for a, b in zip(dp, dl))

        ratios: list[float] = []
        anc_exact = 0
        lca_exact = 0
        for (i, j), d_hyp in zip(pairs, dl):
            a_id, b_id = nids[i], nids[j]
            d_tree = _tree_distance(skeleton, a_id, b_id)
            if d_tree > 0:
                ratios.append(d_hyp / float(d_tree))

            gt_ab = a_id in _ground_truth_ancestors(skeleton, b_id)
            gt_ba = b_id in _ground_truth_ancestors(skeleton, a_id)
            if skeleton.is_ancestor(a_id, b_id) == gt_ab and skeleton.is_ancestor(b_id, a_id) == gt_ba:
                anc_exact += 1

            if skeleton.lca(a_id, b_id) == _ground_truth_lca(skeleton, a_id, b_id):
                lca_exact += 1

        if ratios:
            median_ratio = sorted(ratios)[len(ratios) // 2]
            if median_ratio > 0:
                mean_distortion = sum(abs(r / median_ratio - 1.0) for r in ratios) / len(ratios)
            else:
                mean_distortion = 0.0
        else:
            mean_distortion = 0.0
        prefix_ancestor_exactness = anc_exact / len(pairs)
        prefix_lca_exactness = lca_exact / len(pairs)
    else:
        poincare_lorentz_max_diff = 0.0
        mean_distortion = 0.0
        prefix_ancestor_exactness = 1.0
        prefix_lca_exactness = 1.0

    return TreeAuditReport(
        n_nodes=n,
        max_depth=max_depth,
        max_radius=max_radius,
        lorentz_hyperboloid_max_err=lorentz_err,
        poincare_lorentz_max_diff=poincare_lorentz_max_diff,
        ancestor_oracle_recall=ancestor_recall,
        mean_distortion=mean_distortion,
        prefix_ancestor_exactness=prefix_ancestor_exactness,
        prefix_lca_exactness=prefix_lca_exactness,
    )
