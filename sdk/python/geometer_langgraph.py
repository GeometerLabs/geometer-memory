"""Zero-dependency LangGraph Store integration for Geometer Memory (`GeometerLangGraphStore`).

Purpose:
    Implements the LangGraph ``BaseStore`` duck-typed interface (``put``, ``get``,
    ``search``, ``delete``, ``list_namespaces``, ``batch``, plus async ``aput``,
    ``aget``, ``asearch``, ``adelete``, ``alist_namespaces``, ``abatch``) and
    Geometer-native safety methods (``recall_with_receipt``, ``prepare_action``,
    ``commit_action``, ``reconcile_action``, ``forget_subject``, ``verify_receipt``)
    using only the Python 3.9+ standard library.

Why:
    Gives LangGraph agents epistemic memory with strict namespace/tenant isolation,
    ``agent ∩ user`` ACL enforcement, epistemic plane protection (agent writes default
    to ``observation``/``experience`` and can never silently overwrite ``world``
    policies), signed ``ContextReceipt`` metadata on every read, action precondition
    pinning, and verifiable cryptographic erasure — in both HTTP server mode and
    zero-socket local CLI/stdio MCP mode.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Tuple, Union

from geometerdb import (
    AskResult,
    CheckedAction,
    CommittedAction,
    Fact,
    GeometerDB,
    GeometerDBError,
    ProposalResult,
    RequireSpec,
    VerifyReport,
)

Namespace = Tuple[str, ...]

_ENVELOPE_MARKER = "__geometer_lg__"
_VALID_PLANES = frozenset({"world", "experience", "observation", "opinion"})
_AGENT_WRITABLE_PLANES = frozenset({"experience", "observation", "opinion"})
_PROTECTED_PREFIXES = ("taxonomy.", "rbac.", "pricing.", "billing.", "policy.", "procedure.")


class GeometerWriteQuarantinedError(PermissionError):
    """Raised when an agent write targets ``world`` or a protected predicate and is quarantined.

    Inherits from ``PermissionError`` so standard LangGraph callers fail closed while
    Geometer-aware callers can inspect ``quarantine_id``, ``disposition``, and ``reason_code``.
    """

    def __init__(
        self,
        message: str,
        *,
        disposition: str = "quarantined",
        reason_code: str = "ERR_WORLD_WRITE_BLOCKED",
        quarantine_id: Optional[str] = None,
        proposal: Optional[ProposalResult] = None,
    ) -> None:
        super().__init__(message)
        self.disposition = disposition
        self.reason_code = reason_code
        self.quarantine_id = quarantine_id
        self.proposal = proposal


@dataclass(frozen=True)
class MappedScope:
    """Resolved Geometer tenant, taxonomy branch cone, subject scope, and namespace tuple."""

    tenant: str
    namespace: Namespace
    branch: str
    user_id: Optional[str]


@dataclass(frozen=True)
class Item:
    """LangGraph-compatible store item carrying Geometer epistemic provenance and ContextReceipt."""

    value: dict[str, Any]
    key: str
    namespace: Namespace
    created_at: datetime
    updated_at: datetime
    fact_id: str = ""
    epistemic_plane: str = "observation"
    authority_rank: int = 1
    official: bool = False
    provenance_hash: Optional[str] = None
    valid_from_ms: Optional[int] = None
    valid_until_ms: Optional[int] = None
    receipt: dict[str, Any] = field(default_factory=dict)
    verifying_key_hex: str = ""
    permission_to_act: bool = False

    def dict(self) -> dict[str, Any]:
        return {
            "namespace": list(self.namespace),
            "key": self.key,
            "value": self.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "fact_id": self.fact_id,
            "epistemic_plane": self.epistemic_plane,
            "authority_rank": self.authority_rank,
            "official": self.official,
            "provenance_hash": self.provenance_hash,
            "receipt": self.receipt,
            "permission_to_act": self.permission_to_act,
        }


@dataclass(frozen=True)
class SearchItem(Item):
    """LangGraph-compatible search result item with optional relevance score."""

    score: Optional[float] = None


class ReceiptedSearchResult(list):
    """``list[SearchItem]`` subclass that also attaches the signed ``ContextReceipt``."""

    def __init__(
        self,
        items: Iterable[SearchItem] = (),
        *,
        receipt: Optional[Mapping[str, Any]] = None,
        verifying_key_hex: str = "",
        permission_to_act: bool = False,
    ) -> None:
        super().__init__(items)
        self.receipt: dict[str, Any] = dict(receipt or {})
        self.verifying_key_hex: str = verifying_key_hex
        self.permission_to_act: bool = permission_to_act


@dataclass(frozen=True)
class RecallWithReceipt:
    """Explicit Geometer-native recall envelope reinforcing ``remembering != permission to act``."""

    facts: list[Fact]
    receipt: dict[str, Any]
    verifying_key_hex: str
    permission_to_act: bool = False
    permission_notice: str = (
        "Remembering is not permission to act. Call prepare_action to pin live "
        "authoritative world preconditions before executing external side effects."
    )


def _ms_to_datetime(ts_ms: Optional[int]) -> datetime:
    if ts_ms is None or ts_ms <= 0:
        return datetime.now(timezone.utc)
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _validate_namespace(namespace: Sequence[str]) -> Namespace:
    if isinstance(namespace, str):
        raise ValueError("namespace must be a tuple/sequence of non-empty strings, not a bare str")
    out: list[str] = []
    for seg in namespace:
        if not isinstance(seg, str) or not seg.strip() or any(ord(c) < 32 for c in seg):
            raise ValueError(f"Invalid namespace segment: {seg!r}")
        if "/" in seg or ".." in seg:
            raise ValueError(f"Namespace segment cannot contain '/' or '..': {seg!r}")
        out.append(seg.strip())
    if not out:
        raise ValueError("namespace must contain at least one segment")
    return tuple(out)


def _validate_key(key: str) -> str:
    if not isinstance(key, str) or not key.strip() or any(ord(c) < 32 for c in key):
        raise ValueError(f"Invalid key: {key!r}")
    return key.strip()


def map_namespace_tuple(
    namespace: Sequence[str],
    *,
    default_tenant: str = "default",
    bound_user_id: Optional[str] = None,
    explicit_user_id: Optional[str] = None,
    tenant_in_namespace: bool = False,
    default_branch: str = "org",
) -> MappedScope:
    """Map a LangGraph namespace tuple onto Geometer tenant, branch cone, and ``agent ∩ user`` scope.

    Supports:
    - ``tenant_in_namespace=True``: first segment is tenant ID; fails closed on cross-tenant access.
    - ``user:<id>`` / ``subject:<id>`` / ``customer:<id>`` segments: intersected with ``bound_user_id``.
    - Remaining segments map onto the Geometer taxonomy branch cone.
    """
    ns = _validate_namespace(namespace)
    segments = list(ns)

    tenant = default_tenant
    if tenant_in_namespace:
        tenant = segments.pop(0)
        if tenant != default_tenant:
            raise PermissionError(
                f"Cross-tenant access denied: namespace tenant '{tenant}' != store tenant '{default_tenant}'"
            )

    ns_user: Optional[str] = None
    branch_segments: list[str] = []
    for seg in segments:
        lower = seg.lower()
        if lower.startswith(("user:", "subject:", "customer:")):
            extracted = seg.split(":", 1)[1].strip()
            if not extracted:
                raise ValueError(f"Empty subject segment in namespace: {seg!r}")
            if ns_user is not None and ns_user != extracted:
                raise PermissionError(
                    f"Conflicting subject scopes in namespace: '{ns_user}' vs '{extracted}'"
                )
            ns_user = extracted
        else:
            branch_segments.append(seg)

    # Strict agent ∩ user intersection across bound_user_id, explicit_user_id, and namespace user.
    effective_user = bound_user_id
    for candidate in (explicit_user_id, ns_user):
        if candidate is None:
            continue
        if effective_user is not None and effective_user != candidate:
            raise PermissionError(
                f"Delegated user scope conflict (agent ∩ user): '{effective_user}' != '{candidate}'"
            )
        effective_user = candidate

    branch = branch_segments[0] if branch_segments else default_branch
    return MappedScope(
        tenant=tenant,
        namespace=ns,
        branch=branch,
        user_id=effective_user,
    )


def _namespace_entity(namespace: Namespace) -> str:
    return "lg:" + "/".join(namespace)


def _key_predicate(key: str) -> str:
    if "." in key:
        return key
    return f"lg.{key}"


def _is_protected_predicate(predicate: str) -> bool:
    lower = predicate.lower()
    return any(lower.startswith(prefix) for prefix in _PROTECTED_PREFIXES)


def _namespace_matches_prefix(namespace: Namespace, prefix: Namespace) -> bool:
    return len(namespace) >= len(prefix) and namespace[: len(prefix)] == prefix


def _filter_matches(value: Mapping[str, Any], flt: Optional[Mapping[str, Any]]) -> bool:
    if not flt:
        return True
    for k, expected in flt.items():
        if k not in value:
            return False
        actual = value[k]
        if isinstance(expected, Mapping):
            for op, target in expected.items():
                if op == "$eq" and actual != target:
                    return False
                elif op == "$ne" and actual == target:
                    return False
                elif op == "$gt" and not (actual > target):
                    return False
                elif op == "$gte" and not (actual >= target):
                    return False
                elif op == "$lt" and not (actual < target):
                    return False
                elif op == "$lte" and not (actual <= target):
                    return False
                elif op == "$in" and actual not in target:
                    return False
        elif actual != expected:
            return False
    return True


def _resolve_mcp_binary(binary: Optional[str] = None) -> list[str]:
    """Locate ``geomem-mcp`` (preferred) or ``geometerdb`` binary for local CLI/stdio mode."""
    if binary:
        name = Path(binary).name
        if "geomem-mcp" in name or "geomem_mcp" in name:
            return [binary]
        return [binary, "mcp"]

    env_mcp = os.environ.get("GEOMEM_MCP_BIN")
    if env_mcp:
        return [env_mcp]

    env_db = os.environ.get("GEOMETER_MEMORY_BIN") or os.environ.get("GEOMETERDB_BIN")
    if env_db:
        sibling = Path(env_db).resolve().parent / "geomem-mcp"
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return [str(sibling)]
        return [env_db, "mcp"]

    found_mcp = shutil.which("geomem-mcp")
    if found_mcp:
        return [found_mcp]
    found_db = shutil.which("geometerdb")
    if found_db:
        return [found_db, "mcp"]
    raise FileNotFoundError(
        "Install `geomem-mcp` / `geometerdb` or set GEOMEM_MCP_BIN / GEOMETERDB_BIN."
    )


class _StdioMcpClient:
    """Zero-socket embedded client speaking MCP JSON-RPC 2.0 to ``geomem-mcp`` over stdio pipes."""

    def __init__(
        self,
        db_path: str,
        *,
        agent_id: str,
        tenant: str = "default",
        admin: bool = False,
        binary: Optional[str] = None,
    ) -> None:
        self._agent_id = agent_id
        self._admin = admin
        self._tenant = tenant
        self._db_path = db_path
        self._lock = threading.Lock()
        self._next_id = 1
        self._verifying_key_hex = ""
        self._temp_dir: Optional[tempfile.TemporaryDirectory] = None

        cmd = _resolve_mcp_binary(binary)
        self._binary = cmd[0]
        args = [*cmd, "--db", db_path, "--tenant", tenant, "--agent", agent_id]
        if admin:
            args.append("--admin")

        env = {k: v for k, v in os.environ.items() if k != "GEOMETERDB_POSTGRES_URL"}
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        # Perform MCP handshake and load verifying key resource.
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "geometer-langgraph", "version": "0.2.0"},
            },
        )
        self._notify("notifications/initialized", {})
        key_res = self._rpc("resources/read", {"uri": "geomem://verify-key"})
        key_doc = json.loads(key_res["contents"][0]["text"])
        self._verifying_key_hex = str(key_doc.get("verifying_key_hex", ""))

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        frame = json.dumps({"jsonrpc": "2.0", "method": method, "params": params})
        self._proc.stdin.write(frame + "\n")
        self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            assert self._proc.stdin is not None and self._proc.stdout is not None
            req_id = self._next_id
            self._next_id += 1
            frame = json.dumps(
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            )
            self._proc.stdin.write(frame + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                err_out = self._proc.stderr.read() if self._proc.stderr else ""
                raise GeometerDBError(0, f"geomem-mcp exited unexpectedly: {err_out.strip()}")
            resp = json.loads(line)
            if "error" in resp:
                err = resp["error"]
                raise GeometerDBError(400, f"MCP error {err.get('code')}: {err.get('message')}")
            return dict(resp.get("result") or {})

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        text = ""
        content = res.get("content") or []
        if content and isinstance(content[0], Mapping):
            text = str(content[0].get("text", ""))
        if res.get("isError"):
            status = 403 if ("denied" in text.lower() or "unavailable" in text.lower() or "forbidden" in text.lower()) else 400
            raise GeometerDBError(status, text)
        return json.loads(text) if text else {}

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                self._proc.wait(timeout=3)
        for stream in (self._proc.stdout, self._proc.stderr):
            if stream:
                stream.close()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    @property
    def verifying_key_hex(self) -> str:
        return self._verifying_key_hex

    def ask(
        self,
        agent: str,
        question: str,
        *,
        customer: Optional[str] = None,
        branch: Optional[str] = None,
        top_k: Optional[int] = None,
        planes: Optional[Sequence[str]] = None,
        min_authority: Optional[Union[int, str]] = None,
    ) -> AskResult:
        args: dict[str, Any] = {"question": question}
        if self._admin:
            args["agent"] = agent
        if customer is not None:
            args["customer"] = customer
        if branch is not None:
            args["branch"] = branch
        if top_k is not None:
            args["top_k"] = top_k
        if planes is not None:
            args["planes"] = list(planes)
        if min_authority is not None:
            args["min_authority"] = min_authority
        data = self._call_tool("memory_recall", args)
        return AskResult.from_dict(data)

    def propose_write(
        self,
        agent: str,
        entity: str,
        predicate: str,
        value: Any,
        source: str,
        *,
        customer: Optional[str] = None,
        branch: Optional[str] = None,
        official: Optional[bool] = None,
        plane: Optional[str] = None,
    ) -> ProposalResult:
        args: dict[str, Any] = {
            "entity": entity,
            "predicate": predicate,
            "value": value,
            "source": source,
        }
        if self._admin:
            args["agent"] = agent
        if customer is not None:
            args["customer"] = customer
        if branch is not None:
            args["branch"] = branch
        if plane is not None:
            args["plane"] = plane
        elif official is True:
            args["plane"] = "world"
        data = self._call_tool("memory_record", args)
        return ProposalResult.from_dict(data)

    def put_fact(
        self,
        entity: str,
        predicate: str,
        value: Any,
        *,
        official: Optional[bool] = None,
        source: Optional[str] = None,
        customer: Optional[str] = None,
        branch: Optional[str] = None,
        search_text: Optional[str] = None,
        valid_until_ms: Optional[int] = None,
    ) -> Fact:
        args: dict[str, Any] = {
            "entity": entity,
            "predicate": predicate,
            "value": value,
        }
        if official is not None:
            args["official"] = official
        if source is not None:
            args["source"] = source
        if customer is not None:
            args["customer"] = customer
        if branch is not None:
            args["branch"] = branch
        if search_text is not None:
            args["search_text"] = search_text
        if valid_until_ms is not None:
            args["valid_until_ms"] = valid_until_ms
        data = self._call_tool("geometerdb_put_fact", args)
        return Fact.from_dict(data.get("fact", data))

    def allow(
        self,
        agent: str,
        *,
        branch: Optional[str] = None,
        customer: Optional[str] = None,
        admin: Optional[bool] = None,
    ) -> int:
        args: dict[str, Any] = {"agent": agent}
        if branch is not None:
            args["branch"] = branch
        if customer is not None:
            args["customer"] = customer
        if admin is not None:
            args["admin"] = admin
        data = self._call_tool("geometerdb_allow", args)
        return int(data["acl_revision"])

    def check_action(
        self,
        agent: str,
        action: str,
        *,
        customer: Optional[str] = None,
        branch: Optional[str] = None,
        ask: Optional[str] = None,
        targets: Optional[Sequence[str]] = None,
        require: Optional[Sequence[Union[RequireSpec, Mapping[str, Any]]]] = None,
        args: Any = None,
        idempotency_key: Optional[str] = None,
        ttl_ms: Optional[int] = None,
        rules: Optional[Sequence[Mapping[str, Any]]] = None,
        enforcement: Optional[str] = None,
        reject_replay: Optional[bool] = None,
    ) -> CheckedAction:
        payload: dict[str, Any] = {"action": action}
        if self._admin:
            payload["agent"] = agent
        if customer is not None:
            payload["customer"] = customer
        if branch is not None:
            payload["branch"] = branch
        if ask is not None:
            payload["ask"] = ask
        if targets is not None:
            payload["targets"] = list(targets)
        if require is not None:
            payload["require"] = [
                r.to_dict() if isinstance(r, RequireSpec) else dict(r) for r in require
            ]
        if args is not None:
            payload["args"] = args
        if idempotency_key is not None:
            payload["idempotency_key"] = idempotency_key
        if ttl_ms is not None:
            payload["ttl_ms"] = ttl_ms
        if rules is not None:
            payload["rules"] = list(rules)
        if enforcement is not None and self._admin:
            payload["enforcement"] = enforcement
        if reject_replay is not None:
            payload["reject_replay"] = reject_replay
        data = self._call_tool("memory_prepare_action", payload)
        return CheckedAction.from_dict(data)

    def commit_action(
        self,
        action_id: str,
        outcome: str = "committed",
        *,
        ref: Optional[str] = None,
        reason: Optional[str] = None,
        args: Any = None,
    ) -> CommittedAction:
        payload: dict[str, Any] = {"id": action_id, "outcome": outcome}
        if ref is not None:
            payload["ref"] = ref
        if reason is not None:
            payload["reason"] = reason
        if args is not None:
            payload["args"] = args
        data = self._call_tool("memory_commit_action", payload)
        return CommittedAction.from_dict(data)

    def reconcile_action(
        self,
        action_id: str,
        outcome: str,
        *,
        ref: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> CommittedAction:
        payload: dict[str, Any] = {"id": action_id, "outcome": outcome}
        if ref is not None:
            payload["ref"] = ref
        if reason is not None:
            payload["reason"] = reason
        data = self._call_tool("memory_reconcile_action", payload)
        return CommittedAction.from_dict(data)

    def forget(self, customer: str, *, reason: Optional[str] = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"customer": customer}
        if reason is not None:
            payload["reason"] = reason
        data = self._call_tool("memory_forget", payload)
        return dict(data.get("erasure_receipt") or data.get("receipt") or data)

    def verify(
        self,
        receipt: Union[Mapping[str, Any], str],
        *,
        pubkey: Optional[str] = None,
    ) -> VerifyReport:
        """Offline-verify receipt via the native ``geometerdb verify`` CLI subcommand."""
        geometerdb_bin = os.environ.get("GEOMETER_MEMORY_BIN") or os.environ.get("GEOMETERDB_BIN")
        if not geometerdb_bin:
            # Prefer sibling `geometerdb` beside the active `geomem-mcp` binary.
            sibling = Path(self._binary).resolve().parent / "geometerdb"
            if sibling.is_file() and os.access(sibling, os.X_OK):
                geometerdb_bin = str(sibling)
            elif Path(self._binary).name.startswith("geometerdb"):
                geometerdb_bin = self._binary
            else:
                geometerdb_bin = shutil.which("geometerdb")
        if not geometerdb_bin:
            raise FileNotFoundError("geometerdb binary required for offline CLI receipt verification")

        raw_json = receipt if isinstance(receipt, str) else json.dumps(dict(receipt))
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            tmp.write(raw_json)
            tmp_path = tmp.name
        try:
            args = [geometerdb_bin, "verify", tmp_path]
            key_hex = pubkey or self._verifying_key_hex
            if key_hex:
                args.extend(["--pubkey", key_hex])
            proc = subprocess.run(args, capture_output=True, text=True, check=False)
            ok = proc.returncode == 0
            checks = [
                {"claim": line.strip(), "passed": True}
                for line in proc.stdout.splitlines()
                if "[ok]" in line
            ] + [
                {"claim": line.strip(), "passed": False}
                for line in proc.stdout.splitlines()
                if "[FAIL]" in line
            ]
            return VerifyReport(
                status="ok" if ok else "invalid",
                checks=checks,
                boundaries=[],
                raw={"stdout": proc.stdout, "stderr": proc.stderr, "returncode": proc.returncode},
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class GeometerLangGraphStore:
    """LangGraph ``BaseStore``-compatible memory store backed by Geometer Memory.

    Preserves Geometer's core safety invariants:
    - Remembering is NOT permission to act (every recall/search/get marks ``permission_to_act=False``).
    - Agent writes default to ``observation`` (or ``experience``/``opinion``) and NEVER silently
      overwrite authoritative ``world`` policy facts (quarantined + ``GeometerWriteQuarantinedError``).
    - Enforces ``agent ∩ user`` ACL intersection and strict namespace/tenant isolation.
    - Returns signed ``ContextReceipt`` metadata on every ``get``, ``search``, and ``recall_with_receipt``.
    """

    def __init__(
        self,
        client: Any,
        *,
        agent_id: str,
        user_id: Optional[str] = None,
        tenant: str = "default",
        default_branch: str = "org",
        default_plane: str = "observation",
        default_source: str = "langgraph:agent_runtime",
        tenant_in_namespace: bool = False,
        admin: bool = False,
        raise_on_quarantine: bool = True,
        owns_client: bool = False,
        now_ms_fn: Optional[Callable[[], int]] = None,
    ) -> None:
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if default_plane not in _AGENT_WRITABLE_PLANES and not admin:
            raise ValueError(
                f"default_plane for non-admin agent must be one of {sorted(_AGENT_WRITABLE_PLANES)}, got {default_plane!r}"
            )
        if default_plane not in _VALID_PLANES:
            raise ValueError(f"Unsupported epistemic plane: {default_plane!r}")

        self.client = client
        self.agent_id = agent_id.strip()
        self.user_id = user_id.strip() if isinstance(user_id, str) and user_id.strip() else None
        self.tenant = tenant
        self.default_branch = default_branch
        self.default_plane = default_plane
        self.default_source = default_source
        self.tenant_in_namespace = tenant_in_namespace
        self.admin = admin
        self.raise_on_quarantine = raise_on_quarantine
        self._owns_client = owns_client
        self._now_ms_fn = now_ms_fn or _now_ms
        self._seq = 0
        self._seq_lock = threading.Lock()
        self.last_receipt: dict[str, Any] = {}
        self.last_verifying_key_hex: str = ""

    @classmethod
    def from_url(
        cls,
        url: str = "http://127.0.0.1:7432",
        *,
        agent_id: str,
        token: Optional[str] = None,
        timeout: float = 15.0,
        **kwargs: Any,
    ) -> GeometerLangGraphStore:
        """Connect to a running ``geometerdb serve`` HTTP server."""
        client = GeometerDB(url=url, token=token, timeout=timeout)
        return cls(client, agent_id=agent_id, owns_client=False, **kwargs)

    @classmethod
    def local(
        cls,
        path: Optional[str] = None,
        *,
        agent_id: str,
        binary: Optional[str] = None,
        **kwargs: Any,
    ) -> GeometerLangGraphStore:
        """Spawn a private local ``geometerdb serve`` child process (HTTP local mode)."""
        client = GeometerDB.local(path=path, binary=binary)
        return cls(client, agent_id=agent_id, owns_client=True, **kwargs)

    @classmethod
    def from_cli(
        cls,
        db_path: Optional[str] = None,
        *,
        agent_id: str,
        tenant: str = "default",
        admin: bool = False,
        binary: Optional[str] = None,
        **kwargs: Any,
    ) -> GeometerLangGraphStore:
        """Spawn a zero-socket local ``geomem-mcp`` stdio child process (embedded CLI mode)."""
        temp_dir: Optional[tempfile.TemporaryDirectory] = None
        if db_path is None:
            temp_dir = tempfile.TemporaryDirectory(prefix="geomem-lg-")
            resolved_path = str(Path(temp_dir.name) / "local.db")
        else:
            resolved_path = str(db_path)
        try:
            client = _StdioMcpClient(
                resolved_path,
                agent_id=agent_id,
                tenant=tenant,
                admin=admin,
                binary=binary,
            )
            client._temp_dir = temp_dir
        except BaseException:
            if temp_dir is not None:
                temp_dir.cleanup()
            raise
        return cls(
            client,
            agent_id=agent_id,
            tenant=tenant,
            admin=admin,
            owns_client=True,
            **kwargs,
        )

    def close(self) -> None:
        if self._owns_client and hasattr(self.client, "close"):
            self.client.close()

    def __enter__(self) -> GeometerLangGraphStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def _resolve_scope(
        self,
        namespace: Sequence[str],
        *,
        user_id: Optional[str] = None,
    ) -> MappedScope:
        return map_namespace_tuple(
            namespace,
            default_tenant=self.tenant,
            bound_user_id=self.user_id,
            explicit_user_id=user_id,
            tenant_in_namespace=self.tenant_in_namespace,
            default_branch=self.default_branch,
        )

    def _ask_scoped(
        self,
        question: str,
        *,
        branch: Optional[str],
        user_id: Optional[str],
        top_k: int,
        planes: Optional[Sequence[str]] = None,
        min_authority: Optional[Union[int, str]] = 0,
    ) -> AskResult:
        requested_planes = (
            list(planes)
            if planes is not None
            else ["world", "experience", "observation", "opinion"]
        )
        try:
            res = self.client.ask(
                self.agent_id,
                question,
                customer=user_id,
                branch=branch,
                top_k=top_k,
                planes=requested_planes,
                min_authority=min_authority,
            )
        except TypeError:
            # Backwards-compatible fallback for minimal custom/mock clients without planes/min_authority.
            res = self.client.ask(
                self.agent_id,
                question,
                customer=user_id,
                branch=branch,
                top_k=top_k,
            )
        self.last_receipt = dict(res.receipt)
        self.last_verifying_key_hex = res.verifying_key_hex
        return res

    def _decode_fact_to_record(
        self,
        fact: Fact,
        *,
        fallback_branch: str,
        now_ms: int,
        receipt: Mapping[str, Any],
        verifying_key_hex: str,
    ) -> Optional[tuple[Namespace, str, int, int, bool, Item]]:
        # Enforce bitemporal expiration defense-in-depth.
        if fact.valid_until_ms is not None and 0 < fact.valid_until_ms <= now_ms:
            return None
        if fact.valid_from_ms is not None and fact.valid_from_ms > now_ms:
            return None

        raw_val = fact.value
        plane = fact.plane or ("world" if fact.official else "observation")
        authority_rank = fact.authority_rank if fact.authority_rank is not None else (4 if fact.official else 1)

        if isinstance(raw_val, Mapping) and raw_val.get(_ENVELOPE_MARKER) is True:
            expires_at = raw_val.get("expires_at_ms")
            if isinstance(expires_at, (int, float)) and 0 < expires_at <= now_ms:
                return None
            ns_list = raw_val.get("namespace")
            if not isinstance(ns_list, list) or not ns_list:
                return None
            ns = tuple(str(seg) for seg in ns_list)
            key = str(raw_val.get("key", ""))
            deleted = bool(raw_val.get("deleted", False))
            seq = int(raw_val.get("seq", 0))
            updated_ms = int(raw_val.get("updated_at_ms") or fact.recorded_at_ms or now_ms)
            created_ms = int(raw_val.get("created_at_ms") or fact.recorded_at_ms or updated_ms)
            payload = raw_val.get("value")
            value_dict = dict(payload) if isinstance(payload, Mapping) else {"value": payload}
            item = Item(
                value=value_dict,
                key=key,
                namespace=ns,
                created_at=_ms_to_datetime(created_ms),
                updated_at=_ms_to_datetime(updated_ms),
                fact_id=fact.fact_id,
                epistemic_plane=str(plane),
                authority_rank=int(authority_rank),
                official=bool(fact.official),
                provenance_hash=fact.provenance_hash,
                valid_from_ms=fact.valid_from_ms,
                valid_until_ms=fact.valid_until_ms,
                receipt=dict(receipt),
                verifying_key_hex=verifying_key_hex,
                permission_to_act=False,
            )
            return (ns, key, updated_ms, seq, deleted, item)

        # Native Geometer fact (e.g. authoritative `world` policy seeded directly via put_fact).
        if fact.entity.startswith("lg:"):
            ns = tuple(seg for seg in fact.entity[3:].split("/") if seg)
        else:
            branch_seg = fact.branch or fallback_branch
            ns = (self.tenant, branch_seg) if self.tenant_in_namespace else (branch_seg,)
        key = fact.predicate[3:] if fact.predicate.startswith("lg.") else fact.predicate
        value_dict = dict(raw_val) if isinstance(raw_val, Mapping) else {"value": raw_val}
        rec_ms = int(fact.recorded_at_ms or now_ms)
        item = Item(
            value=value_dict,
            key=key,
            namespace=ns,
            created_at=_ms_to_datetime(rec_ms),
            updated_at=_ms_to_datetime(rec_ms),
            fact_id=fact.fact_id,
            epistemic_plane=str(plane),
            authority_rank=int(authority_rank),
            official=bool(fact.official),
            provenance_hash=fact.provenance_hash,
            valid_from_ms=fact.valid_from_ms,
            valid_until_ms=fact.valid_until_ms,
            receipt=dict(receipt),
            verifying_key_hex=verifying_key_hex,
            permission_to_act=False,
        )
        return (ns, key, rec_ms, 0, False, item)

    def _materialize_latest(
        self,
        ask_res: AskResult,
        *,
        scope_user: Optional[str],
        fallback_branch: str,
        namespace_prefix: Optional[Namespace] = None,
    ) -> dict[tuple[Namespace, str], Item]:
        now_ms = self._now_ms_fn()
        latest: dict[tuple[Namespace, str], tuple[int, int, int, bool, Item]] = {}
        for fact in ask_res.facts:
            # Defense-in-depth cross-user isolation.
            if scope_user is not None and fact.customer is not None and fact.customer != scope_user:
                continue
            decoded = self._decode_fact_to_record(
                fact,
                fallback_branch=fallback_branch,
                now_ms=now_ms,
                receipt=ask_res.receipt,
                verifying_key_hex=ask_res.verifying_key_hex,
            )
            if decoded is None:
                continue
            ns, key, updated_ms, seq, deleted, item = decoded
            if namespace_prefix is not None and not _namespace_matches_prefix(ns, namespace_prefix):
                continue
            rank_key = (updated_ms, seq, item.authority_rank)
            prev = latest.get((ns, key))
            if prev is None or rank_key >= (prev[0], prev[1], prev[2]):
                latest[(ns, key)] = (updated_ms, seq, item.authority_rank, deleted, item)

        return {
            pair: rec[4]
            for pair, rec in latest.items()
            if not rec[3]  # exclude soft-deleted tombstones
        }

    # ------------------------------------------------------------------
    # Standard LangGraph Store API (sync)
    # ------------------------------------------------------------------

    def put(
        self,
        namespace: Sequence[str],
        key: str,
        value: Mapping[str, Any],
        *,
        index: Optional[Union[bool, list[str]]] = None,
        ttl: Optional[float] = None,
        plane: Optional[str] = None,
        source: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Optional[ProposalResult]:
        """Store or supersede ``(namespace, key) -> value`` honoring epistemic plane guards.

        - Non-admin agents default to ``observation`` (or explicit ``experience``/``opinion``).
        - Any non-admin write targeting ``plane="world"`` or a protected predicate (``policy.*``,
          ``billing.*``, ``pricing.*``, ``rbac.*``, ``taxonomy.*``) is routed to Geometer's
          quarantine pipeline and raises ``GeometerWriteQuarantinedError(PermissionError)``
          (unless ``raise_on_quarantine=False``), NEVER silently overwriting ``world``.
        - ``ttl`` is interpreted in minutes (matching LangGraph Store convention) when provided.
        """
        del index  # Geometer indexes all stored JSON values automatically via BM25.
        scope = self._resolve_scope(namespace, user_id=user_id)
        clean_key = _validate_key(key)
        if not isinstance(value, Mapping):
            raise TypeError("LangGraph store value must be a JSON-serializable mapping (dict)")

        target_plane = (plane or self.default_plane).strip().lower()
        if target_plane not in _VALID_PLANES:
            raise ValueError(f"Unsupported epistemic plane: {target_plane!r}")

        entity = _namespace_entity(scope.namespace)
        predicate = _key_predicate(clean_key)
        now_ms = self._now_ms_fn()
        seq = self._next_seq()
        expires_at_ms: Optional[int] = None
        if ttl is not None:
            if ttl <= 0:
                raise ValueError("ttl must be positive when specified")
            expires_at_ms = now_ms + int(ttl * 60_000)

        envelope = {
            _ENVELOPE_MARKER: True,
            "namespace": list(scope.namespace),
            "key": clean_key,
            "value": dict(value),
            "deleted": False,
            "seq": seq,
            "created_at_ms": now_ms,
            "updated_at_ms": now_ms,
            "expires_at_ms": expires_at_ms,
        }
        citation = (source or f"{self.default_source}:{'/'.join(scope.namespace)}:{clean_key}").strip()

        # Admin writing directly to `world` uses authoritative `put_fact`.
        if self.admin and target_plane == "world":
            self.client.put_fact(
                entity,
                predicate,
                envelope,
                official=True,
                source=citation,
                customer=scope.user_id,
                branch=scope.branch,
                valid_until_ms=expires_at_ms,
            )
            return None

        # Non-admin writes (and non-world admin writes) always route through guarded proposals!
        is_official_attempt = target_plane == "world" or _is_protected_predicate(predicate)
        try:
            proposal = self.client.propose_write(
                self.agent_id,
                entity,
                predicate,
                envelope,
                citation,
                customer=scope.user_id,
                branch=scope.branch,
                official=True if target_plane == "world" else False,
                plane=target_plane,
            )
        except TypeError:
            proposal = self.client.propose_write(
                self.agent_id,
                entity,
                predicate,
                envelope,
                citation,
                customer=scope.user_id,
                branch=scope.branch,
                official=True if target_plane == "world" else False,
            )

        if proposal.disposition != "accepted":
            if self.raise_on_quarantine or is_official_attempt:
                raise GeometerWriteQuarantinedError(
                    f"Write to ({'/'.join(scope.namespace)}, {clean_key}) was {proposal.disposition}: {proposal.reason_code}",
                    disposition=proposal.disposition,
                    reason_code=proposal.reason_code,
                    quarantine_id=proposal.quarantine_id,
                    proposal=proposal,
                )
        return proposal

    def get(
        self,
        namespace: Sequence[str],
        key: str,
        *,
        refresh_ttl: Optional[bool] = None,
        user_id: Optional[str] = None,
    ) -> Optional[Item]:
        """Retrieve a single item by ``(namespace, key)`` with signed ``ContextReceipt`` metadata."""
        del refresh_ttl
        scope = self._resolve_scope(namespace, user_id=user_id)
        clean_key = _validate_key(key)
        ask_res = self._ask_scoped(
            "",
            branch=scope.branch,
            user_id=scope.user_id,
            top_k=200,
        )
        items = self._materialize_latest(
            ask_res,
            scope_user=scope.user_id,
            fallback_branch=scope.branch,
            namespace_prefix=scope.namespace,
        )
        return items.get((scope.namespace, clean_key))

    def search(
        self,
        namespace_prefix: Sequence[str],
        *,
        query: Optional[str] = None,
        filter: Optional[Mapping[str, Any]] = None,
        limit: int = 10,
        offset: int = 0,
        refresh_ttl: Optional[bool] = None,
        user_id: Optional[str] = None,
        planes: Optional[Sequence[str]] = None,
        min_authority: Optional[Union[int, str]] = 0,
    ) -> ReceiptedSearchResult:
        """Search items under ``namespace_prefix`` and return a ``ReceiptedSearchResult`` (list of ``SearchItem`` + signed ``ContextReceipt``)."""
        del refresh_ttl
        scope = self._resolve_scope(namespace_prefix, user_id=user_id)
        # Fetch full cone when filtering/deduplicating supersedes, then score/filter by query.
        ask_res = self._ask_scoped(
            "",
            branch=scope.branch,
            user_id=scope.user_id,
            top_k=max(limit + offset + 64, 200),
            planes=planes,
            min_authority=min_authority,
        )
        latest_map = self._materialize_latest(
            ask_res,
            scope_user=scope.user_id,
            fallback_branch=scope.branch,
            namespace_prefix=scope.namespace,
        )

        # If a lexical query is provided, also score via Geometer's BM25/PPR recall so receipt covers query!
        score_by_fact_id: dict[str, float] = {}
        active_receipt = ask_res.receipt
        active_vk = ask_res.verifying_key_hex
        q_clean = (query or "").strip()
        if q_clean:
            q_res = self._ask_scoped(
                q_clean,
                branch=scope.branch,
                user_id=scope.user_id,
                top_k=max(limit + offset + 32, 100),
                planes=planes,
                min_authority=min_authority,
            )
            active_receipt = q_res.receipt
            active_vk = q_res.verifying_key_hex
            for idx, fact in enumerate(q_res.facts):
                raw_score = fact.raw.get("score")
                score_by_fact_id[fact.fact_id] = (
                    float(raw_score) if isinstance(raw_score, (int, float)) else float(len(q_res.facts) - idx)
                )

        q_tokens = [tok for tok in q_clean.lower().split() if tok]
        results: list[SearchItem] = []
        for item in latest_map.values():
            if not _filter_matches(item.value, filter):
                continue
            score: Optional[float] = None
            if q_clean:
                if item.fact_id in score_by_fact_id:
                    score = score_by_fact_id[item.fact_id]
                else:
                    haystack = f"{'/'.join(item.namespace)} {item.key} {json.dumps(item.value, sort_keys=True)}".lower()
                    matched_tokens = sum(1 for tok in q_tokens if tok in haystack)
                    if matched_tokens == 0:
                        continue
                    score = matched_tokens / max(len(q_tokens), 1)
            results.append(
                SearchItem(
                    value=item.value,
                    key=item.key,
                    namespace=item.namespace,
                    created_at=item.created_at,
                    updated_at=item.updated_at,
                    fact_id=item.fact_id,
                    epistemic_plane=item.epistemic_plane,
                    authority_rank=item.authority_rank,
                    official=item.official,
                    provenance_hash=item.provenance_hash,
                    valid_from_ms=item.valid_from_ms,
                    valid_until_ms=item.valid_until_ms,
                    receipt=dict(active_receipt),
                    verifying_key_hex=active_vk,
                    permission_to_act=False,
                    score=score,
                )
            )

        results.sort(
            key=lambda it: (
                it.score if it.score is not None else 0.0,
                it.authority_rank,
                it.updated_at.timestamp(),
                it.key,
            ),
            reverse=True,
        )
        sliced = results[offset : offset + max(limit, 0)]
        return ReceiptedSearchResult(
            sliced,
            receipt=active_receipt,
            verifying_key_hex=active_vk,
            permission_to_act=False,
        )

    def delete(
        self,
        namespace: Sequence[str],
        key: str,
        *,
        source: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> None:
        """Delete a non-world key by recording a sourced tombstone.

        Non-admin agents cannot delete authoritative ``world`` facts (raises ``PermissionError``).
        For GDPR/DPDP cryptographic erasure across all tables, use ``forget_subject``.
        """
        scope = self._resolve_scope(namespace, user_id=user_id)
        clean_key = _validate_key(key)
        existing = self.get(scope.namespace, clean_key, user_id=scope.user_id)
        if existing is not None and existing.epistemic_plane == "world" and not self.admin:
            raise PermissionError(
                f"Agent '{self.agent_id}' cannot delete authoritative world fact ({'/'.join(scope.namespace)}, {clean_key})"
            )

        entity = _namespace_entity(scope.namespace)
        predicate = _key_predicate(clean_key)
        if _is_protected_predicate(predicate) and not self.admin:
            raise PermissionError(
                f"Agent '{self.agent_id}' cannot delete protected predicate '{predicate}'"
            )

        now_ms = self._now_ms_fn()
        tombstone = {
            _ENVELOPE_MARKER: True,
            "namespace": list(scope.namespace),
            "key": clean_key,
            "value": {},
            "deleted": True,
            "seq": self._next_seq(),
            "created_at_ms": now_ms,
            "updated_at_ms": now_ms,
            "expires_at_ms": None,
        }
        citation = (source or f"{self.default_source}:delete:{'/'.join(scope.namespace)}:{clean_key}").strip()
        if self.admin and existing is not None and existing.epistemic_plane == "world":
            self.client.put_fact(
                entity,
                predicate,
                tombstone,
                official=True,
                source=citation,
                customer=scope.user_id,
                branch=scope.branch,
            )
            return

        try:
            self.client.propose_write(
                self.agent_id,
                entity,
                predicate,
                tombstone,
                citation,
                customer=scope.user_id,
                branch=scope.branch,
                official=False,
                plane=self.default_plane,
            )
        except TypeError:
            self.client.propose_write(
                self.agent_id,
                entity,
                predicate,
                tombstone,
                citation,
                customer=scope.user_id,
                branch=scope.branch,
                official=False,
            )

    def list_namespaces(
        self,
        *,
        prefix: Optional[Sequence[str]] = None,
        suffix: Optional[Sequence[str]] = None,
        max_depth: Optional[int] = None,
        limit: int = 100,
        offset: int = 0,
        user_id: Optional[str] = None,
    ) -> list[Namespace]:
        """List authorized namespaces visible to this store's ``agent ∩ user`` scope."""
        prefix_tuple: Optional[Namespace] = None
        branch = self.default_branch
        effective_user = self.user_id
        if prefix:
            scope = self._resolve_scope(prefix, user_id=user_id)
            prefix_tuple = scope.namespace
            branch = scope.branch
            effective_user = scope.user_id
        elif user_id is not None:
            if self.user_id is not None and self.user_id != user_id:
                raise PermissionError(
                    f"Delegated user scope conflict (agent ∩ user): '{self.user_id}' != '{user_id}'"
                )
            effective_user = user_id

        suffix_tuple = _validate_namespace(suffix) if suffix else None
        ask_res = self._ask_scoped(
            "",
            branch=branch if prefix else None,
            user_id=effective_user,
            top_k=500,
        )
        items = self._materialize_latest(
            ask_res,
            scope_user=effective_user,
            fallback_branch=branch,
            namespace_prefix=prefix_tuple,
        )

        seen: set[Namespace] = set()
        for ns, _ in items.keys():
            if suffix_tuple is not None:
                if len(ns) < len(suffix_tuple) or ns[-len(suffix_tuple) :] != suffix_tuple:
                    continue
            if max_depth is not None and max_depth > 0:
                ns = ns[:max_depth]
            seen.add(ns)

        ordered = sorted(seen)
        return ordered[offset : offset + max(limit, 0)]

    def batch(self, ops: Iterable[Any]) -> list[Any]:
        """Duck-typed LangGraph ``BaseStore.batch`` executor supporting Get/Search/Put/ListNamespaces ops."""
        results: list[Any] = []
        for op in ops:
            cls_name = type(op).__name__
            if cls_name == "GetOp" or (hasattr(op, "namespace") and hasattr(op, "key") and not hasattr(op, "value")):
                results.append(self.get(op.namespace, op.key))
            elif cls_name == "PutOp" or (hasattr(op, "namespace") and hasattr(op, "key") and hasattr(op, "value")):
                if op.value is None:
                    self.delete(op.namespace, op.key)
                    results.append(None)
                else:
                    self.put(op.namespace, op.key, op.value, ttl=getattr(op, "ttl", None))
                    results.append(None)
            elif cls_name == "SearchOp" or hasattr(op, "namespace_prefix"):
                results.append(
                    self.search(
                        op.namespace_prefix,
                        query=getattr(op, "query", None),
                        filter=getattr(op, "filter", None),
                        limit=getattr(op, "limit", 10),
                        offset=getattr(op, "offset", 0),
                    )
                )
            elif cls_name == "ListNamespacesOp" or hasattr(op, "match_conditions"):
                prefix = None
                suffix = None
                for cond in getattr(op, "match_conditions", None) or ():
                    if getattr(cond, "match_type", None) == "prefix":
                        prefix = getattr(cond, "path", None)
                    elif getattr(cond, "match_type", None) == "suffix":
                        suffix = getattr(cond, "path", None)
                results.append(
                    self.list_namespaces(
                        prefix=prefix,
                        suffix=suffix,
                        max_depth=getattr(op, "max_depth", None),
                        limit=getattr(op, "limit", 100),
                        offset=getattr(op, "offset", 0),
                    )
                )
            else:
                raise TypeError(f"Unsupported LangGraph store op: {op!r}")
        return results

    # ------------------------------------------------------------------
    # Standard LangGraph Store API (async)
    # ------------------------------------------------------------------

    async def aput(
        self,
        namespace: Sequence[str],
        key: str,
        value: Mapping[str, Any],
        *,
        index: Optional[Union[bool, list[str]]] = None,
        ttl: Optional[float] = None,
        plane: Optional[str] = None,
        source: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Optional[ProposalResult]:
        return await asyncio.to_thread(
            self.put,
            namespace,
            key,
            value,
            index=index,
            ttl=ttl,
            plane=plane,
            source=source,
            user_id=user_id,
        )

    async def aget(
        self,
        namespace: Sequence[str],
        key: str,
        *,
        refresh_ttl: Optional[bool] = None,
        user_id: Optional[str] = None,
    ) -> Optional[Item]:
        return await asyncio.to_thread(
            self.get,
            namespace,
            key,
            refresh_ttl=refresh_ttl,
            user_id=user_id,
        )

    async def asearch(
        self,
        namespace_prefix: Sequence[str],
        *,
        query: Optional[str] = None,
        filter: Optional[Mapping[str, Any]] = None,
        limit: int = 10,
        offset: int = 0,
        refresh_ttl: Optional[bool] = None,
        user_id: Optional[str] = None,
        planes: Optional[Sequence[str]] = None,
        min_authority: Optional[Union[int, str]] = 0,
    ) -> ReceiptedSearchResult:
        return await asyncio.to_thread(
            self.search,
            namespace_prefix,
            query=query,
            filter=filter,
            limit=limit,
            offset=offset,
            refresh_ttl=refresh_ttl,
            user_id=user_id,
            planes=planes,
            min_authority=min_authority,
        )

    async def adelete(
        self,
        namespace: Sequence[str],
        key: str,
        *,
        source: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> None:
        await asyncio.to_thread(
            self.delete,
            namespace,
            key,
            source=source,
            user_id=user_id,
        )

    async def alist_namespaces(
        self,
        *,
        prefix: Optional[Sequence[str]] = None,
        suffix: Optional[Sequence[str]] = None,
        max_depth: Optional[int] = None,
        limit: int = 100,
        offset: int = 0,
        user_id: Optional[str] = None,
    ) -> list[Namespace]:
        return await asyncio.to_thread(
            self.list_namespaces,
            prefix=prefix,
            suffix=suffix,
            max_depth=max_depth,
            limit=limit,
            offset=offset,
            user_id=user_id,
        )

    async def abatch(self, ops: Iterable[Any]) -> list[Any]:
        return await asyncio.to_thread(self.batch, list(ops))

    # ------------------------------------------------------------------
    # Geometer-Native Safety & Verification Methods
    # ------------------------------------------------------------------

    def recall_with_receipt(
        self,
        query: str,
        *,
        namespace: Optional[Sequence[str]] = None,
        user_id: Optional[str] = None,
        limit: int = 10,
        planes: Optional[Sequence[str]] = None,
        min_authority: Optional[Union[int, str]] = 0,
    ) -> RecallWithReceipt:
        """Run a scoped Geometer recall returning raw facts, signed ``ContextReceipt``, and ``permission_to_act=False``."""
        branch: Optional[str] = None
        effective_user = self.user_id
        if namespace is not None:
            scope = self._resolve_scope(namespace, user_id=user_id)
            branch = scope.branch
            effective_user = scope.user_id
        elif user_id is not None:
            if self.user_id is not None and self.user_id != user_id:
                raise PermissionError(
                    f"Delegated user scope conflict (agent ∩ user): '{self.user_id}' != '{user_id}'"
                )
            effective_user = user_id

        res = self._ask_scoped(
            query,
            branch=branch,
            user_id=effective_user,
            top_k=limit,
            planes=planes,
            min_authority=min_authority,
        )
        return RecallWithReceipt(
            facts=res.facts,
            receipt=res.receipt,
            verifying_key_hex=res.verifying_key_hex,
            permission_to_act=False,
        )

    def prepare_action(
        self,
        action: str,
        *,
        namespace: Optional[Sequence[str]] = None,
        user_id: Optional[str] = None,
        ask: Optional[str] = None,
        targets: Optional[Sequence[str]] = None,
        require: Optional[Sequence[Union[RequireSpec, Mapping[str, Any]]]] = None,
        rules: Optional[Sequence[Mapping[str, Any]]] = None,
        args: Any = None,
        idempotency_key: Optional[str] = None,
        ttl_ms: Optional[int] = None,
        enforcement: Optional[str] = None,
    ) -> CheckedAction:
        """Pin exact live authoritative ``world`` fact preconditions before executing a side effect."""
        branch: Optional[str] = None
        effective_user = self.user_id
        if namespace is not None:
            scope = self._resolve_scope(namespace, user_id=user_id)
            branch = scope.branch
            effective_user = scope.user_id
        elif user_id is not None:
            if self.user_id is not None and self.user_id != user_id:
                raise PermissionError(
                    f"Delegated user scope conflict (agent ∩ user): '{self.user_id}' != '{user_id}'"
                )
            effective_user = user_id

        checked = self.client.check_action(
            self.agent_id,
            action,
            customer=effective_user,
            branch=branch,
            ask=ask,
            targets=targets,
            require=require,
            rules=rules,
            args=args,
            idempotency_key=idempotency_key,
            ttl_ms=ttl_ms,
            enforcement=enforcement,
        )
        self.last_receipt = dict(checked.receipt)
        return checked

    def commit_action(
        self,
        prepared_action_id: str,
        outcome: str = "committed",
        *,
        ref: Optional[str] = None,
        reason: Optional[str] = None,
        args: Any = None,
    ) -> CommittedAction:
        """Finalize a prepared action and sign its tamper-evident ``ActionReceipt``."""
        return self.client.commit_action(
            prepared_action_id,
            outcome,
            ref=ref,
            reason=reason,
            args=args,
        )

    def reconcile_action(
        self,
        prepared_action_id: str,
        outcome: str,
        *,
        ref: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> CommittedAction:
        """Settle an ``awaiting_reconciliation`` action fail-closed with a superseding ``ActionReceipt``."""
        return self.client.reconcile_action(
            prepared_action_id,
            outcome,
            ref=ref,
            reason=reason,
        )

    def forget_subject(
        self,
        subject_id: str,
        *,
        reason: str = "user-request",
    ) -> dict[str, Any]:
        """Admin-only cryptographic erasure returning a verifiable zero-PII ``ErasureReceipt``."""
        if not self.admin:
            raise PermissionError(
                "forget_subject requires an administrator store profile (admin=True)"
            )
        if not isinstance(subject_id, str) or not subject_id.strip():
            raise ValueError("subject_id must be a non-empty string")
        return self.client.forget(subject_id.strip(), reason=reason)

    def verify_receipt(
        self,
        receipt: Union[Mapping[str, Any], str],
        *,
        pubkey: Optional[str] = None,
    ) -> VerifyReport:
        """Verify a signed ``ContextReceipt``, ``ActionReceipt``, or ``ErasureReceipt``."""
        key_hex = pubkey or self.last_verifying_key_hex or None
        return self.client.verify(receipt, pubkey=key_hex)


__all__ = [
    "GeometerLangGraphStore",
    "GeometerWriteQuarantinedError",
    "Item",
    "MappedScope",
    "RecallWithReceipt",
    "ReceiptedSearchResult",
    "SearchItem",
    "map_namespace_tuple",
]
