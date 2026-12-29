"""Zero-dependency unittest/pytest suite for `GeometerLangGraphStore`.

Purpose:
    Verifies LangGraph ``BaseStore`` compatibility (sync & async ``put``, ``get``,
    ``search``, ``delete``, ``list_namespaces``, ``batch``) and Geometer Memory's
    core invariants: namespace & tenant isolation, ``agent ∩ user`` ACL enforcement,
    epistemic plane write guards (no silent ``world`` overwrites), temporal
    supersession, action precondition pinning & reconciliation, verifiable subject
    erasure, and offline receipt verification.

Why:
    Provides fast, deterministic offline test coverage with an in-process mock
    client (zero TCP sockets) PLUS real end-to-end verification against the native
    ``geomem-mcp`` stdio binary when built locally.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from geometer_langgraph import (
    GeometerLangGraphStore,
    GeometerWriteQuarantinedError,
    map_namespace_tuple,
)
from geometerdb import (
    AskResult,
    CheckedAction,
    CommittedAction,
    Fact,
    GeometerDBError,
    ProposalResult,
    VerifyReport,
)


def _find_local_geomem_mcp() -> Optional[str]:
    env_bin = os.environ.get("GEOMEM_MCP_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / "target" / "debug" / "geomem-mcp"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


class _InMemoryGeometerClient:
    """In-process fake matching `GeometerDB`'s contract for zero-socket unit tests."""

    def __init__(self) -> None:
        self.verifying_key_hex = "ab" * 32
        self._facts: list[Fact] = []
        self._grants: dict[str, set[str]] = {}
        self._prepared: dict[str, dict[str, Any]] = {}
        self._erased_subjects: set[str] = set()
        self._counter = 0

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"

    def _sign_receipt(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, sort_keys=True)
        sig = hashlib.sha256((self.verifying_key_hex + ":" + body).encode()).hexdigest()
        return {
            "payload": {
                "schema_version": "geometer-memory-attest/1",
                "kind": kind,
                **payload,
            },
            "signer_public_key_hex": self.verifying_key_hex,
            "signature_hex": sig,
        }

    def allow(self, agent: str, *, branch: str = "org", customer: Optional[str] = None, admin: bool = False) -> int:
        self._grants.setdefault(agent, set()).add(branch)
        return len(self._grants[agent])

    def _check_branch_acl(self, agent: str, branch: Optional[str]) -> None:
        allowed = self._grants.get(agent, set())
        if not allowed:
            raise GeometerDBError(403, f"no active ACL grant for agent '{agent}'")
        if branch is not None and "org" not in allowed and branch not in allowed:
            raise GeometerDBError(403, f"agent '{agent}' denied access to branch '{branch}'")

    def put_fact(
        self,
        entity: str,
        predicate: str,
        value: Any,
        *,
        official: Optional[bool] = True,
        source: Optional[str] = None,
        customer: Optional[str] = None,
        branch: Optional[str] = "org",
        search_text: Optional[str] = None,
        valid_until_ms: Optional[int] = None,
    ) -> Fact:
        plane = "world" if official is not False else "opinion"
        # Supersede matching active fact on same (entity, predicate, customer, plane).
        self._facts = [
            f
            for f in self._facts
            if not (
                f.entity == entity
                and f.predicate == predicate
                and f.customer == customer
                and (f.plane or "world") == plane
            )
        ]
        fid = self._next_id("fact")
        prov = hashlib.sha256((source or fid).encode()).hexdigest()
        fact = Fact(
            fact_id=fid,
            entity=entity,
            predicate=predicate,
            value=value,
            official=(plane == "world"),
            customer=customer,
            branch=branch,
            valid_from_ms=1,
            valid_until_ms=valid_until_ms,
            recorded_at_ms=1_700_000_000_000 + self._counter,
            plane=plane,
            authority_rank=4 if plane == "world" else 1,
            provenance_hash=prov,
        )
        self._facts.append(fact)
        return fact

    def propose_write(
        self,
        agent: str,
        entity: str,
        predicate: str,
        value: Any,
        source: str,
        *,
        customer: Optional[str] = None,
        branch: Optional[str] = "org",
        official: Optional[bool] = False,
        plane: Optional[str] = None,
    ) -> ProposalResult:
        self._check_branch_acl(agent, branch)
        target_plane = plane or ("world" if official else "observation")
        protected = any(
            predicate.startswith(p)
            for p in ("policy.", "billing.", "pricing.", "rbac.", "taxonomy.", "procedure.")
        )
        if target_plane == "world" or official or protected:
            return ProposalResult(
                task_id=self._next_id("task"),
                proposal_id=self._next_id("prop"),
                disposition="quarantined",
                reason_code="ERR_WORLD_WRITE_BLOCKED" if target_plane == "world" else "ERR_GUARDED_PREDICATE",
                fact_id=None,
                quarantine_id=self._next_id("q"),
            )
        fid = self._next_id("fact_p")
        prov = hashlib.sha256(source.encode()).hexdigest()
        self._facts.append(
            Fact(
                fact_id=fid,
                entity=entity,
                predicate=predicate,
                value=value,
                official=False,
                customer=customer,
                branch=branch,
                valid_from_ms=1,
                valid_until_ms=None,
                recorded_at_ms=1_700_000_000_000 + self._counter,
                plane=target_plane,
                authority_rank=1,
                provenance_hash=prov,
            )
        )
        return ProposalResult(
            task_id=self._next_id("task"),
            proposal_id=self._next_id("prop"),
            disposition="accepted",
            reason_code="accepted",
            fact_id=fid,
            quarantine_id=None,
        )

    def ask(
        self,
        agent: str,
        question: str,
        *,
        customer: Optional[str] = None,
        branch: Optional[str] = None,
        top_k: Optional[int] = 10,
        planes: Optional[Sequence[str]] = None,
        min_authority: Optional[Union[int, str]] = 0,
    ) -> AskResult:
        self._check_branch_acl(agent, branch)
        allowed_branches = self._grants.get(agent, set())
        allowed_planes = set(planes) if planes else {"world", "experience", "observation", "opinion"}
        min_rank = int(min_authority) if isinstance(min_authority, int) else 0
        matched: list[Fact] = []
        q_lower = question.strip().lower()
        for f in self._facts:
            if f.customer in self._erased_subjects:
                continue
            if branch is not None and f.branch not in (branch, "org", None):
                continue
            if "org" not in allowed_branches and f.branch not in allowed_branches:
                continue
            if customer is not None and f.customer is not None and f.customer != customer:
                continue
            if (f.plane or "world") not in allowed_planes:
                continue
            if (f.authority_rank or 0) < min_rank:
                continue
            if q_lower:
                hay = f"{f.entity} {f.predicate} {json.dumps(f.value)}".lower()
                if not any(tok in hay for tok in q_lower.split()):
                    continue
            matched.append(f)
        if top_k is not None:
            matched = matched[:top_k]
        receipt = self._sign_receipt(
            "context_receipt",
            {
                "receipt_id": self._next_id("ctx"),
                "principal_id": agent,
                "delegated_subject_id": customer,
                "memory_snapshot_id": "cc" * 32,
                "fact_ids": [f.fact_id for f in matched],
            },
        )
        return AskResult(
            facts=matched,
            receipt=receipt,
            verifying_key_hex=self.verifying_key_hex,
        )

    def check_action(
        self,
        agent: str,
        action: str,
        *,
        customer: Optional[str] = None,
        branch: Optional[str] = None,
        ask: Optional[str] = None,
        targets: Optional[Sequence[str]] = None,
        require: Optional[Sequence[Any]] = None,
        args: Any = None,
        idempotency_key: Optional[str] = None,
        ttl_ms: Optional[int] = 60_000,
        rules: Optional[Sequence[Mapping[str, Any]]] = None,
        enforcement: Optional[str] = None,
    ) -> CheckedAction:
        self._check_branch_acl(agent, branch)
        preconditions: list[dict[str, Any]] = []
        matched_facts: list[Fact] = []
        for req in require or ():
            ent = req["entity"] if isinstance(req, Mapping) else req.entity
            pred = req["predicate"] if isinstance(req, Mapping) else req.predicate
            found = next(
                (f for f in self._facts if f.entity == ent and f.predicate == pred and f.official),
                None,
            )
            if found is None:
                raise GeometerDBError(409, f"Missing required evidence {ent}:{pred}")
            matched_facts.append(found)
            preconditions.append(
                {
                    "entity_id": found.entity,
                    "predicate": found.predicate,
                    "fact_id": found.fact_id,
                    "value": found.value,
                }
            )
        pid = self._next_id("pa")
        receipt = self._sign_receipt(
            "context_receipt",
            {
                "receipt_id": self._next_id("ctx"),
                "principal_id": agent,
                "memory_snapshot_id": "cc" * 32,
                "fact_ids": [f.fact_id for f in matched_facts],
            },
        )
        self._prepared[pid] = {
            "agent": agent,
            "action": action,
            "preconditions": preconditions,
            "args": args,
        }
        return CheckedAction(
            prepared_action_id=pid,
            facts=matched_facts,
            preconditions=preconditions,
            valid_until_ms=1_800_000_000_000,
            summary=f"{len(preconditions)} pinned preconditions",
            receipt=receipt,
        )

    def commit_action(
        self,
        action_id: str,
        outcome: str = "committed",
        *,
        ref: Optional[str] = None,
        reason: Optional[str] = None,
        args: Any = None,
    ) -> CommittedAction:
        prep = self._prepared[action_id]
        stale = False
        for pre in prep["preconditions"]:
            live = next(
                (f for f in self._facts if f.fact_id == pre["fact_id"]),
                None,
            )
            if live is None:
                stale = True
        if outcome == "reconciling":
            final = "awaiting_reconciliation"
            committed = False
        elif stale:
            final = "aborted_stale_precondition"
            committed = False
        elif outcome == "aborted":
            final = "aborted"
            committed = False
        else:
            final = "committed"
            committed = True
        rid = self._next_id("act")
        rcpt = self._sign_receipt(
            "action_receipt",
            {
                "receipt_id": rid,
                "prepared_action_id": action_id,
                "outcome": final,
                "commit_ref": ref,
            },
        )
        prep["last_receipt_id"] = rid
        return CommittedAction(
            receipt_id=rid,
            outcome=final,
            committed=committed,
            verdict=final,
            warnings=[],
            receipt=rcpt,
        )

    def reconcile_action(
        self,
        action_id: str,
        outcome: str,
        *,
        ref: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> CommittedAction:
        if outcome == "committed" and not ref:
            raise GeometerDBError(400, "ref required when reconciling committed")
        prep = self._prepared[action_id]
        rid = self._next_id("act")
        rcpt = self._sign_receipt(
            "action_receipt",
            {
                "receipt_id": rid,
                "prepared_action_id": action_id,
                "outcome": outcome,
                "commit_ref": ref,
            },
        )
        return CommittedAction(
            receipt_id=rid,
            outcome=outcome,
            committed=(outcome == "committed"),
            verdict="reconciled",
            warnings=[],
            supersedes_receipt_id=prep.get("last_receipt_id"),
            receipt=rcpt,
        )

    def forget(self, customer: str, *, reason: Optional[str] = None) -> dict[str, Any]:
        self._erased_subjects.add(customer)
        self._facts = [f for f in self._facts if f.customer != customer]
        return self._sign_receipt(
            "erasure_receipt",
            {
                "receipt_id": self._next_id("erase"),
                "subject_digest_hmac": hashlib.sha256(customer.encode()).hexdigest(),
                "request_ref": reason or "user-request",
                "probe_sql_hits": 0,
                "probe_bm25_hits": 0,
                "probe_vector_hits": 0,
                "probe_ppr_hits": 0,
            },
        )

    def verify(self, receipt: Union[Mapping[str, Any], str], *, pubkey: Optional[str] = None) -> VerifyReport:
        obj = json.loads(receipt) if isinstance(receipt, str) else dict(receipt)
        payload = dict(obj.get("payload") or {})
        kind = payload.pop("kind", "")
        payload.pop("schema_version", None)
        expected_key = pubkey or obj.get("signer_public_key_hex", "")
        body = json.dumps(payload, sort_keys=True)
        expected_sig = hashlib.sha256((expected_key + ":" + body).encode()).hexdigest()
        ok = (
            obj.get("signer_public_key_hex") == expected_key
            and obj.get("signature_hex") == expected_sig
            and bool(kind)
        )
        return VerifyReport(
            status="ok" if ok else "invalid",
            checks=[{"claim": "signature", "passed": ok}],
            boundaries=[],
        )


@dataclass
class _MockGetOp:
    namespace: tuple[str, ...]
    key: str


@dataclass
class _MockPutOp:
    namespace: tuple[str, ...]
    key: str
    value: Optional[dict[str, Any]]


@dataclass
class _MockSearchOp:
    namespace_prefix: tuple[str, ...]
    query: Optional[str] = None
    limit: int = 10


class GeometerLangGraphUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = _InMemoryGeometerClient()
        self.client.allow("support_bot", branch="india_retail")
        self.client.allow("admin_bot", branch="org", admin=True)
        self.client.put_fact(
            "policy_india",
            "policy.max_credit_usd",
            {"limit": 5000, "version": "v1"},
            official=True,
            branch="india_retail",
            source="Finance handbook v1",
        )
        self.clock_ms = 1_700_000_000_000
        self.store = GeometerLangGraphStore(
            self.client,
            agent_id="support_bot",
            user_id="cust_418",
            default_branch="india_retail",
            now_ms_fn=lambda: self.clock_ms,
        )

    def test_namespace_mapping_tenant_and_delegation_isolation(self) -> None:
        # Tenant mismatch fails closed.
        with self.assertRaises(PermissionError):
            map_namespace_tuple(
                ("tenant_b", "india_retail"),
                default_tenant="tenant_a",
                tenant_in_namespace=True,
            )

        # Agent ∩ user conflict fails closed.
        with self.assertRaises(PermissionError):
            self.store.get(("india_retail", "user:cust_999"), "prefs")

        # Sibling namespace isolation within the same branch cone.
        self.store.put(("india_retail", "support"), "tone", {"style": "concise"})
        self.store.put(("india_retail", "billing"), "invoice", {"currency": "INR"})

        support_hits = self.store.search(("india_retail", "support"))
        self.assertEqual([h.key for h in support_hits], ["tone"])
        self.assertFalse(support_hits.permission_to_act)
        self.assertEqual(support_hits.receipt["payload"]["kind"], "context_receipt")
        self.assertEqual(support_hits[0].receipt, support_hits.receipt)

        namespaces = self.store.list_namespaces(prefix=("india_retail",))
        self.assertIn(("india_retail", "support"), namespaces)
        self.assertIn(("india_retail", "billing"), namespaces)
        self.assertEqual(
            self.store.list_namespaces(prefix=("india_retail",), suffix=("billing",)),
            [("india_retail", "billing")],
        )

    def test_acl_and_epistemic_write_guards_block_world_overwrites(self) -> None:
        # Unauthorized branch fails closed.
        with self.assertRaises(GeometerDBError) as ctx:
            self.store.put(("hr_secret",), "salary", {"usd": 999999})
        self.assertEqual(ctx.exception.status_code, 403)

        # Non-admin agent attempting to overwrite world policy is quarantined and raises PermissionError!
        with self.assertRaises(GeometerWriteQuarantinedError) as qctx:
            self.store.put(
                ("india_retail",),
                "policy.max_credit_usd",
                {"limit": 999999},
                plane="world",
            )
        self.assertEqual(qctx.exception.disposition, "quarantined")
        self.assertIsNotNone(qctx.exception.quarantine_id)

        # Non-admin cannot delete authoritative world facts or call forget_subject.
        with self.assertRaises(PermissionError):
            self.store.delete(("india_retail",), "policy.max_credit_usd")
        with self.assertRaises(PermissionError):
            self.store.forget_subject("cust_418")

        # Authoritative world fact remains untouched at 5000.
        recalled = self.store.recall_with_receipt(
            "max_credit_usd",
            namespace=("india_retail",),
            planes=["world"],
            min_authority=3,
        )
        self.assertFalse(recalled.permission_to_act)
        self.assertEqual(recalled.facts[0].value["limit"], 5000)

    def test_temporal_supersession_ttl_and_delete(self) -> None:
        ns = ("india_retail", "user:cust_418", "prefs")
        self.store.put(ns, "channel", {"mode": "sms"})
        self.clock_ms += 100
        self.store.put(ns, "channel", {"mode": "email"})
        got = self.store.get(ns, "channel")
        self.assertIsNotNone(got)
        assert got is not None
        self.assertEqual(got.value, {"mode": "email"})
        self.assertEqual(got.epistemic_plane, "observation")
        self.assertFalse(got.permission_to_act)
        self.assertTrue(self.store.verify_receipt(got.receipt).ok)

        # TTL expiration hides expired item cleanly.
        self.store.put(ns, "ephemeral", {"token": "abc"}, ttl=1.0)
        self.assertIsNotNone(self.store.get(ns, "ephemeral"))
        self.clock_ms += 120_000
        self.assertIsNone(self.store.get(ns, "ephemeral"))

        # Delete hides key from get & search.
        self.store.delete(ns, "channel")
        self.assertIsNone(self.store.get(ns, "channel"))

    def test_action_precondition_pinning_stale_detection_and_reconciliation(self) -> None:
        checked = self.store.prepare_action(
            "billing.issue_credit",
            namespace=("india_retail",),
            require=[{"entity": "policy_india", "predicate": "policy.max_credit_usd"}],
            args={"amount": 1500},
        )
        self.assertEqual(len(checked.preconditions), 1)
        self.assertTrue(self.store.verify_receipt(checked.receipt).ok)

        # Mid-flight policy change invalidates pinned precondition.
        self.client.put_fact(
            "policy_india",
            "policy.max_credit_usd",
            {"limit": 1000, "version": "v2"},
            official=True,
            branch="india_retail",
        )
        aborted = self.store.commit_action(
            checked.prepared_action_id,
            "committed",
            ref="tx_stale",
            args={"amount": 1500},
        )
        self.assertEqual(aborted.outcome, "aborted_stale_precondition")
        self.assertFalse(aborted.committed)

        # Timed-out action settles via reconcile_action.
        checked2 = self.store.prepare_action(
            "billing.issue_credit",
            namespace=("india_retail",),
            require=[{"entity": "policy_india", "predicate": "policy.max_credit_usd"}],
        )
        pending = self.store.commit_action(
            checked2.prepared_action_id,
            "reconciling",
            reason="downstream timeout",
        )
        self.assertEqual(pending.outcome, "awaiting_reconciliation")
        settled = self.store.reconcile_action(
            checked2.prepared_action_id,
            "committed",
            ref="tx_settled_1",
        )
        self.assertTrue(settled.committed)
        self.assertEqual(settled.supersedes_receipt_id, pending.receipt_id)
        self.assertTrue(self.store.verify_receipt(settled.receipt).ok)

        # Tampered receipt MUST fail verification!
        tampered = json.loads(json.dumps(settled.receipt))
        tampered["payload"]["outcome"] = "forged"
        self.assertFalse(self.store.verify_receipt(tampered).ok)

    def test_admin_erasure_receipt_and_async_batch_api(self) -> None:
        admin_store = GeometerLangGraphStore(
            self.client,
            agent_id="admin_bot",
            admin=True,
            default_branch="india_retail",
        )
        self.store.put(("india_retail", "user:cust_418"), "note", {"text": "vip"})
        self.assertIsNotNone(self.store.get(("india_retail", "user:cust_418"), "note"))

        erasure_rcpt = admin_store.forget_subject("cust_418", reason="dpdp-12")
        self.assertEqual(erasure_rcpt["payload"]["kind"], "erasure_receipt")
        self.assertEqual(erasure_rcpt["payload"]["probe_sql_hits"], 0)
        self.assertTrue(admin_store.verify_receipt(erasure_rcpt).ok)
        self.assertIsNone(self.store.get(("india_retail", "user:cust_418"), "note"))

        # Async and batch operations run on a non-erased customer (cust_419).
        async_store = GeometerLangGraphStore(
            self.client,
            agent_id="support_bot",
            user_id="cust_419",
            default_branch="india_retail",
            now_ms_fn=lambda: self.clock_ms,
        )

        async def run_async() -> None:
            ns = ("india_retail", "async_ns")
            await async_store.aput(ns, "k1", {"msg": "hello async"})
            item = await async_store.aget(ns, "k1")
            self.assertIsNotNone(item)
            assert item is not None
            self.assertEqual(item.value["msg"], "hello async")
            found = await async_store.asearch(ns, query="hello")
            self.assertEqual(len(found), 1)
            self.assertFalse(found.permission_to_act)
            batch_res = await async_store.abatch(
                [
                    _MockPutOp(ns, "k2", {"msg": "batch"}),
                    _MockGetOp(ns, "k2"),
                    _MockSearchOp(ns, query="batch"),
                ]
            )
            self.assertEqual(batch_res[1].value["msg"], "batch")
            self.assertEqual(len(batch_res[2]), 1)
            await async_store.adelete(ns, "k1")
            self.assertIsNone(await async_store.aget(ns, "k1"))

        asyncio.run(run_async())


@unittest.skipUnless(_find_local_geomem_mcp(), "requires built geomem-mcp binary")
class GeometerLangGraphEmbeddedCliE2ETests(unittest.TestCase):
    """Real end-to-end tests against the compiled Rust `geomem-mcp` binary (zero TCP sockets)."""

    def test_full_embedded_cli_lifecycle_with_cryptographic_receipts(self) -> None:
        mcp_bin = _find_local_geomem_mcp()
        assert mcp_bin is not None
        with tempfile.TemporaryDirectory(prefix="geomem-lg-e2e-") as tmpdir:
            db_path = str(Path(tmpdir) / "langgraph.db")

            # 1. Admin setup: publish authoritative policy and grant scoped ACL to support_bot.
            with GeometerLangGraphStore.from_cli(
                db_path, agent_id="admin_bot", admin=True, binary=mcp_bin
            ) as admin_store:
                admin_store.client.put_fact(
                    "policy_india",
                    "policy.max_credit_usd",
                    {"limit": 5000, "version": "v1"},
                    official=True,
                    branch="india_retail",
                    source="Finance policy v1",
                )
                admin_store.client.allow("support_bot", branch="india_retail")

            # 2. Scoped agent session: observation writes, temporal supersession, world block, action prep!
            with GeometerLangGraphStore.from_cli(
                db_path,
                agent_id="support_bot",
                user_id="cust_418",
                default_branch="india_retail",
                binary=mcp_bin,
            ) as agent_store:
                ns = ("india_retail", "tickets")
                agent_store.put(ns, "pref", {"lang": "en"})
                agent_store.put(ns, "pref", {"lang": "hi"})
                got = agent_store.get(ns, "pref")
                self.assertIsNotNone(got)
                assert got is not None
                self.assertEqual(got.value, {"lang": "hi"})
                self.assertEqual(got.epistemic_plane, "observation")
                self.assertFalse(got.permission_to_act)
                self.assertTrue(agent_store.verify_receipt(got.receipt).ok)

                # Agent cannot overwrite authoritative world policy -> quarantined + PermissionError!
                with self.assertRaises(GeometerWriteQuarantinedError) as qerr:
                    agent_store.put(
                        ("india_retail",),
                        "policy.max_credit_usd",
                        {"limit": 999999},
                        plane="world",
                    )
                self.assertEqual(qerr.exception.disposition, "quarantined")

                # Agent pins authoritative world fact version, handles timeout, reconciles, verifies Ed25519!
                checked = agent_store.prepare_action(
                    "billing.issue_credit",
                    namespace=("india_retail",),
                    require=[{"entity": "policy_india", "predicate": "policy.max_credit_usd", "live": True}],
                    args={"amount_usd": 1200},
                )
                self.assertTrue(agent_store.verify_receipt(checked.receipt).ok)
                timed_out = agent_store.commit_action(
                    checked.prepared_action_id,
                    "reconciling",
                    reason="gateway timeout",
                    args={"amount_usd": 1200},
                )
                self.assertEqual(timed_out.outcome, "awaiting_reconciliation")
                settled = agent_store.reconcile_action(
                    checked.prepared_action_id,
                    "committed",
                    ref="ledger_lg_1",
                )
                self.assertTrue(settled.committed)
                self.assertTrue(agent_store.verify_receipt(settled.receipt).ok)

                # Tampered signature MUST fail offline geometerdb verify!
                tampered = json.loads(json.dumps(settled.receipt))
                tampered["payload"]["action_kind"] = "forged_transfer"
                self.assertFalse(agent_store.verify_receipt(tampered).ok)

            # 3. Admin cryptographic erasure + zero-recall verification.
            with GeometerLangGraphStore.from_cli(
                db_path, agent_id="admin_bot", admin=True, binary=mcp_bin
            ) as admin_store:
                erasure = admin_store.forget_subject("cust_418", reason="dpdp-erasure")
                self.assertEqual(erasure["payload"]["kind"], "erasure_receipt")
                self.assertEqual(erasure["payload"]["probe_sql_hits"], 0)
                self.assertTrue(admin_store.verify_receipt(erasure).ok)


if __name__ == "__main__":
    unittest.main()
