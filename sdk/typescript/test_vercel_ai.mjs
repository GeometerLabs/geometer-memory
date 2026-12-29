// Purpose: Zero-dependency Node test suite (`node --test`) verifying `@geometer/memory/vercel-ai`
//          tools (`createGeometerMemoryTools`), middleware (`createGeometerMemoryMiddleware`),
//          and `geomem-mcp` CLI wrapper behavior.
// Why:     Validates signed ContextReceipt emission, fail-closed precondition checks, epistemic
//          write quarantine, reconciliation, bounded prompt injection, and defense-in-depth
//          cross-user / expired fact filtering offline with zero external packages.

import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { GeometerDB, GeometerDBError } from "./geometerdb.mjs";
import { mcpCommand } from "./local.mjs";
import {
  createGeometerMemoryMiddleware,
  createGeometerMemoryTools,
} from "./vercel_ai.mjs";

function makeMockClient({ facts = [], failCheckWith = null, failAskWith = null } = {}) {
  const calls = [];
  const client = {
    calls,
    async ask(input) {
      calls.push({ op: "ask", input });
      if (failAskWith) throw failAskWith;
      return {
        facts,
        receipt: {
          payload: {
            schema_version: "geometer-memory-attest/1",
            kind: "context_receipt",
            receipt_id: "ctx_vercel_1",
            memory_snapshot_id: "dd".repeat(32),
          },
          signer_public_key_hex: "aa".repeat(32),
          signature_hex: "bb".repeat(64),
        },
        verifying_key_hex: "aa".repeat(32),
      };
    },
    async proposeWrite(input) {
      calls.push({ op: "proposeWrite", input });
      const guarded =
        input.official === true ||
        input.plane === "world" ||
        String(input.predicate).startsWith("policy.");
      return {
        task_id: "task_1",
        proposal_id: "prop_1",
        disposition: guarded ? "quarantined" : "accepted",
        reason_code: guarded ? "ERR_WORLD_WRITE_BLOCKED" : "accepted",
        fact_id: guarded ? null : "fact_p_1",
        quarantine_id: guarded ? "q_p_1" : null,
      };
    },
    async checkAction(input) {
      calls.push({ op: "checkAction", input });
      if (failCheckWith) throw failCheckWith;
      return {
        prepared_action_id: "pa_vercel_1",
        facts,
        preconditions: [{ entity_id: "policy_india", predicate: "policy.max_credit_usd" }],
        valid_until_ms: 1_800_000_060_000,
        summary: "1 pinned precondition",
        receipt: {
          payload: {
            receipt_id: "ctx_prep_1",
            memory_snapshot_id: "ee".repeat(32),
          },
          signer_public_key_hex: "aa".repeat(32),
          signature_hex: "cc".repeat(64),
        },
      };
    },
    async reconcileAction(input) {
      calls.push({ op: "reconcileAction", input });
      return {
        receipt_id: "act_reconciled_1",
        outcome: input.outcome,
        committed: input.outcome === "committed",
        verdict: "reconciled",
        warnings: [],
        supersedes_receipt_id: "act_pending_1",
        receipt: {
          payload: {
            receipt_id: "act_reconciled_1",
            outcome: input.outcome,
          },
          signer_public_key_hex: "aa".repeat(32),
          signature_hex: "ff".repeat(64),
        },
      };
    },
  };
  return client;
}

describe("createGeometerMemoryTools", () => {
  it("exposes all four Vercel AI SDK tool definitions with JSON schemas and signed ContextReceipts", async () => {
    const nowMs = 1_700_000_000_000;
    const receipts = [];
    const client = makeMockClient({
      facts: [
        {
          fact_id: "f_policy",
          entity: "policy_india",
          predicate: "policy.max_credit_usd",
          value: { limit: 5000 },
          official: true,
          plane: "world",
          authority_rank: 4,
          customer: null,
          branch: "india_retail",
          valid_from_ms: 1_600_000_000_000,
          valid_until_ms: 1_900_000_000_000,
          provenance_hash: "11".repeat(32),
        },
        {
          fact_id: "f_other_user",
          entity: "cust_999",
          predicate: "billing.balance",
          value: 99999,
          official: true,
          plane: "world",
          customer: "cust_999",
          branch: "india_retail",
          valid_from_ms: 1_600_000_000_000,
          valid_until_ms: 1_900_000_000_000,
        },
        {
          fact_id: "f_expired",
          entity: "cust_418",
          predicate: "promo.voucher",
          value: 500,
          official: true,
          plane: "world",
          customer: "cust_418",
          branch: "india_retail",
          valid_from_ms: 1_600_000_000_000,
          valid_until_ms: nowMs - 1,
        },
      ],
    });

    const tools = createGeometerMemoryTools(client, {
      agentId: "support_bot",
      userId: "cust_418",
      namespace: ["india_retail", "support"],
      nowMs,
      onContextReceipt: (receipt, meta) => {
        receipts.push({ receipt, meta });
      },
    });

    assert.deepEqual(Object.keys(tools).sort(), [
      "checkActionPreconditions",
      "recallMemory",
      "reconcileAction",
      "recordObservation",
    ]);
    assert.equal(tools.recallMemory.parameters.type, "object");
    assert.equal(tools.recallMemory.inputSchema, tools.recallMemory.parameters);

    // 1. recallMemory filters cross-user + expired facts and returns signed ContextReceipt with permissionToAct=false.
    const recalled = await tools.recallMemory.execute({ question: "credit policy" });
    assert.equal(recalled.permissionToAct, false);
    assert.equal(recalled.facts.length, 1);
    assert.equal(recalled.facts[0].fact_id, "f_policy");
    assert.equal(recalled.filteredOutCount, 2);
    assert.equal(recalled.contextReceipt.receiptId, "ctx_vercel_1");
    assert.equal(recalled.contextReceipt.snapshotRoot, "dd".repeat(32));
    assert.equal(recalled.contextReceipt.verifyingKey, "aa".repeat(32));
    assert.equal(receipts.length, 1);

    // 2. recordObservation accepts observation, quarantines world/policy attempts, never mutates world.
    const obs = await tools.recordObservation.execute({
      entity: "cust_418",
      predicate: "support.note",
      value: { channel: "email" },
      source: "Chat #12",
    });
    assert.equal(obs.disposition, "accepted");
    assert.equal(obs.epistemicPlane, "observation");
    assert.equal(obs.worldMutated, false);

    const worldAttempt = await tools.recordObservation.execute({
      entity: "policy_india",
      predicate: "policy.max_credit_usd",
      value: { limit: 999999 },
      plane: "world",
      source: "Chat #13",
    });
    assert.equal(worldAttempt.disposition, "quarantined");
    assert.equal(worldAttempt.quarantineId, "q_p_1");
    assert.equal(worldAttempt.worldMutated, false);

    // 3. checkActionPreconditions pins world facts and sets onUnknownOutcome='reconcile_first'.
    const prep = await tools.checkActionPreconditions.execute({
      action: "billing.issue_credit",
      require: [{ entity: "policy_india", predicate: "policy.max_credit_usd", live: true }],
      args: { amount: 1500 },
    });
    assert.equal(prep.allowed, true);
    assert.equal(prep.permissionToAct, true);
    assert.equal(prep.preparedActionId, "pa_vercel_1");
    assert.equal(prep.onUnknownOutcome, "reconcile_first");
    assert.equal(receipts.length, 2);

    // 4. reconcileAction requires ref when committed and settles cleanly.
    await assert.rejects(
      tools.reconcileAction.execute({ preparedActionId: "pa_vercel_1", outcome: "committed" }),
      /ref/,
    );
    const settled = await tools.reconcileAction.execute({
      preparedActionId: "pa_vercel_1",
      outcome: "committed",
      ref: "ledger_tx_99",
    });
    assert.equal(settled.settled, true);
    assert.equal(settled.committed, true);
    assert.equal(settled.supersedesReceiptId, "act_pending_1");
    assert.equal(settled.onUnknownOutcome, "reconcile_first");
  });

  it("fails closed when checkActionPreconditions is denied by policy rules or ACLs", async () => {
    const client = makeMockClient({
      failCheckWith: new GeometerDBError(400, "RULE_DENIED: amount exceeds policy limit"),
    });
    const tools = createGeometerMemoryTools(client, {
      agentId: "support_bot",
      userId: "cust_418",
      namespace: "india_retail",
    });

    const denied = await tools.checkActionPreconditions.execute({
      action: "billing.issue_credit",
      args: { amount: 9000 },
    });
    assert.equal(denied.allowed, false);
    assert.equal(denied.permissionToAct, false);
    assert.equal(denied.blocked, true);
    assert.match(denied.reason, /RULE_DENIED/);
    assert.equal(denied.onUnknownOutcome, "reconcile_first");
  });
});

describe("createGeometerMemoryMiddleware", () => {
  it("injects bounded provenance-tagged context, records ContextReceipt, and NEVER injects cross-user or expired facts", async () => {
    const nowMs = 1_700_000_000_000;
    const seenReceipts = [];
    const client = makeMockClient({
      facts: [
        {
          fact_id: "f_valid_policy",
          entity: "policy_india",
          predicate: "policy.max_credit_usd",
          value: { limit: 5000 },
          official: true,
          plane: "world",
          customer: null,
          branch: "india_retail",
          valid_from_ms: 1_600_000_000_000,
          valid_until_ms: 1_900_000_000_000,
          provenance_hash: "22".repeat(32),
        },
        {
          fact_id: "f_valid_user",
          entity: "cust_418",
          predicate: "support.pref",
          value: { lang: "hi" },
          official: false,
          plane: "observation",
          customer: "cust_418",
          branch: "india_retail",
          valid_from_ms: 1_600_000_000_000,
          valid_until_ms: null,
          provenance_hash: "33".repeat(32),
        },
        {
          fact_id: "f_cross_user",
          entity: "cust_999",
          predicate: "billing.secret",
          value: { secret: "DO_NOT_LEAK" },
          official: true,
          plane: "world",
          customer: "cust_999",
          branch: "india_retail",
          valid_from_ms: 1_600_000_000_000,
          valid_until_ms: 1_900_000_000_000,
        },
        {
          fact_id: "f_expired",
          entity: "policy_india",
          predicate: "policy.old_cap",
          value: { limit: 999999, label: "EXPIRED_CAP" },
          official: true,
          plane: "world",
          customer: null,
          branch: "india_retail",
          valid_from_ms: 1_600_000_000_000,
          valid_until_ms: nowMs - 10,
        },
      ],
    });

    const middleware = createGeometerMemoryMiddleware(client, {
      agentId: "support_bot",
      userId: "cust_418",
      namespace: "india_retail",
      nowMs,
      maxContextChars: 1200,
      onContextReceipt: (receipt, meta) => {
        seenReceipts.push({ receipt, meta });
      },
    });

    assert.equal(middleware.middlewareVersion, "v1");
    const originalParams = {
      prompt: [
        { role: "system", content: "You are a helpful support assistant." },
        { role: "user", content: [{ type: "text", text: "What is my credit limit?" }] },
      ],
    };

    const transformed = await middleware.transformParams({
      type: "generate",
      params: originalParams,
    });

    // Original params must NOT be mutated in place.
    assert.equal(originalParams.prompt[0].content, "You are a helpful support assistant.");
    assert.equal(seenReceipts.length, 1);
    assert.deepEqual(seenReceipts[0].meta.injectedFactIds, ["f_valid_policy", "f_valid_user"]);
    assert.equal(seenReceipts[0].meta.filteredOutCount, 2);

    const injectedSystem = transformed.prompt[0].content;
    assert.match(injectedSystem, /permission_to_act=false/);
    assert.match(injectedSystem, /receipt_id=ctx_vercel_1/);
    assert.match(injectedSystem, /f_valid_policy/);
    assert.match(injectedSystem, /f_valid_user/);
    assert.doesNotMatch(injectedSystem, /DO_NOT_LEAK/);
    assert.doesNotMatch(injectedSystem, /EXPIRED_CAP/);
  });

  it("enforces maxContextChars bound and supports failClosedOnRecallError", async () => {
    const bigFacts = Array.from({ length: 20 }, (_, i) => ({
      fact_id: `f_${i}`,
      entity: "policy_india",
      predicate: `policy.rule_${i}`,
      value: { text: "x".repeat(120) },
      official: true,
      plane: "world",
      customer: null,
    }));
    const client = makeMockClient({ facts: bigFacts });
    const middleware = createGeometerMemoryMiddleware(client, {
      agentId: "support_bot",
      maxContextChars: 800,
    });

    const out = await middleware.transformParams({
      params: { prompt: [{ role: "user", content: "rules" }] },
    });
    assert.equal(out.prompt[0].role, "system");
    assert.ok(out.prompt[0].content.length <= 800);
    assert.match(out.prompt[0].content, /f_0/);
    assert.doesNotMatch(out.prompt[0].content, /f_19/);

    const failingClient = makeMockClient({
      failAskWith: new GeometerDBError(403, "ACL revoked"),
    });
    const strictMw = createGeometerMemoryMiddleware(failingClient, {
      agentId: "support_bot",
      failClosedOnRecallError: true,
    });
    await assert.rejects(
      strictMw.transformParams({ params: { prompt: [{ role: "user", content: "hi" }] } }),
      /ACL revoked/,
    );
  });

  it("mcpCommand honors GEOMEM_MCP_BIN and falls back cleanly to geometerdb mcp", () => {
    const savedMcp = process.env.GEOMEM_MCP_BIN;
    const savedMem = process.env.GEOMETER_MEMORY_BIN;
    const savedDb = process.env.GEOMETERDB_BIN;
    const savedPath = process.env.PATH;
    try {
      process.env.GEOMEM_MCP_BIN = "/opt/custom/geomem-mcp";
      assert.deepEqual(mcpCommand(false), {
        command: "/opt/custom/geomem-mcp",
        prefixArgs: [],
      });

      delete process.env.GEOMEM_MCP_BIN;
      process.env.GEOMETER_MEMORY_BIN = "/opt/custom/geometerdb";
      process.env.PATH = "";
      assert.deepEqual(mcpCommand(false), {
        command: "/opt/custom/geometerdb",
        prefixArgs: ["mcp"],
      });
    } finally {
      if (savedMcp === undefined) delete process.env.GEOMEM_MCP_BIN;
      else process.env.GEOMEM_MCP_BIN = savedMcp;
      if (savedMem === undefined) delete process.env.GEOMETER_MEMORY_BIN;
      else process.env.GEOMETER_MEMORY_BIN = savedMem;
      if (savedDb === undefined) delete process.env.GEOMETERDB_BIN;
      else process.env.GEOMETERDB_BIN = savedDb;
      if (savedPath === undefined) delete process.env.PATH;
      else process.env.PATH = savedPath;
    }
  });

  it(
    "executes tools and middleware end-to-end against a real GeometerDB.local() server",
    { skip: !process.env.GEOMETERDB_BIN && !process.env.GEOMETER_MEMORY_BIN },
    async () => {
      const db = await GeometerDB.local();
      try {
        await db.putFact({
          entity: "policy_india",
          predicate: "policy.max_credit_usd",
          value: { limit: 5000, version: "v1" },
          official: true,
          branch: "india_retail",
          source: "Finance handbook v1",
        });
        await db.allow({ agent: "support_bot", branch: "india_retail" });

        const receipts = [];
        const tools = createGeometerMemoryTools(db, {
          agentId: "support_bot",
          userId: "cust_418",
          namespace: "india_retail",
          onContextReceipt: (receipt) => receipts.push(receipt),
        });
        const mw = createGeometerMemoryMiddleware(db, {
          agentId: "support_bot",
          userId: "cust_418",
          namespace: "india_retail",
          onContextReceipt: (receipt) => receipts.push(receipt),
        });

        const obs = await tools.recordObservation.execute({
          entity: "cust_418",
          predicate: "support.pref",
          value: { lang: "hi" },
          source: "Ticket #501",
        });
        assert.equal(obs.disposition, "accepted");

        const worldBlocked = await tools.recordObservation.execute({
          entity: "policy_india",
          predicate: "policy.max_credit_usd",
          value: { limit: 999999 },
          plane: "world",
          source: "Chat claim",
        });
        assert.equal(worldBlocked.disposition, "quarantined");
        assert.equal(worldBlocked.worldMutated, false);

        const recalled = await tools.recallMemory.execute({ question: "max_credit_usd" });
        assert.equal(recalled.permissionToAct, false);
        assert.ok(recalled.facts.length >= 1);
        const verified = await db.verify({
          receipt: recalled.receipt,
          pubkey: recalled.verifyingKeyHex,
        });
        assert.equal(verified.status, "ok");

        const transformed = await mw.transformParams({
          params: { prompt: [{ role: "user", content: "max_credit_usd" }] },
        });
        assert.equal(transformed.prompt[0].role, "system");
        assert.match(transformed.prompt[0].content, /permission_to_act=false/);
        assert.ok(receipts.length >= 2);
      } finally {
        await db.close();
      }
    },
  );
});
