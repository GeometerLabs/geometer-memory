// Purpose: Zero-dependency Vercel AI SDK integration (`createGeometerMemoryTools` and
//          `createGeometerMemoryMiddleware`) for `@geometer/memory`.
// Why:     Lets Vercel AI SDK applications attach scoped, provenance-tagged epistemic memory
//          tools and LanguageModelV1/V2 middleware without external runtime dependencies,
//          enforcing "remembering != permission to act", signed ContextReceipts, fail-closed
//          precondition pinning, reconciliation, and cross-user / expired fact filtering.

const VALID_PLANES = new Set(["world", "experience", "observation", "opinion"]);
const DEFAULT_MAX_CONTEXT_CHARS = 4000;
const DEFAULT_MAX_FACTS = 10;
const REMEMBERING_NOTICE =
  "Remembering is not permission to act. Call checkActionPreconditions to pin live authoritative world preconditions before executing any side effect.";

function assertNonEmptyString(value, fieldName) {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new TypeError(`Expected non-empty string for '${fieldName}'`);
  }
  return value.trim();
}

function normalizeBranch(branch, namespace) {
  if (typeof branch === "string" && branch.trim().length > 0) {
    return branch.trim();
  }
  if (typeof namespace === "string" && namespace.trim().length > 0) {
    return namespace.trim();
  }
  if (Array.isArray(namespace)) {
    for (const seg of namespace) {
      if (typeof seg === "string" && seg.trim().length > 0 && !seg.includes(":")) {
        return seg.trim();
      }
    }
  }
  return undefined;
}

function currentTimeMs(nowMsOption) {
  if (typeof nowMsOption === "function") return Number(nowMsOption());
  if (typeof nowMsOption === "number" && Number.isFinite(nowMsOption)) return nowMsOption;
  return Date.now();
}

function extractReceiptSummary(receipt, verifyingKeyHex) {
  const payload =
    receipt && typeof receipt === "object" && receipt.payload && typeof receipt.payload === "object"
      ? receipt.payload
      : receipt && typeof receipt === "object"
        ? receipt
        : {};
  return {
    receiptId:
      typeof payload.receipt_id === "string"
        ? payload.receipt_id
        : typeof receipt?.receipt_id === "string"
          ? receipt.receipt_id
          : null,
    snapshotRoot:
      typeof payload.memory_snapshot_id === "string"
        ? payload.memory_snapshot_id
        : typeof payload.snapshot_root === "string"
          ? payload.snapshot_root
          : null,
    signature:
      typeof receipt?.signature_hex === "string"
        ? receipt.signature_hex
        : typeof receipt?.signature === "string"
          ? receipt.signature
          : null,
    verifyingKey:
      typeof verifyingKeyHex === "string" && verifyingKeyHex.length > 0
        ? verifyingKeyHex
        : typeof receipt?.signer_public_key_hex === "string"
          ? receipt.signer_public_key_hex
          : null,
  };
}

/**
 * Filter recalled facts defense-in-depth so cross-user, expired, not-yet-valid,
 * or disallowed-plane entries are NEVER surfaced or injected into model prompts.
 */
function filterSafeFacts(facts, { userId, nowMs, includePlanes }) {
  const allowedPlanes =
    Array.isArray(includePlanes) && includePlanes.length > 0
      ? new Set(includePlanes.map((p) => String(p).toLowerCase()))
      : null;

  const safe = [];
  let filteredOutCount = 0;

  for (const fact of Array.isArray(facts) ? facts : []) {
    if (!fact || typeof fact !== "object") {
      filteredOutCount += 1;
      continue;
    }
    // Strict cross-user fence: when bound to a userId, only that user's facts or global policies (null customer) may pass.
    if (userId && fact.customer != null && fact.customer !== "" && fact.customer !== userId) {
      filteredOutCount += 1;
      continue;
    }
    // Bitemporal validity fence: never surface expired or future-dated facts.
    if (
      typeof fact.valid_until_ms === "number" &&
      fact.valid_until_ms > 0 &&
      fact.valid_until_ms <= nowMs
    ) {
      filteredOutCount += 1;
      continue;
    }
    if (typeof fact.valid_from_ms === "number" && fact.valid_from_ms > nowMs) {
      filteredOutCount += 1;
      continue;
    }
    const plane = String(fact.plane ?? (fact.official ? "world" : "observation")).toLowerCase();
    if (allowedPlanes && !allowedPlanes.has(plane)) {
      filteredOutCount += 1;
      continue;
    }
    safe.push({
      ...fact,
      epistemicPlane: plane,
      authorityRank:
        typeof fact.authority_rank === "number" ? fact.authority_rank : fact.official ? 4 : 1,
      provenanceHash: fact.provenance_hash ?? null,
    });
  }

  return { safe, filteredOutCount };
}

function makeToolSchema(schema, wrapSchema) {
  return typeof wrapSchema === "function" ? wrapSchema(schema) : schema;
}

/**
 * Create ready-to-pass Vercel AI SDK tool definitions (`recallMemory`, `recordObservation`,
 * `checkActionPreconditions`, `reconcileAction`) backed by a `GeometerDB` client.
 *
 * Compatible with Vercel AI SDK v4 (`parameters`) and v5 (`inputSchema`) with zero runtime
 * dependencies. Pass `options.wrapSchema` (e.g. `jsonSchema` from `ai`) if you want a
 * framework-wrapped schema object.
 */
export function createGeometerMemoryTools(client, options) {
  if (!client || typeof client !== "object") {
    throw new TypeError("A GeometerDB client instance is required");
  }
  const opts = options ?? {};
  const agentId = assertNonEmptyString(opts.agentId, "options.agentId");
  const userId =
    typeof opts.userId === "string" && opts.userId.trim().length > 0
      ? opts.userId.trim()
      : undefined;
  const defaultBranch = normalizeBranch(opts.branch, opts.namespace);
  const defaultPlane =
    typeof opts.defaultPlane === "string" && opts.defaultPlane.trim().length > 0
      ? opts.defaultPlane.trim().toLowerCase()
      : "observation";
  if (!VALID_PLANES.has(defaultPlane)) {
    throw new TypeError(`Unsupported defaultPlane '${defaultPlane}'`);
  }
  const wrapSchema = opts.wrapSchema;
  const throwOnDeny = Boolean(opts.throwOnDeny);
  const defaultEnforcement = opts.enforcement ?? "advisory_only";

  const recallSchema = makeToolSchema(
    {
      type: "object",
      additionalProperties: false,
      properties: {
        question: {
          type: "string",
          description: "Natural-language or keyword memory recall query.",
        },
        topK: {
          type: "integer",
          minimum: 1,
          maximum: 100,
          description: "Maximum number of authorized facts to return.",
        },
        branch: {
          type: "string",
          description: "Optional taxonomy branch filter overriding the configured namespace.",
        },
        officialOnly: {
          type: "boolean",
          description: "When true, restrict recall to authoritative world facts only.",
        },
      },
      required: ["question"],
    },
    wrapSchema,
  );

  const recordSchema = makeToolSchema(
    {
      type: "object",
      additionalProperties: false,
      properties: {
        entity: { type: "string", description: "Target entity identifier." },
        predicate: { type: "string", description: "Target predicate name." },
        value: { description: "JSON value to record." },
        source: {
          type: "string",
          description: "Mandatory provenance citation supporting this memory write.",
        },
        plane: {
          type: "string",
          enum: ["observation", "experience", "opinion", "world"],
          description:
            "Epistemic plane (default 'observation'; 'world' and protected predicates are quarantined for human review).",
        },
        branch: { type: "string", description: "Optional taxonomy branch filter." },
      },
      required: ["entity", "predicate", "value", "source"],
    },
    wrapSchema,
  );

  const checkActionSchema = makeToolSchema(
    {
      type: "object",
      additionalProperties: false,
      properties: {
        action: {
          type: "string",
          description: "Logical action kind (e.g. 'billing.issue_credit').",
        },
        ask: { type: "string", description: "Optional recall query for action context." },
        targets: {
          type: "array",
          items: { type: "string" },
          description: "Target entity IDs affected by this action.",
        },
        require: {
          type: "array",
          description: "Authoritative world facts that must exist and stay unmodified.",
          items: {
            type: "object",
            properties: {
              entity: { type: "string" },
              predicate: { type: "string" },
              live: { type: "boolean" },
            },
            required: ["entity", "predicate"],
          },
        },
        rules: {
          type: "array",
          description: "Deterministic comparison rules against live facts.",
          items: {
            type: "object",
            properties: {
              arg: { type: "string" },
              op: { type: "string", enum: ["eq", "ne", "lt", "lte", "gt", "gte"] },
              entity: { type: "string" },
              predicate: { type: "string" },
              field: { type: "string" },
            },
            required: ["arg", "op", "entity", "predicate"],
          },
        },
        args: {
          type: "object",
          description: "Canonical action arguments bound by SHA-256 JCS digest.",
        },
        idempotencyKey: { type: "string" },
        ttlMs: { type: "integer", minimum: 1 },
        branch: { type: "string" },
      },
      required: ["action"],
    },
    wrapSchema,
  );

  const reconcileSchema = makeToolSchema(
    {
      type: "object",
      additionalProperties: false,
      properties: {
        preparedActionId: {
          type: "string",
          description: "Prepared action ID currently in awaiting_reconciliation state.",
        },
        outcome: {
          type: "string",
          enum: ["committed", "aborted"],
          description: "Confirmed downstream settlement outcome.",
        },
        ref: {
          type: "string",
          description: "Downstream transaction reference (required when outcome='committed').",
        },
        reason: {
          type: "string",
          description: "Confirmed rollback or abort reason (when outcome='aborted').",
        },
      },
      required: ["preparedActionId", "outcome"],
    },
    wrapSchema,
  );

  const recallMemory = {
    description:
      "Recall permission-scoped facts with epistemic plane, valid-time window, provenance hash, and signed ContextReceipt. Remembering is NOT permission to act.",
    parameters: recallSchema,
    inputSchema: recallSchema,
    execute: async (input) => {
      const question = assertNonEmptyString(input?.question, "question");
      const branch = normalizeBranch(input?.branch, undefined) ?? defaultBranch;
      const topK = input?.topK ?? opts.maxFacts ?? DEFAULT_MAX_FACTS;
      const officialOnly = Boolean(input?.officialOnly);
      const askInput = {
        agent: agentId,
        question,
        customer: userId,
        branch,
        top_k: topK,
        planes: officialOnly ? ["world"] : ["world", "experience", "observation", "opinion"],
        min_authority: officialOnly ? 3 : 0,
      };
      const res = await client.ask(askInput);
      const nowMs = currentTimeMs(opts.nowMs);
      const { safe, filteredOutCount } = filterSafeFacts(res.facts, {
        userId,
        nowMs,
        includePlanes: officialOnly ? ["world"] : opts.includePlanes,
      });
      const contextReceipt = extractReceiptSummary(res.receipt, res.verifying_key_hex);
      if (typeof opts.onContextReceipt === "function") {
        await opts.onContextReceipt(res.receipt, {
          tool: "recallMemory",
          query: question,
          factCount: safe.length,
          filteredOutCount,
          verifyingKeyHex: res.verifying_key_hex ?? "",
        });
      }
      return {
        permissionToAct: false,
        permissionNotice: REMEMBERING_NOTICE,
        facts: safe,
        filteredOutCount,
        contextReceipt,
        receipt: res.receipt,
        verifyingKeyHex: res.verifying_key_hex ?? "",
      };
    },
  };

  const recordObservation = {
    description:
      "Submit a provenance-cited observation, experience, or opinion write through Geometer's epistemic guard. Authoritative world facts are never silently overwritten (routed to quarantine).",
    parameters: recordSchema,
    inputSchema: recordSchema,
    execute: async (input) => {
      const entity = assertNonEmptyString(input?.entity, "entity");
      const predicate = assertNonEmptyString(input?.predicate, "predicate");
      if (input === null || typeof input !== "object" || !("value" in input)) {
        throw new TypeError("Expected 'value' in recordObservation arguments");
      }
      const source = assertNonEmptyString(input.source, "source");
      const plane =
        typeof input.plane === "string" && input.plane.trim().length > 0
          ? input.plane.trim().toLowerCase()
          : defaultPlane;
      if (!VALID_PLANES.has(plane)) {
        throw new TypeError(`Unsupported epistemic plane '${plane}'`);
      }
      const branch = normalizeBranch(input.branch, undefined) ?? defaultBranch;
      const proposal = await client.proposeWrite({
        agent: agentId,
        entity,
        predicate,
        value: input.value,
        source,
        customer: userId,
        branch,
        official: plane === "world",
        plane,
      });
      return {
        taskId: proposal.task_id,
        proposalId: proposal.proposal_id,
        disposition: proposal.disposition,
        reasonCode: proposal.reason_code,
        factId: proposal.fact_id ?? null,
        quarantineId: proposal.quarantine_id ?? null,
        epistemicPlane: plane,
        worldMutated: false,
        permissionToAct: false,
      };
    },
  };

  const checkActionPreconditions = {
    description:
      "Fail-closed pre-action safety check pinning exact live authoritative world fact versions and evaluating deterministic rules before executing any external side effect.",
    parameters: checkActionSchema,
    inputSchema: checkActionSchema,
    execute: async (input) => {
      const action = assertNonEmptyString(input?.action, "action");
      const branch = normalizeBranch(input?.branch, undefined) ?? defaultBranch;
      try {
        const checked = await client.checkAction({
          agent: agentId,
          action,
          customer: userId,
          branch,
          ask: input?.ask,
          targets: input?.targets,
          require: input?.require,
          rules: input?.rules,
          args: input?.args,
          idempotency_key: input?.idempotencyKey,
          ttl_ms: input?.ttlMs,
          enforcement: defaultEnforcement,
        });
        const contextReceipt = extractReceiptSummary(checked.receipt, undefined);
        if (typeof opts.onContextReceipt === "function") {
          await opts.onContextReceipt(checked.receipt, {
            tool: "checkActionPreconditions",
            action,
            preparedActionId: checked.prepared_action_id,
          });
        }
        if (typeof opts.onActionPrepared === "function") {
          await opts.onActionPrepared(checked);
        }
        return {
          allowed: true,
          permissionToAct: true,
          blocked: false,
          preparedActionId: checked.prepared_action_id,
          preconditions: checked.preconditions,
          facts: checked.facts,
          validUntilMs: checked.valid_until_ms,
          summary: checked.summary,
          onUnknownOutcome: "reconcile_first",
          contextReceipt,
          receipt: checked.receipt,
        };
      } catch (err) {
        if (throwOnDeny) throw err;
        return {
          allowed: false,
          permissionToAct: false,
          blocked: true,
          reason: err instanceof Error ? err.message : String(err),
          statusCode:
            err && typeof err === "object" && "statusCode" in err ? Number(err.statusCode) : 0,
          onUnknownOutcome: "reconcile_first",
        };
      }
    },
  };

  const reconcileAction = {
    description:
      "Settle a timed-out or uncertain action (awaiting_reconciliation) fail-closed once downstream state confirms committed (with ref) or aborted, emitting a superseding signed ActionReceipt.",
    parameters: reconcileSchema,
    inputSchema: reconcileSchema,
    execute: async (input) => {
      const preparedActionId = assertNonEmptyString(
        input?.preparedActionId ?? input?.id,
        "preparedActionId",
      );
      const outcome = assertNonEmptyString(input?.outcome, "outcome").toLowerCase();
      if (outcome !== "committed" && outcome !== "aborted") {
        throw new TypeError("reconcileAction outcome must be 'committed' or 'aborted'");
      }
      if (outcome === "committed") {
        assertNonEmptyString(input?.ref, "ref");
      }
      const settled = await client.reconcileAction({
        id: preparedActionId,
        outcome,
        ref: input?.ref,
        reason: input?.reason,
      });
      if (typeof opts.onActionReconciled === "function") {
        await opts.onActionReconciled(settled);
      }
      return {
        settled: true,
        receiptId: settled.receipt_id,
        outcome: settled.outcome,
        committed: Boolean(settled.committed),
        verdict: settled.verdict,
        warnings: settled.warnings ?? [],
        supersedesReceiptId: settled.supersedes_receipt_id ?? null,
        onUnknownOutcome: "reconcile_first",
        receipt: settled.receipt,
      };
    },
  };

  return {
    recallMemory,
    recordObservation,
    checkActionPreconditions,
    reconcileAction,
  };
}

function extractLatestUserQuery(prompt) {
  if (!Array.isArray(prompt)) return "";
  for (let i = prompt.length - 1; i >= 0; i -= 1) {
    const msg = prompt[i];
    if (!msg || msg.role !== "user") continue;
    if (typeof msg.content === "string") {
      return msg.content.trim();
    }
    if (Array.isArray(msg.content)) {
      const parts = msg.content
        .filter((p) => p && p.type === "text" && typeof p.text === "string")
        .map((p) => p.text.trim())
        .filter(Boolean);
      if (parts.length > 0) return parts.join(" ");
    }
  }
  return "";
}

function formatBoundedContextBlock(facts, receiptSummary, maxContextChars) {
  const header =
    `[GEOMETER_MEMORY_CONTEXT permission_to_act=false` +
    (receiptSummary.receiptId ? ` receipt_id=${receiptSummary.receiptId}` : "") +
    (receiptSummary.snapshotRoot ? ` snapshot_root=${receiptSummary.snapshotRoot}` : "") +
    `]\n${REMEMBERING_NOTICE}\n`;
  const footer = "[/GEOMETER_MEMORY_CONTEXT]";

  const lines = [];
  const injectedFactIds = [];
  let usedChars = header.length + footer.length;

  for (const fact of facts) {
    const validUntil =
      typeof fact.valid_until_ms === "number" && fact.valid_until_ms > 0 && fact.valid_until_ms < 9e15
        ? String(fact.valid_until_ms)
        : "open";
    const prov = fact.provenanceHash ? ` provenance=${String(fact.provenanceHash).slice(0, 16)}` : "";
    const serializedVal = JSON.stringify(fact.value);
    const line = `- [plane=${fact.epistemicPlane} official=${Boolean(fact.official)} fact_id=${fact.fact_id} entity=${fact.entity} predicate=${fact.predicate}${prov} valid_until=${validUntil}] ${serializedVal}\n`;

    if (usedChars + line.length > maxContextChars) {
      break;
    }
    usedChars += line.length;
    lines.push(line);
    injectedFactIds.push(fact.fact_id);
  }

  if (lines.length === 0) {
    return { text: "", injectedFactIds: [] };
  }
  return {
    text: `${header}${lines.join("")}${footer}`,
    injectedFactIds,
  };
}

function injectSystemContext(prompt, contextText) {
  const cloned = Array.isArray(prompt) ? prompt.map((m) => ({ ...m })) : [];
  if (cloned.length > 0 && cloned[0]?.role === "system") {
    const existing = cloned[0].content;
    if (typeof existing === "string") {
      cloned[0] = {
        ...cloned[0],
        content: existing.trim().length > 0 ? `${existing}\n\n${contextText}` : contextText,
      };
    } else if (Array.isArray(existing)) {
      cloned[0] = {
        ...cloned[0],
        content: [...existing, { type: "text", text: contextText }],
      };
    } else {
      cloned.unshift({ role: "system", content: contextText });
    }
    return cloned;
  }
  cloned.unshift({ role: "system", content: contextText });
  return cloned;
}

/**
 * Create a Vercel AI SDK LanguageModelV1/V2 middleware (`transformParams`) that recalls
 * permission-scoped Geometer facts, strips cross-user and expired entries defense-in-depth,
 * injects a bounded provenance-tagged context block with `permission_to_act=false`, and
 * reports the signed `ContextReceipt` via `options.onContextReceipt`.
 */
export function createGeometerMemoryMiddleware(client, options) {
  if (!client || typeof client !== "object") {
    throw new TypeError("A GeometerDB client instance is required");
  }
  const opts = options ?? {};
  const agentId = assertNonEmptyString(opts.agentId, "options.agentId");
  const userId =
    typeof opts.userId === "string" && opts.userId.trim().length > 0
      ? opts.userId.trim()
      : undefined;
  const branch = normalizeBranch(opts.branch, opts.namespace);
  const topK = opts.topK ?? opts.maxFacts ?? DEFAULT_MAX_FACTS;
  const maxFacts = opts.maxFacts ?? topK;
  const maxContextChars = Math.max(256, Number(opts.maxContextChars ?? DEFAULT_MAX_CONTEXT_CHARS));
  const includePlanes = opts.includePlanes;
  const minAuthority = opts.minAuthority ?? 0;
  const failClosedOnRecallError = Boolean(opts.failClosedOnRecallError);

  return {
    middlewareVersion: "v1",
    async transformParams({ params }) {
      if (!params || typeof params !== "object") return params;
      const query =
        typeof opts.extractQuery === "function"
          ? String(opts.extractQuery(params) ?? "").trim()
          : extractLatestUserQuery(params.prompt);
      if (!query) return params;

      let res;
      try {
        res = await client.ask({
          agent: agentId,
          question: query,
          customer: userId,
          branch,
          top_k: topK,
          planes: includePlanes ?? ["world", "experience", "observation", "opinion"],
          min_authority: minAuthority,
        });
      } catch (err) {
        if (typeof opts.onRecallError === "function") {
          await opts.onRecallError(err, { query, agentId, userId, branch });
        }
        if (failClosedOnRecallError) throw err;
        return params;
      }

      const nowMs = currentTimeMs(opts.nowMs);
      const { safe, filteredOutCount } = filterSafeFacts(res.facts, {
        userId,
        nowMs,
        includePlanes,
      });
      const boundedFacts = safe.slice(0, maxFacts);
      const receiptSummary = extractReceiptSummary(res.receipt, res.verifying_key_hex);
      const { text, injectedFactIds } = formatBoundedContextBlock(
        boundedFacts,
        receiptSummary,
        maxContextChars,
      );

      if (typeof opts.onContextReceipt === "function") {
        await opts.onContextReceipt(res.receipt, {
          middleware: "geometerMemory",
          query,
          injectedFactIds,
          filteredOutCount,
          verifyingKeyHex: res.verifying_key_hex ?? "",
        });
      }

      if (!text) {
        return params;
      }

      return {
        ...params,
        prompt: injectSystemContext(params.prompt, text),
      };
    },
  };
}
