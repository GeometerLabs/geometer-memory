// Purpose: TypeScript definitions for `@geometer/memory/vercel-ai` Vercel AI SDK integration.
// Why:     Provides complete zero-dependency static typing for `createGeometerMemoryTools` and
//          `createGeometerMemoryMiddleware` compatible with Vercel AI SDK v4/v5 tool & middleware shapes.

import type {
  CheckedAction,
  CommittedAction,
  Fact,
  GeometerDB,
  RequireSpec,
  Rule,
} from "./geometerdb.d.mts";

export type EpistemicPlane = "world" | "experience" | "observation" | "opinion";

export interface ContextReceiptSummary {
  receiptId: string | null;
  snapshotRoot: string | null;
  signature: string | null;
  verifyingKey: string | null;
}

export interface AnnotatedFact extends Fact {
  epistemicPlane: EpistemicPlane | string;
  authorityRank: number;
  provenanceHash: string | null;
}

export interface GeometerReceiptCallbackMeta {
  tool?: string;
  middleware?: string;
  query?: string;
  action?: string;
  preparedActionId?: string;
  factCount?: number;
  injectedFactIds?: string[];
  filteredOutCount?: number;
  verifyingKeyHex?: string;
}

export interface GeometerMemoryToolsOptions {
  agentId: string;
  userId?: string;
  namespace?: string | string[];
  branch?: string;
  defaultPlane?: EpistemicPlane;
  includePlanes?: EpistemicPlane[];
  maxFacts?: number;
  enforcement?: "advisory_only" | "enforced_cas";
  throwOnDeny?: boolean;
  nowMs?: number | (() => number);
  wrapSchema?: <T extends Record<string, unknown>>(schema: T) => unknown;
  onContextReceipt?: (
    receipt: Record<string, unknown>,
    meta: GeometerReceiptCallbackMeta,
  ) => void | Promise<void>;
  onActionPrepared?: (checked: CheckedAction) => void | Promise<void>;
  onActionReconciled?: (settled: CommittedAction) => void | Promise<void>;
}

export interface RecallMemoryResult {
  permissionToAct: false;
  permissionNotice: string;
  facts: AnnotatedFact[];
  filteredOutCount: number;
  contextReceipt: ContextReceiptSummary;
  receipt: Record<string, unknown>;
  verifyingKeyHex: string;
}

export interface RecordObservationResult {
  taskId: string;
  proposalId: string;
  disposition: string;
  reasonCode: string;
  factId: string | null;
  quarantineId: string | null;
  epistemicPlane: EpistemicPlane | string;
  worldMutated: false;
  permissionToAct: false;
}

export interface CheckActionPreconditionsAllowedResult {
  allowed: true;
  permissionToAct: true;
  blocked: false;
  preparedActionId: string;
  preconditions: Record<string, unknown>[];
  facts: Fact[];
  validUntilMs: number;
  summary: string;
  onUnknownOutcome: "reconcile_first";
  contextReceipt: ContextReceiptSummary;
  receipt: Record<string, unknown>;
}

export interface CheckActionPreconditionsDeniedResult {
  allowed: false;
  permissionToAct: false;
  blocked: true;
  reason: string;
  statusCode: number;
  onUnknownOutcome: "reconcile_first";
}

export type CheckActionPreconditionsResult =
  | CheckActionPreconditionsAllowedResult
  | CheckActionPreconditionsDeniedResult;

export interface ReconcileActionResult {
  settled: true;
  receiptId: string;
  outcome: string;
  committed: boolean;
  verdict: string;
  warnings: string[];
  supersedesReceiptId: string | null;
  onUnknownOutcome: "reconcile_first";
  receipt: Record<string, unknown>;
}

export interface VercelAiToolDefinition<TInput, TOutput> {
  description: string;
  parameters: Record<string, unknown>;
  inputSchema: Record<string, unknown>;
  execute: (input: TInput) => Promise<TOutput>;
}

export interface GeometerMemoryToolSet {
  recallMemory: VercelAiToolDefinition<
    { question: string; topK?: number; branch?: string; officialOnly?: boolean },
    RecallMemoryResult
  >;
  recordObservation: VercelAiToolDefinition<
    {
      entity: string;
      predicate: string;
      value: unknown;
      source: string;
      plane?: EpistemicPlane;
      branch?: string;
    },
    RecordObservationResult
  >;
  checkActionPreconditions: VercelAiToolDefinition<
    {
      action: string;
      ask?: string;
      targets?: string[];
      require?: RequireSpec[];
      rules?: Rule[];
      args?: Record<string, unknown>;
      idempotencyKey?: string;
      ttlMs?: number;
      branch?: string;
    },
    CheckActionPreconditionsResult
  >;
  reconcileAction: VercelAiToolDefinition<
    {
      preparedActionId: string;
      outcome: "committed" | "aborted";
      ref?: string;
      reason?: string;
    },
    ReconcileActionResult
  >;
}

export function createGeometerMemoryTools(
  client: Pick<GeometerDB, "ask" | "proposeWrite" | "checkAction" | "reconcileAction">,
  options: GeometerMemoryToolsOptions,
): GeometerMemoryToolSet;

export interface GeometerMemoryMiddlewareOptions {
  agentId: string;
  userId?: string;
  namespace?: string | string[];
  branch?: string;
  topK?: number;
  maxFacts?: number;
  maxContextChars?: number;
  includePlanes?: EpistemicPlane[];
  minAuthority?: number | string;
  nowMs?: number | (() => number);
  failClosedOnRecallError?: boolean;
  extractQuery?: (params: Record<string, unknown>) => string;
  onContextReceipt?: (
    receipt: Record<string, unknown>,
    meta: GeometerReceiptCallbackMeta,
  ) => void | Promise<void>;
  onRecallError?: (
    error: unknown,
    meta: { query: string; agentId: string; userId?: string; branch?: string },
  ) => void | Promise<void>;
}

export interface GeometerMemoryMiddleware {
  middlewareVersion: "v1";
  transformParams: <TParams extends Record<string, unknown>>(input: {
    type?: string;
    params: TParams;
  }) => Promise<TParams>;
}

export function createGeometerMemoryMiddleware(
  client: Pick<GeometerDB, "ask">,
  options: GeometerMemoryMiddlewareOptions,
): GeometerMemoryMiddleware;
