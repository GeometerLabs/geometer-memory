// Purpose: Standalone stdio MCP (Model Context Protocol) JSON-RPC 2.0 server (`geomem-mcp` and
//          `geometerdb mcp`) exposing epistemic memory recall, guarded writes, action precondition
//          pinning/commit/reconciliation, procedural memory, admin-gated subject erasure, MCP
//          resources (`geomem://status`, `geomem://verify-key`), and MCP prompts
//          (`guarded_recall_before_action`) over newline-delimited stdin/stdout JSON-RPC.
// Why:     Gives Claude Desktop, Claude Code, Cursor, and Antigravity a safe, zero-daemon,
//          fail-closed developer product that enforces "remembering != permission to act",
//          epistemic plane separation, agent ∩ user ACLs, and offline-verifiable signed receipts.
// Architectural layer: crates/geometerdb-cli (standalone MCP server for coding & AI agents).

use std::io::{self, BufRead, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use geometerdb::db::resolve_branch_name;
use geometerdb::GeometerDb;
use geometerdb_core::acl::{evaluate_acl, AclTarget, Operation, PrincipalContext};
use geometerdb_core::authority::AuthorityTier;
use geometerdb_core::bitemporal::{is_visible, TemporalQuery, INFINITY_TS};
use geometerdb_core::epistemic::EpistemicPlane;
use geometerdb_core::receipt::ContextReceipt;
use geometerdb_core::taxonomy::PrefixCode;
use geometerdb_query::{RecallHit, RecallRequest};
use serde_json::{json, Value};

use crate::serve::{Principal, ScopedCall};

/// Supported MCP protocol versions ordered newest-first for negotiation.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &[
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
];

/// Latest default MCP protocol version returned when the client omits or sends an unknown version.
pub const MCP_PROTOCOL_VERSION: &str = SUPPORTED_PROTOCOL_VERSIONS[0];

const PROCEDURE_PREDICATE: &str = "procedure.approved";
const RESOURCE_STATUS_URI: &str = "geomem://status";
const RESOURCE_VERIFY_KEY_URI: &str = "geomem://verify-key";
const PROMPT_GUARDED_RECALL: &str = "guarded_recall_before_action";

const REMEMBERING_NOTICE: &str = "Remembering is not permission to act. Call memory_prepare_action to pin live authoritative world preconditions before executing any external side effect.";

/// Run the newline-delimited JSON-RPC 2.0 MCP server on process stdin/stdout.
///
/// All diagnostic logs go exclusively to `stderr` so `stdout` carries only valid JSON-RPC frames.
pub fn run_mcp_stdio(db: GeometerDb, agent: &str, admin: bool) -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_mcp_stdio_with_io(db, agent, admin, stdin.lock(), stdout.lock())
}

/// Run the MCP JSON-RPC 2.0 server loop against arbitrary `BufRead`/`Write` streams (used by
/// both `run_mcp_stdio` and end-to-end stdio unit tests).
pub fn run_mcp_stdio_with_io<R: BufRead, W: Write>(
    db: GeometerDb,
    agent: &str,
    admin: bool,
    reader: R,
    writer: W,
) -> Result<(), String> {
    let principal = if admin {
        eprintln!("Administrator MCP session. The connected client can grant access, publish facts, approve procedures, and erase customer records.");
        Principal::Admin
    } else {
        let bound = Principal::agent(agent)?;
        eprintln!("Agent MCP session for {agent}. Access follows this principal's grants.");
        bound
    };
    let pubkey = db.verifying_key_hex();
    eprintln!(
        "geomem-mcp server ready (tenant={}, pubkey={}...)",
        db.tenant_id(),
        &pubkey[..16.min(pubkey.len())]
    );

    let mut out = io::BufWriter::new(writer);
    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("Failed reading MCP stdin: {e}"))?;
        if let Some(resp) = handle_jsonrpc_line(&db, principal, &line) {
            let encoded = serde_json::to_string(&resp)
                .map_err(|e| format!("Failed encoding JSON-RPC response: {e}"))?;
            writeln!(out, "{encoded}").map_err(|e| format!("Failed writing MCP stdout: {e}"))?;
            out.flush()
                .map_err(|e| format!("Failed flushing MCP stdout: {e}"))?;
        }
    }

    Ok(())
}

/// Negotiate the MCP protocol version against `SUPPORTED_PROTOCOL_VERSIONS`.
fn negotiate_protocol_version(params: &Value) -> &'static str {
    if let Some(requested) = params.get("protocolVersion").and_then(Value::as_str) {
        for &supported in SUPPORTED_PROTOCOL_VERSIONS {
            if supported == requested {
                return supported;
            }
        }
    }
    MCP_PROTOCOL_VERSION
}

/// Process a single JSON-RPC 2.0 request line and return an optional JSON-RPC 2.0 response value.
/// Returns `None` for blank lines and notifications (such as `notifications/initialized`).
pub(crate) fn handle_jsonrpc_line(
    db: &GeometerDb,
    principal: Principal<'_>,
    line: &str,
) -> Option<Value> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    let msg: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(err) => {
            return Some(jsonrpc_error(
                Value::Null,
                -32700,
                &format!("Parse error: {err}"),
            ));
        }
    };

    let id = msg.get("id").cloned();
    let method = match msg.get("method").and_then(Value::as_str) {
        Some(m) => m,
        None => {
            let resp_id = id?;
            return Some(jsonrpc_error(
                resp_id,
                -32600,
                "Invalid Request: missing 'method'",
            ));
        }
    };

    // Notifications do not receive a JSON-RPC response.
    if method == "notifications/initialized"
        || (method.starts_with("notifications/") && id.is_none())
    {
        return None;
    }

    let resp_id = id.unwrap_or(Value::Null);
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => {
            let negotiated = negotiate_protocol_version(&params);
            Some(jsonrpc_ok(
                resp_id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "resources": { "subscribe": false, "listChanged": false },
                        "prompts": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "geomem-mcp",
                        "title": "Geometer Memory MCP Server",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": format!(
                        "{REMEMBERING_NOTICE} On unknown or timed-out downstream action outcomes, reconcile first via memory_reconcile_action rather than retrying blindly."
                    )
                }),
            ))
        }
        "ping" => Some(jsonrpc_ok(resp_id, json!({}))),
        "tools/list" => Some(jsonrpc_ok(
            resp_id,
            json!({ "tools": tool_definitions(principal) }),
        )),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(jsonrpc_error(
                    resp_id,
                    -32602,
                    "Invalid params: missing tool 'name'",
                ));
            };
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));

            match call_tool(db, principal, name, &args) {
                Ok(ToolOutcome::Ok(val)) => {
                    let text =
                        serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                    Some(jsonrpc_ok(
                        resp_id,
                        json!({
                            "content": [
                                { "type": "text", "text": text }
                            ],
                            "isError": false
                        }),
                    ))
                }
                Ok(ToolOutcome::ToolError(msg)) => Some(jsonrpc_ok(
                    resp_id,
                    json!({
                        "content": [
                            { "type": "text", "text": msg }
                        ],
                        "isError": true
                    }),
                )),
                Err((code, msg)) => Some(jsonrpc_error(resp_id, code, &msg)),
            }
        }
        "resources/list" => Some(jsonrpc_ok(
            resp_id,
            json!({ "resources": resource_definitions() }),
        )),
        "resources/read" => {
            let Some(uri) = params.get("uri").and_then(Value::as_str) else {
                return Some(jsonrpc_error(
                    resp_id,
                    -32602,
                    "Invalid params: missing resource 'uri'",
                ));
            };
            match read_resource(db, principal, uri) {
                Ok(contents) => Some(jsonrpc_ok(resp_id, json!({ "contents": contents }))),
                Err((code, msg)) => Some(jsonrpc_error(resp_id, code, &msg)),
            }
        }
        "prompts/list" => Some(jsonrpc_ok(
            resp_id,
            json!({ "prompts": prompt_definitions() }),
        )),
        "prompts/get" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(jsonrpc_error(
                    resp_id,
                    -32602,
                    "Invalid params: missing prompt 'name'",
                ));
            };
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match get_prompt(name, &arguments, principal) {
                Ok(prompt) => Some(jsonrpc_ok(resp_id, prompt)),
                Err((code, msg)) => Some(jsonrpc_error(resp_id, code, &msg)),
            }
        }
        other => Some(jsonrpc_error(
            resp_id,
            -32601,
            &format!("Method not found: {other}"),
        )),
    }
}

enum ToolOutcome {
    Ok(Value),
    ToolError(String),
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        }
    })
}

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(i64::MAX as u128) as i64)
        .unwrap_or(1_700_000_000_000)
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Missing required string argument '{key}'"))
}

fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn opt_str_any<'a>(args: &'a Value, keys: &[&str]) -> Option<&'a str> {
    for &key in keys {
        if let Some(v) = opt_str(args, key) {
            return Some(v);
        }
    }
    None
}

fn parse_plane(raw: &str) -> Result<EpistemicPlane, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "world" => Ok(EpistemicPlane::World),
        "experience" => Ok(EpistemicPlane::Experience),
        "observation" => Ok(EpistemicPlane::Observation),
        "opinion" => Ok(EpistemicPlane::Opinion),
        other => Err(format!(
            "Unsupported epistemic plane '{other}'. Expected 'world', 'experience', 'observation', or 'opinion'."
        )),
    }
}

fn parse_authority(val: &Value) -> Result<AuthorityTier, String> {
    if let Some(rank) = val.as_u64() {
        if rank <= 4 {
            return AuthorityTier::from_rank(rank as u8)
                .ok_or_else(|| format!("Invalid authority_rank '{rank}'"));
        }
        return Err(format!("Invalid authority_rank '{rank}'. Expected 0..=4."));
    }
    if let Some(s) = val.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "user_claim" | "0" => Ok(AuthorityTier::UserClaim),
            "extracted_proposed" | "1" => Ok(AuthorityTier::ExtractedProposed),
            "deterministic_rule" | "2" => Ok(AuthorityTier::DeterministicRule),
            "human_approved" | "3" => Ok(AuthorityTier::HumanApproved),
            "supplied" | "4" => Ok(AuthorityTier::Supplied),
            other => Err(format!(
                "Unsupported min_authority '{other}'. Expected 0..=4 or tier name."
            )),
        };
    }
    Err("min_authority must be an integer 0..=4 or tier name".to_string())
}

fn resolve_tool_agent<'a>(
    principal: Principal<'a>,
    args: &'a Value,
) -> Result<&'a str, String> {
    match principal {
        Principal::Agent(bound) => {
            if let Some(requested) = args.get("agent").and_then(Value::as_str) {
                if requested != bound {
                    return Err("Use the configured agent identity".to_string());
                }
            }
            Ok(bound)
        }
        Principal::Admin => req_str(args, "agent"),
    }
}

fn context_receipt_summary(db: &GeometerDb, receipt: &ContextReceipt) -> Value {
    json!({
        "receipt_id": receipt.payload.receipt_id,
        "snapshot_root": receipt.payload.memory_snapshot_id,
        "taxonomy_snapshot_id": receipt.payload.taxonomy_snapshot_id,
        "as_of_ms": receipt.payload.as_of,
        "signature": receipt.signature_hex,
        "verifying_key": receipt.signer_public_key_hex,
        "key_id": db.key_id(),
    })
}

fn format_recall_hit(
    hit: &RecallHit,
    skeleton: Option<&geometerdb_core::taxonomy::TaxonomySkeleton>,
) -> Value {
    let official =
        hit.plane == EpistemicPlane::World && hit.authority_tier >= AuthorityTier::HumanApproved;
    let branch = resolve_branch_name(hit.branch_prefix_hex.as_deref(), skeleton);
    let provenance_hash = hit
        .episode_sha256
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| hit.fact_digest.clone());
    json!({
        "fact_id": hit.fact_id,
        "entity": hit.entity_id,
        "predicate": hit.predicate,
        "value": hit.value,
        "epistemic_plane": hit.plane.as_str(),
        "authority_tier": hit.authority_tier.as_str(),
        "authority_rank": hit.authority_tier.rank(),
        "official": official,
        "customer": hit.subject_id,
        "branch": branch,
        "valid_from_ms": hit.valid_from,
        "valid_until_ms": hit.valid_to,
        "recorded_at_ms": hit.recorded_at,
        "provenance_hash": provenance_hash,
        "fact_digest": hit.fact_digest,
        "episode_sha256": hit.episode_sha256,
        "score": hit.score,
    })
}

// ---------------------------------------------------------------------------
// Resources & Prompts
// ---------------------------------------------------------------------------

fn resource_definitions() -> Value {
    json!([
        {
            "uri": RESOURCE_STATUS_URI,
            "name": "Geometer Memory Status",
            "description": "Live tenant snapshot root, ACL revision, active fact count, pending quarantine count, and principal session mode (non-PII diagnostic metadata).",
            "mimeType": "application/json"
        },
        {
            "uri": RESOURCE_VERIFY_KEY_URI,
            "name": "Geometer Memory Verifying Key",
            "description": "Ed25519 public verifying key, key_id, and attestation schema metadata for offline verification of ContextReceipt, ActionReceipt, and ErasureReceipt envelopes.",
            "mimeType": "application/json"
        }
    ])
}

fn read_resource(
    db: &GeometerDb,
    principal: Principal<'_>,
    uri: &str,
) -> Result<Value, (i64, String)> {
    match uri {
        RESOURCE_STATUS_URI => {
            let st = db.status().map_err(|e| (-32603, e.to_string()))?;
            let (mode, bound_agent) = match principal {
                Principal::Admin => ("admin", Value::Null),
                Principal::Agent(a) => ("agent", Value::String(a.to_string())),
            };
            let payload = json!({
                "tenant": st.tenant_id,
                "schema_version": st.schema_version,
                "active_facts": st.active_facts,
                "pending_quarantine": st.pending_quarantine,
                "action_commits": st.action_commits,
                "acl_revision": st.acl_revision,
                "snapshot_root": st.snapshot_root,
                "hydrated": st.hydrated,
                "principal_mode": mode,
                "bound_agent": bound_agent,
                "invariant": "remembering_is_not_permission_to_act"
            });
            let text =
                serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
            Ok(json!([
                {
                    "uri": RESOURCE_STATUS_URI,
                    "mimeType": "application/json",
                    "text": text
                }
            ]))
        }
        RESOURCE_VERIFY_KEY_URI => {
            let payload = json!({
                "tenant": db.tenant_id(),
                "verifying_key_hex": db.verifying_key_hex(),
                "key_id": db.key_id(),
                "algorithm": "Ed25519",
                "attest_schema_version": "geometer-memory-attest/1"
            });
            let text =
                serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
            Ok(json!([
                {
                    "uri": RESOURCE_VERIFY_KEY_URI,
                    "mimeType": "application/json",
                    "text": text
                }
            ]))
        }
        other => Err((-32002, format!("Resource not found: {other}"))),
    }
}

fn prompt_definitions() -> Value {
    json!([
        {
            "name": PROMPT_GUARDED_RECALL,
            "description": "Step-by-step safety workflow enforcing Geometer Memory's core invariant: remembering is not permission to act. Guides scoped recall, epistemic plane inspection, world-fact precondition pinning, and fail-closed reconciliation.",
            "arguments": [
                {
                    "name": "action",
                    "description": "Target external action kind (e.g. 'billing.issue_credit').",
                    "required": false
                },
                {
                    "name": "customer",
                    "description": "Optional delegated customer or data-subject identifier (agent ∩ user scope).",
                    "required": false
                },
                {
                    "name": "branch",
                    "description": "Optional taxonomy branch or namespace.",
                    "required": false
                }
            ]
        }
    ])
}

fn get_prompt(
    name: &str,
    arguments: &Value,
    principal: Principal<'_>,
) -> Result<Value, (i64, String)> {
    if name != PROMPT_GUARDED_RECALL {
        return Err((-32602, format!("Unknown prompt '{name}'")));
    }
    let action = opt_str(arguments, "action").unwrap_or("<target_action>");
    let customer = opt_str_any(arguments, &["customer", "user_id", "subject_id"]);
    let branch = opt_str_any(arguments, &["branch", "namespace"]);
    let identity_line = match principal {
        Principal::Admin => "Session mode: administrator (explicitly specify the acting agent).".to_string(),
        Principal::Agent(a) => format!("Session identity: bound agent '{a}' (caller scope enforced automatically)."),
    };
    let scope_line = format!(
        "Scope: branch={}, customer={}.",
        branch.unwrap_or("org"),
        customer.unwrap_or("<none>")
    );

    let text = format!(
        "Follow Geometer Memory's guarded recall-before-action workflow for `{action}`.\n\
         {identity_line}\n\
         {scope_line}\n\n\
         1. **Scoped Recall (Read-Only, `permission_to_act: false`)**: Call `memory_recall` (and `memory_recall_procedures` if a governed SOP applies) with the exact `branch` and `customer` scope. Record the returned `context_receipt.receipt_id` and `snapshot_root`.\n\
         2. **Epistemic Plane & Authority Check**: Inspect `epistemic_plane` (`world`, `experience`, `observation`, `opinion`), `authority_rank`, `valid_from_ms`/`valid_until_ms`, and `provenance_hash`. NEVER treat `opinion` or `observation` entries as authoritative `world` policy facts, and NEVER attempt to overwrite authoritative `world` facts directly.\n\
         3. **Pin Live Preconditions (`memory_prepare_action`)**: Before calling any external tool with side effects, call `memory_prepare_action` listing required authoritative `world` facts (`require`) and deterministic `rules` + `args`. Proceed ONLY if preparation succeeds within its `valid_until_ms` TTL.\n\
         4. **Commit or Fail-Closed Reconcile**: After the external call, record the result via `memory_commit_action`. If the downstream tool times out or returns an unknown outcome (`on_unknown_outcome: \"reconcile_first\"`), record `outcome: \"reconciling\"` and NEVER retry blindly — inspect downstream state first and finalize with `memory_reconcile_action`."
    );

    Ok(json!({
        "description": "Guarded recall-before-action safety protocol for Geometer Memory MCP clients.",
        "messages": [
            {
                "role": "user",
                "content": {
                    "type": "text",
                    "text": text
                }
            }
        ]
    }))
}

// ---------------------------------------------------------------------------
// Tool allowlists & dispatch
// ---------------------------------------------------------------------------

/// Legacy scoped `geometerdb_*` tools routed through `serve::ScopedCall`.
fn legacy_scoped_tool(name: &str) -> Option<ScopedCall> {
    match name {
        "geometerdb_ask" => Some(ScopedCall::Ask),
        "geometerdb_check_action" => Some(ScopedCall::Check),
        "geometerdb_propose_write" => Some(ScopedCall::Propose),
        _ => None,
    }
}

/// The same allowlist controls discovery (`tools/list`) and invocation (`tools/call`).
/// Hiding a tool in `tools/list` alone cannot prevent an arbitrary `tools/call` request.
fn is_agent_allowed_tool(name: &str) -> bool {
    matches!(
        name,
        "memory_recall"
            | "memory_record"
            | "memory_prepare_action"
            | "memory_commit_action"
            | "memory_reconcile_action"
            | "memory_recall_procedures"
            | "memory_propose_procedure"
            | "geometerdb_ask"
            | "geometerdb_check_action"
            | "geometerdb_propose_write"
    )
}

fn call_tool(
    db: &GeometerDb,
    principal: Principal<'_>,
    name: &str,
    args: &Value,
) -> Result<ToolOutcome, (i64, String)> {
    // Check legacy scoped tools first (preserves exact ScopedCall contract).
    if let Some(call) = legacy_scoped_tool(name) {
        let bytes = serde_json::to_vec(args).map_err(|e| (-32602, e.to_string()))?;
        let response = call.run(db, principal, &bytes);
        let result: Value =
            serde_json::from_slice(&response.body).map_err(|e| (-32603, e.to_string()))?;
        return Ok(if response.status == 200 {
            ToolOutcome::Ok(result)
        } else {
            ToolOutcome::ToolError(result["error"].as_str().unwrap_or("Tool failed").into())
        });
    }

    // Modern `geomem-mcp` agent-scoped tools.
    match name {
        "memory_recall" => return Ok(tool_memory_recall(db, principal, args)),
        "memory_record" => return Ok(tool_memory_record(db, principal, args)),
        "memory_prepare_action" => return Ok(tool_memory_prepare_action(db, principal, args)),
        "memory_commit_action" => return Ok(tool_memory_commit_action(db, principal, args)),
        "memory_reconcile_action" => return Ok(tool_memory_reconcile_action(db, principal, args)),
        "memory_recall_procedures" => return Ok(tool_memory_recall_procedures(db, principal, args)),
        "memory_propose_procedure" => return Ok(tool_memory_propose_procedure(db, principal, args)),
        _ => {}
    }

    // Everything else is strictly admin-gated.
    if !matches!(principal, Principal::Admin) {
        return Ok(ToolOutcome::ToolError(
            "Tool unavailable to this agent".to_string(),
        ));
    }

    match name {
        "memory_forget" => Ok(tool_memory_forget(db, args)),
        "memory_approve_procedure" => Ok(tool_memory_approve_procedure(db, args)),
        "geometerdb_put_fact" => Ok(tool_put_fact(db, args)),
        "geometerdb_allow" => Ok(tool_allow(db, args)),
        "geometerdb_commit_action" => Ok(tool_commit_action(db, args)),
        "geometerdb_reconcile_action" => Ok(tool_reconcile_action(db, args)),
        "geometerdb_explain_action" => Ok(tool_explain_action(db, args)),
        "geometerdb_forget_customer" => Ok(tool_forget_customer(db, args)),
        other => Err((-32602, format!("Unknown tool '{other}'"))),
    }
}

// ---------------------------------------------------------------------------
// Modern `geomem-mcp` Tool Implementations
// ---------------------------------------------------------------------------

fn tool_memory_recall(db: &GeometerDb, principal: Principal<'_>, args: &Value) -> ToolOutcome {
    let question = match opt_str_any(args, &["question", "query"]) {
        Some(q) => q.to_string(),
        None => {
            // Allow empty string query only when explicitly passed as `""`.
            match args
                .get("question")
                .or_else(|| args.get("query"))
                .and_then(Value::as_str)
            {
                Some(q) => q.trim().to_string(),
                None => {
                    return ToolOutcome::ToolError(
                        "Missing required string argument 'question' (or 'query')".to_string(),
                    );
                }
            }
        }
    };

    let agent = match resolve_tool_agent(principal, args) {
        Ok(a) => a,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let customer = opt_str_any(args, &["customer", "user_id", "subject_id"]);
    let branch = opt_str_any(args, &["branch", "namespace"]);
    let top_k = args
        .get("top_k")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1, 200))
        .unwrap_or(10);
    let as_of = args
        .get("as_of_ms")
        .and_then(Value::as_i64)
        .unwrap_or_else(now_unix_ms);
    let recorded_as_of = args.get("recorded_as_of_ms").and_then(Value::as_i64);
    let official_only = args
        .get("official_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let planes = if let Some(arr) = args.get("planes").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let Some(s) = item.as_str() else {
                return ToolOutcome::ToolError("Each entry in 'planes' must be a string".to_string());
            };
            match parse_plane(s) {
                Ok(p) => out.push(p),
                Err(e) => return ToolOutcome::ToolError(e),
            }
        }
        if out.is_empty() {
            vec![
                EpistemicPlane::World,
                EpistemicPlane::Experience,
                EpistemicPlane::Observation,
                EpistemicPlane::Opinion,
            ]
        } else {
            out
        }
    } else if official_only {
        vec![EpistemicPlane::World]
    } else {
        vec![
            EpistemicPlane::World,
            EpistemicPlane::Experience,
            EpistemicPlane::Observation,
            EpistemicPlane::Opinion,
        ]
    };

    let min_authority = if let Some(raw_min) = args.get("min_authority") {
        match parse_authority(raw_min) {
            Ok(t) => t,
            Err(e) => return ToolOutcome::ToolError(e),
        }
    } else if official_only {
        AuthorityTier::HumanApproved
    } else {
        AuthorityTier::UserClaim
    };

    let resolved_principal = match db.resolve_principal(agent, customer, false) {
        Ok(p) => p,
        Err(e) => return ToolOutcome::ToolError(e.to_string()),
    };

    let mut req = RecallRequest::action_grade(question, as_of);
    req.recorded_as_of = recorded_as_of;
    req.branch_id = branch.map(str::to_string);
    req.subject_id = customer.map(str::to_string);
    req.planes = planes;
    req.min_authority = min_authority;
    req.include_unverified_proposals = args
        .get("include_unverified_proposals")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    req.top_k = top_k;

    let resp = match db.engine().recall(&resolved_principal, &req) {
        Ok(r) => r,
        Err(e) => return ToolOutcome::ToolError(e.to_string()),
    };
    let skeleton = db.load_taxonomy_skeleton_opt().ok().flatten();
    let facts: Vec<Value> = resp
        .facts
        .iter()
        .map(|h| format_recall_hit(h, skeleton.as_ref()))
        .collect();
    let unverified: Vec<Value> = resp
        .unverified_proposals
        .iter()
        .map(|h| format_recall_hit(h, skeleton.as_ref()))
        .collect();

    ToolOutcome::Ok(json!({
        "permission_to_act": false,
        "permission_notice": REMEMBERING_NOTICE,
        "facts": facts,
        "unverified_proposals": unverified,
        "context_receipt": context_receipt_summary(db, &resp.receipt),
        "receipt": resp.receipt,
        "verifying_key_hex": db.verifying_key_hex(),
    }))
}

fn tool_memory_record(db: &GeometerDb, principal: Principal<'_>, args: &Value) -> ToolOutcome {
    let entity = match req_str(args, "entity") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let predicate = match req_str(args, "predicate") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let Some(value) = args.get("value").cloned() else {
        return ToolOutcome::ToolError("Missing required argument 'value'".to_string());
    };
    let plane = match opt_str(args, "plane") {
        Some(raw) => match parse_plane(raw) {
            Ok(p) => p,
            Err(e) => return ToolOutcome::ToolError(e),
        },
        None => {
            if args.get("official").and_then(Value::as_bool) == Some(true) {
                EpistemicPlane::World
            } else {
                EpistemicPlane::Observation
            }
        }
    };
    let customer = opt_str_any(args, &["customer", "user_id", "subject_id"]);
    let branch = opt_str_any(args, &["branch", "namespace"]);
    let source = opt_str(args, "source");

    // Non-admin agents MUST always supply source provenance and MUST go through the guarded
    // task-proposal merge pipeline so authoritative `world` facts can NEVER be silently mutated.
    if matches!(principal, Principal::Agent(_)) && source.is_none() {
        return ToolOutcome::ToolError(
            "Agent memory_record requires a non-empty 'source' provenance citation".to_string(),
        );
    }

    let agent = match resolve_tool_agent(principal, args) {
        Ok(a) => a,
        Err(e) => return ToolOutcome::ToolError(e),
    };

    let mut builder = db.propose(agent, entity, predicate, value).in_plane(plane);
    if let Some(src) = source {
        builder = builder.from_source(src);
    }
    if let Some(c) = customer {
        builder = builder.for_customer(c);
    }
    if let Some(b) = branch {
        builder = builder.in_branch(b);
    }
    if args.get("official").and_then(Value::as_bool) == Some(true) {
        builder = builder.as_official();
    }

    match builder.submit_and_merge() {
        Ok(res) => ToolOutcome::Ok(json!({
            "task_id": res.task_id,
            "proposal_id": res.proposal_id,
            "disposition": res.disposition,
            "reason_code": res.reason_code,
            "epistemic_plane": plane.as_str(),
            "fact_id": res.fact_id,
            "quarantine_id": res.quarantine_id,
            "world_mutated": false,
            "permission_to_act": false
        })),
        Err(e) => ToolOutcome::ToolError(e.to_string()),
    }
}

fn tool_memory_prepare_action(
    db: &GeometerDb,
    principal: Principal<'_>,
    args: &Value,
) -> ToolOutcome {
    let mut normalized = match args.as_object() {
        Some(map) => map.clone(),
        None => return ToolOutcome::ToolError("Arguments must be a JSON object".to_string()),
    };

    // Map convenient aliases (`user_id`/`subject_id` -> `customer`, `namespace` -> `branch`).
    if !normalized.contains_key("customer") {
        if let Some(c) = opt_str_any(args, &["user_id", "subject_id"]) {
            normalized.insert("customer".to_string(), Value::String(c.to_string()));
        }
    }
    if !normalized.contains_key("branch") {
        if let Some(b) = opt_str(args, "namespace") {
            normalized.insert("branch".to_string(), Value::String(b.to_string()));
        }
    }
    normalized.remove("user_id");
    normalized.remove("subject_id");
    normalized.remove("namespace");

    let bytes = match serde_json::to_vec(&Value::Object(normalized)) {
        Ok(b) => b,
        Err(e) => return ToolOutcome::ToolError(e.to_string()),
    };
    let response = ScopedCall::Check.run(db, principal, &bytes);
    let mut result: Value = match serde_json::from_slice(&response.body) {
        Ok(v) => v,
        Err(e) => return ToolOutcome::ToolError(e.to_string()),
    };
    if response.status != 200 {
        return ToolOutcome::ToolError(
            result["error"]
                .as_str()
                .unwrap_or("Action precondition preparation denied")
                .to_string(),
        );
    }

    if let Some(obj) = result.as_object_mut() {
        obj.insert("permission_to_act".to_string(), Value::Bool(true));
        obj.insert(
            "on_unknown_outcome".to_string(),
            Value::String("reconcile_first".to_string()),
        );
        if let Ok(receipt) = serde_json::from_value::<ContextReceipt>(
            obj.get("receipt").cloned().unwrap_or(Value::Null),
        ) {
            obj.insert(
                "context_receipt".to_string(),
                context_receipt_summary(db, &receipt),
            );
        }
        obj.insert(
            "verifying_key_hex".to_string(),
            Value::String(db.verifying_key_hex()),
        );
    }
    ToolOutcome::Ok(result)
}

fn verify_prepared_action_ownership(
    db: &GeometerDb,
    principal: Principal<'_>,
    prepared_action_id: &str,
    args: &Value,
) -> Result<(), String> {
    if let Principal::Agent(bound) = principal {
        if opt_str(args, "connector_id").is_some() || args.get("executed_at_ms").is_some() {
            return Err(
                "Only a trusted administrator/connector may supply connector_id or executed_at_ms"
                    .to_string(),
            );
        }
        let prepared = db
            .engine()
            .store()
            .get_prepared_action(db.tenant_id(), prepared_action_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("Prepared action '{prepared_action_id}' not found"))?;
        if prepared.principal_id != bound {
            return Err(format!(
                "Agent '{bound}' cannot commit or reconcile prepared action owned by another principal"
            ));
        }
    }
    Ok(())
}

fn tool_memory_commit_action(
    db: &GeometerDb,
    principal: Principal<'_>,
    args: &Value,
) -> ToolOutcome {
    let id = match opt_str_any(args, &["id", "prepared_action_id"]) {
        Some(s) => s,
        None => {
            return ToolOutcome::ToolError(
                "Missing required string argument 'id' (or 'prepared_action_id')".to_string(),
            );
        }
    };
    if let Err(msg) = verify_prepared_action_ownership(db, principal, id, args) {
        return ToolOutcome::ToolError(msg);
    }
    let mut normalized = args.clone();
    if let Some(obj) = normalized.as_object_mut() {
        obj.insert("id".to_string(), Value::String(id.to_string()));
    }
    match tool_commit_action(db, &normalized) {
        ToolOutcome::Ok(mut val) => {
            if let Some(obj) = val.as_object_mut() {
                let awaiting = obj
                    .get("outcome")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s == "awaiting_reconciliation");
                obj.insert(
                    "on_unknown_outcome".to_string(),
                    Value::String("reconcile_first".to_string()),
                );
                obj.insert("reconciliation_required".to_string(), Value::Bool(awaiting));
                obj.insert(
                    "verifying_key_hex".to_string(),
                    Value::String(db.verifying_key_hex()),
                );
            }
            ToolOutcome::Ok(val)
        }
        err => err,
    }
}

fn tool_memory_reconcile_action(
    db: &GeometerDb,
    principal: Principal<'_>,
    args: &Value,
) -> ToolOutcome {
    let id = match opt_str_any(args, &["id", "prepared_action_id"]) {
        Some(s) => s,
        None => {
            return ToolOutcome::ToolError(
                "Missing required string argument 'id' (or 'prepared_action_id')".to_string(),
            );
        }
    };
    if let Err(msg) = verify_prepared_action_ownership(db, principal, id, args) {
        return ToolOutcome::ToolError(msg);
    }
    let mut normalized = args.clone();
    if let Some(obj) = normalized.as_object_mut() {
        obj.insert("id".to_string(), Value::String(id.to_string()));
    }
    match tool_reconcile_action(db, &normalized) {
        ToolOutcome::Ok(mut val) => {
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "on_unknown_outcome".to_string(),
                    Value::String("reconcile_first".to_string()),
                );
                obj.insert(
                    "verifying_key_hex".to_string(),
                    Value::String(db.verifying_key_hex()),
                );
            }
            ToolOutcome::Ok(val)
        }
        err => err,
    }
}

fn validate_linked_world_policies(
    db: &GeometerDb,
    principal: &PrincipalContext,
    procedure_value: &Value,
    as_of: i64,
) -> Result<(Vec<Value>, Vec<Value>), String> {
    let Some(links) = procedure_value
        .get("linked_policies")
        .and_then(Value::as_array)
    else {
        return Ok((Vec::new(), Vec::new()));
    };

    let store = db.engine().store();
    let tenant_id = db.tenant_id();
    let query_time = TemporalQuery {
        as_of,
        recorded_as_of: None,
    };

    let mut valid_links = Vec::new();
    let mut invalid_links = Vec::new();

    for link in links {
        let Some(entity) = link.get("entity").and_then(Value::as_str).map(str::trim) else {
            invalid_links.push(json!({ "link": link, "reason": "malformed_policy_link" }));
            continue;
        };
        let Some(predicate) = link.get("predicate").and_then(Value::as_str).map(str::trim) else {
            invalid_links.push(json!({ "link": link, "reason": "malformed_policy_link" }));
            continue;
        };
        if entity.is_empty() || predicate.is_empty() {
            invalid_links.push(json!({ "link": link, "reason": "empty_policy_reference" }));
            continue;
        }

        let active = store
            .get_active_world_fact(tenant_id, entity, predicate, as_of)
            .map_err(|e| e.to_string())?;
        let Some(pol) = active else {
            invalid_links.push(json!({
                "entity": entity,
                "predicate": predicate,
                "reason": "linked_world_policy_missing_or_expired"
            }));
            continue;
        };

        if pol.erased
            || pol.authority_tier < AuthorityTier::HumanApproved
            || !is_visible(&pol.bitemporal_window(), &query_time)
        {
            invalid_links.push(json!({
                "entity": entity,
                "predicate": predicate,
                "reason": "linked_world_policy_expired_or_unapproved"
            }));
            continue;
        }

        let branch_prefix = pol
            .branch_prefix_hex
            .as_deref()
            .and_then(|h| hex::decode(h).ok())
            .map(PrefixCode);
        let acl = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.to_string(),
                branch_prefix,
                sensitivity: pol.sensitivity,
                plane: pol.plane,
                subject_id: pol.subject_id.clone(),
                operation: Operation::ReadFact,
            },
        );
        if !acl.allowed {
            invalid_links.push(json!({
                "entity": entity,
                "predicate": predicate,
                "reason": "linked_world_policy_acl_denied"
            }));
            continue;
        }

        if let Some(expected_fid) = link.get("expected_fact_id").and_then(Value::as_str) {
            if pol.fact_id != expected_fid {
                invalid_links.push(json!({
                    "entity": entity,
                    "predicate": predicate,
                    "expected_fact_id": expected_fid,
                    "actual_fact_id": pol.fact_id,
                    "reason": "linked_world_policy_superseded"
                }));
                continue;
            }
        }
        if let Some(expected_ver) = link.get("expected_version") {
            let actual_ver = pol
                .value_json
                .as_ref()
                .and_then(|v| v.get("version"));
            if actual_ver != Some(expected_ver) {
                invalid_links.push(json!({
                    "entity": entity,
                    "predicate": predicate,
                    "expected_version": expected_ver,
                    "actual_version": actual_ver,
                    "reason": "linked_world_policy_version_changed"
                }));
                continue;
            }
        }

        valid_links.push(json!({
            "entity": pol.entity_id,
            "predicate": pol.predicate,
            "fact_id": pol.fact_id,
            "fact_digest": pol.fact_digest,
            "authority_rank": pol.authority_tier.rank(),
            "valid_from_ms": pol.valid_from,
            "valid_until_ms": pol.valid_to,
        }));
    }

    Ok((valid_links, invalid_links))
}

fn tool_memory_recall_procedures(
    db: &GeometerDb,
    principal: Principal<'_>,
    args: &Value,
) -> ToolOutcome {
    let agent = match resolve_tool_agent(principal, args) {
        Ok(a) => a,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let customer = opt_str_any(args, &["customer", "user_id", "subject_id"]);
    let branch = opt_str_any(args, &["branch", "namespace"]);
    let query = opt_str_any(args, &["query", "question"]).unwrap_or("");
    let top_k = args
        .get("top_k")
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(1, 100))
        .unwrap_or(10);
    let as_of = args
        .get("as_of_ms")
        .and_then(Value::as_i64)
        .unwrap_or_else(now_unix_ms);

    let resolved_principal = match db.resolve_principal(agent, customer, false) {
        Ok(p) => p,
        Err(e) => return ToolOutcome::ToolError(e.to_string()),
    };

    let mut req = RecallRequest::action_grade(query, as_of);
    req.branch_id = branch.map(str::to_string);
    req.subject_id = customer.map(str::to_string);
    req.planes = vec![EpistemicPlane::World];
    req.min_authority = AuthorityTier::HumanApproved;
    req.top_k = (top_k * 4).max(64);

    let resp = match db.engine().recall(&resolved_principal, &req) {
        Ok(r) => r,
        Err(e) => return ToolOutcome::ToolError(e.to_string()),
    };
    let skeleton = db.load_taxonomy_skeleton_opt().ok().flatten();

    let mut active_procedures = Vec::new();
    let mut invalidated_procedures = Vec::new();

    for hit in &resp.facts {
        if hit.predicate != PROCEDURE_PREDICATE
            || hit.plane != EpistemicPlane::World
            || hit.authority_tier < AuthorityTier::HumanApproved
        {
            continue;
        }
        // Honor both bitemporal `valid_to` and optional procedure-level `valid_until_ms`.
        let payload_expired = hit
            .value
            .get("valid_until_ms")
            .and_then(Value::as_i64)
            .is_some_and(|exp| exp <= as_of);
        if hit.valid_to != INFINITY_TS && hit.valid_to <= as_of || payload_expired {
            invalidated_procedures.push(json!({
                "fact_id": hit.fact_id,
                "entity": hit.entity_id,
                "procedure_id": hit.value.get("procedure_id").cloned().unwrap_or(Value::Null),
                "status": "expired",
                "reason": "procedure_valid_window_expired"
            }));
            continue;
        }

        let (valid_links, invalid_links) =
            match validate_linked_world_policies(db, &resolved_principal, &hit.value, as_of) {
                Ok(pair) => pair,
                Err(e) => return ToolOutcome::ToolError(e),
            };

        if !invalid_links.is_empty() {
            invalidated_procedures.push(json!({
                "fact_id": hit.fact_id,
                "entity": hit.entity_id,
                "procedure_id": hit.value.get("procedure_id").cloned().unwrap_or(Value::Null),
                "status": "invalidated",
                "reason": "linked_world_policy_invalid",
                "invalid_policies": invalid_links
            }));
            continue;
        }

        let mut item = format_recall_hit(hit, skeleton.as_ref());
        if let Some(obj) = item.as_object_mut() {
            obj.insert("status".to_string(), Value::String("active".to_string()));
            obj.insert("linked_policies_valid".to_string(), Value::Bool(true));
            obj.insert("linked_policy_facts".to_string(), Value::Array(valid_links));
        }
        active_procedures.push(item);
        if active_procedures.len() >= top_k {
            break;
        }
    }

    ToolOutcome::Ok(json!({
        "permission_to_act": false,
        "permission_notice": REMEMBERING_NOTICE,
        "procedures": active_procedures,
        "invalidated_procedures": invalidated_procedures,
        "context_receipt": context_receipt_summary(db, &resp.receipt),
        "receipt": resp.receipt,
        "verifying_key_hex": db.verifying_key_hex(),
    }))
}

fn tool_memory_propose_procedure(
    db: &GeometerDb,
    principal: Principal<'_>,
    args: &Value,
) -> ToolOutcome {
    let agent = match resolve_tool_agent(principal, args) {
        Ok(a) => a,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let procedure_id = match req_str(args, "procedure_id") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let name = match req_str(args, "name") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let source = match req_str(args, "source") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let Some(raw_steps) = args.get("steps").and_then(Value::as_array) else {
        return ToolOutcome::ToolError(
            "Missing required array argument 'steps' (list of step strings)".to_string(),
        );
    };
    let steps: Vec<String> = raw_steps
        .iter()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if steps.is_empty() {
        return ToolOutcome::ToolError(
            "Procedure 'steps' must contain at least one non-empty step".to_string(),
        );
    }

    let linked_policies = args
        .get("linked_policies")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let trigger = opt_str(args, "trigger").unwrap_or("");
    let version = args.get("version").and_then(Value::as_u64).unwrap_or(1);
    let valid_until_ms = args.get("valid_until_ms").and_then(Value::as_i64);
    let customer = opt_str_any(args, &["customer", "user_id", "subject_id"]);
    let branch = opt_str_any(args, &["branch", "namespace"]);

    let mut value = json!({
        "procedure_id": procedure_id,
        "name": name,
        "trigger": trigger,
        "steps": steps,
        "linked_policies": linked_policies,
        "version": version,
    });
    if let Some(exp) = valid_until_ms {
        value["valid_until_ms"] = json!(exp);
    }

    let entity = format!("procedure:{procedure_id}");
    // Candidate procedures ALWAYS target World + guarded so they enter quarantine
    // (`pending_human_approval`) and NEVER activate until an administrator confirms.
    let mut builder = db
        .propose(agent, entity, PROCEDURE_PREDICATE, value)
        .from_source(source)
        .as_official()
        .guarded();
    if let Some(c) = customer {
        builder = builder.for_customer(c);
    }
    if let Some(b) = branch {
        builder = builder.in_branch(b);
    }

    match builder.submit_and_merge() {
        Ok(res) => ToolOutcome::Ok(json!({
            "status": "pending_human_approval",
            "activated": false,
            "procedure_id": procedure_id,
            "disposition": res.disposition,
            "reason_code": res.reason_code,
            "task_id": res.task_id,
            "proposal_id": res.proposal_id,
            "quarantine_id": res.quarantine_id,
        })),
        Err(e) => ToolOutcome::ToolError(e.to_string()),
    }
}

fn tool_memory_approve_procedure(db: &GeometerDb, args: &Value) -> ToolOutcome {
    let quarantine_id = match req_str(args, "quarantine_id") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let approve = args
        .get("approve")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let note = opt_str(args, "note").unwrap_or("");
    match db.resolve_quarantine(quarantine_id, approve, note) {
        Ok(()) => ToolOutcome::Ok(json!({
            "ok": true,
            "quarantine_id": quarantine_id,
            "approved": approve,
            "status": if approve { "approved" } else { "rejected" },
        })),
        Err(e) => ToolOutcome::ToolError(e.to_string()),
    }
}

fn tool_memory_forget(db: &GeometerDb, args: &Value) -> ToolOutcome {
    let customer = match opt_str_any(args, &["customer", "subject_id", "user_id"]) {
        Some(s) => s,
        None => {
            return ToolOutcome::ToolError(
                "Missing required string argument 'customer' (or 'subject_id')".to_string(),
            );
        }
    };
    let reason = opt_str(args, "reason").unwrap_or("user-request");

    match db.forget(customer, reason) {
        Ok(receipt) => ToolOutcome::Ok(json!({
            "subject_erased": true,
            "all_probes_zero": receipt.payload.all_probes_zero(),
            "key_epoch_destroyed": receipt.payload.key_epoch_destroyed,
            "probes": {
                "sql_hits": receipt.payload.probe_sql_hits,
                "bm25_hits": receipt.payload.probe_bm25_hits,
                "vector_hits": receipt.payload.probe_vector_hits,
                "ppr_hits": receipt.payload.probe_ppr_hits,
            },
            "erasure_receipt": receipt,
            "receipt": receipt,
            "verifying_key_hex": db.verifying_key_hex(),
        })),
        Err(err) => ToolOutcome::ToolError(err.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Legacy `geometerdb_*` Admin Tool Implementations
// ---------------------------------------------------------------------------

fn tool_put_fact(db: &GeometerDb, args: &Value) -> ToolOutcome {
    let entity = match req_str(args, "entity") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let predicate = match req_str(args, "predicate") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let Some(value) = args.get("value").cloned() else {
        return ToolOutcome::ToolError("Missing required argument 'value'".to_string());
    };

    let mut builder = db.put_fact(entity, predicate, value);
    if args.get("official").and_then(Value::as_bool) == Some(false) {
        builder = builder.note();
    } else {
        builder = builder.official();
    }
    if let Some(customer) = opt_str(args, "customer") {
        builder = builder.for_customer(customer);
    }
    if let Some(branch) = opt_str(args, "branch") {
        builder = builder.in_branch(branch);
    }
    if let Some(source) = opt_str(args, "source") {
        builder = builder.source(source);
    }
    if let Some(search_text) = opt_str(args, "search_text") {
        builder = builder.search_text(search_text);
    }
    if let Some(valid_until_ms) = args.get("valid_until_ms").and_then(Value::as_i64) {
        builder = builder.valid_until(valid_until_ms);
    }

    match builder.save() {
        Ok(fact) => ToolOutcome::Ok(json!({ "fact": fact })),
        Err(err) => ToolOutcome::ToolError(err.to_string()),
    }
}

fn tool_allow(db: &GeometerDb, args: &Value) -> ToolOutcome {
    let agent = match req_str(args, "agent") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };

    let mut builder = db.allow(agent);
    if let Some(branch) = opt_str(args, "branch") {
        builder = builder.in_branch(branch);
    }
    if let Some(branches) = args.get("branches").and_then(Value::as_array) {
        for b in branches.iter().filter_map(Value::as_str) {
            if !b.trim().is_empty() {
                builder = builder.in_branch(b.trim());
            }
        }
    }
    if let Some(customer) = opt_str(args, "customer") {
        builder = builder.for_customer(customer);
    }
    if args.get("admin").and_then(Value::as_bool) == Some(true) {
        builder = builder.admin();
    }

    match builder.save() {
        Ok(acl_revision) => ToolOutcome::Ok(json!({ "acl_revision": acl_revision })),
        Err(err) => ToolOutcome::ToolError(err.to_string()),
    }
}

fn tool_commit_action(db: &GeometerDb, args: &Value) -> ToolOutcome {
    let id = match req_str(args, "id") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let outcome = opt_str(args, "outcome").unwrap_or("committed");

    let mut builder = db.commit(id);
    builder = match outcome.to_ascii_lowercase().as_str() {
        "committed" => builder.confirmed(opt_str(args, "ref").unwrap_or("")),
        "aborted" => builder.aborted(opt_str(args, "reason").unwrap_or("external_aborted")),
        "reconciling" | "timed_out" => {
            builder.timed_out(opt_str(args, "reason").unwrap_or("external_timeout"))
        }
        other => {
            return ToolOutcome::ToolError(format!(
                "Invalid outcome '{other}'. Expected 'committed', 'aborted', or 'reconciling'."
            ));
        }
    };

    if let Some(action_args) = args.get("args").cloned() {
        if !action_args.is_null() {
            builder = builder.args(action_args);
        }
    }
    if let (Some(cid), Some(exec_ms)) = (
        opt_str(args, "connector_id"),
        args.get("executed_at_ms").and_then(Value::as_i64),
    ) {
        builder = builder.from_connector(cid, exec_ms);
    }

    match builder.run() {
        Ok(committed) => match serde_json::to_value(&committed) {
            Ok(val) => ToolOutcome::Ok(val),
            Err(err) => {
                ToolOutcome::ToolError(format!("Failed to serialize CommittedAction: {err}"))
            }
        },
        Err(err) => ToolOutcome::ToolError(err.to_string()),
    }
}

fn tool_reconcile_action(db: &GeometerDb, args: &Value) -> ToolOutcome {
    let id = match req_str(args, "id") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let outcome = match req_str(args, "outcome") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };

    let mut builder = db.reconcile(id);
    builder = match outcome.to_ascii_lowercase().as_str() {
        "committed" => match opt_str(args, "ref") {
            Some(r) => builder.confirmed(r),
            None => {
                return ToolOutcome::ToolError(
                    "Missing required 'ref' argument when reconciling with outcome='committed'."
                        .to_string(),
                );
            }
        },
        "aborted" => builder
            .aborted(opt_str(args, "reason").unwrap_or("confirmed_aborted_during_reconciliation")),
        other => {
            return ToolOutcome::ToolError(format!(
                "Invalid reconcile outcome '{other}'. Expected 'committed' or 'aborted'."
            ));
        }
    };

    if let (Some(cid), Some(exec_ms)) = (
        opt_str(args, "connector_id"),
        args.get("executed_at_ms").and_then(Value::as_i64),
    ) {
        builder = builder.from_connector(cid, exec_ms);
    }

    match builder.run() {
        Ok(settled) => match serde_json::to_value(&settled) {
            Ok(val) => ToolOutcome::Ok(val),
            Err(err) => {
                ToolOutcome::ToolError(format!("Failed to serialize CommittedAction: {err}"))
            }
        },
        Err(err) => ToolOutcome::ToolError(err.to_string()),
    }
}

fn tool_explain_action(db: &GeometerDb, args: &Value) -> ToolOutcome {
    let receipt_id = match req_str(args, "receipt_id") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };

    match db.explain(receipt_id) {
        Ok(exp) => ToolOutcome::Ok(json!({
            "action_receipt": exp.action_receipt,
            "context_receipt": exp.context_receipt,
            "outcome": exp.outcome,
            "acl_changed_between_read_and_commit": exp.acl_changed_between_read_and_commit,
            "precondition_count": exp.precondition_count,
            "plain_english_timeline": exp.plain_english_timeline,
            "related_action_receipts": exp.related_action_receipts,
        })),
        Err(err) => ToolOutcome::ToolError(err.to_string()),
    }
}

fn tool_forget_customer(db: &GeometerDb, args: &Value) -> ToolOutcome {
    let customer = match req_str(args, "customer") {
        Ok(s) => s,
        Err(e) => return ToolOutcome::ToolError(e),
    };
    let reason = opt_str(args, "reason").unwrap_or("user-request");

    match db.forget(customer, reason) {
        Ok(receipt) => ToolOutcome::Ok(json!({ "receipt": receipt })),
        Err(err) => ToolOutcome::ToolError(err.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Tool JSON Schema Definitions
// ---------------------------------------------------------------------------

fn tool_definitions(principal: Principal<'_>) -> Value {
    let mut definitions = json!([
        {
            "name": "memory_recall",
            "description": "Scoped epistemic recall returning authorized facts with epistemic_plane, authority_rank, valid-time window, provenance_hash, and an Ed25519-signed ContextReceipt. Always marks permission_to_act=false — remembering is not permission to act.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": { "type": "string", "description": "Acting agent principal ID." },
                    "question": { "type": "string", "description": "Natural-language or keyword recall query (pass '' to enumerate scoped facts)." },
                    "customer": { "type": "string", "description": "Optional delegated customer / data-subject ID (enforces agent ∩ user ACL intersection)." },
                    "branch": { "type": "string", "description": "Optional taxonomy branch / namespace filter." },
                    "planes": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["world", "experience", "observation", "opinion"] },
                        "description": "Optional epistemic planes to include (defaults to all four planes)."
                    },
                    "min_authority": {
                        "description": "Optional minimum authority rank (0..=4) or tier name ('user_claim', 'extracted_proposed', 'deterministic_rule', 'human_approved', 'supplied')."
                    },
                    "official_only": { "type": "boolean", "description": "When true, restricts recall to authoritative world facts (authority_rank >= 3)." },
                    "top_k": { "type": "integer", "description": "Maximum number of facts to return (default 10)." },
                    "as_of_ms": { "type": "integer", "description": "Optional bitemporal valid-time timestamp (Unix ms)." },
                    "recorded_as_of_ms": { "type": "integer", "description": "Optional bitemporal transaction-time replay timestamp (Unix ms)." }
                },
                "required": ["agent", "question"]
            }
        },
        {
            "name": "memory_record",
            "description": "Guarded epistemic memory write enforcing caller principal scope and epistemic plane rules. Non-admin agents may write observation/experience/opinion within their grants and can NEVER silently overwrite authoritative world policy facts (routed to quarantine).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": { "type": "string", "description": "Proposing agent principal ID." },
                    "entity": { "type": "string", "description": "Target entity ID." },
                    "predicate": { "type": "string", "description": "Target predicate name." },
                    "value": { "description": "JSON value to record." },
                    "source": { "type": "string", "description": "Required provenance citation text." },
                    "plane": {
                        "type": "string",
                        "enum": ["observation", "experience", "opinion", "world"],
                        "description": "Target epistemic plane (default 'observation'; 'world' is always quarantined for human approval)."
                    },
                    "customer": { "type": "string", "description": "Optional customer / data-subject ID." },
                    "branch": { "type": "string", "description": "Optional taxonomy branch / namespace." }
                },
                "required": ["agent", "entity", "predicate", "value", "source"]
            }
        },
        {
            "name": "memory_prepare_action",
            "description": "Pin exact live authoritative world fact versions and evaluate deterministic rules before executing an external side effect. Returns prepared_action_id, preconditions, valid_until_ms, signed ContextReceipt, permission_to_act=true, and on_unknown_outcome='reconcile_first'.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": { "type": "string", "description": "Acting agent principal ID." },
                    "action": { "type": "string", "description": "Logical action kind (e.g. 'billing.issue_credit')." },
                    "customer": { "type": "string", "description": "Optional delegated customer subject scope." },
                    "branch": { "type": "string", "description": "Optional taxonomy branch filter." },
                    "ask": { "type": "string", "description": "Optional lexical recall query (defaults to action name)." },
                    "targets": { "type": "array", "items": { "type": "string" } },
                    "require": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "entity": { "type": "string" },
                                "predicate": { "type": "string" },
                                "live": { "type": "boolean" }
                            },
                            "required": ["entity", "predicate"]
                        }
                    },
                    "rules": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "arg": { "type": "string" },
                                "op": { "enum": ["eq", "ne", "lt", "lte", "gt", "gte"] },
                                "entity": { "type": "string" },
                                "predicate": { "type": "string" },
                                "field": { "type": "string" }
                            },
                            "required": ["arg", "op", "entity", "predicate"]
                        }
                    },
                    "enforcement": { "enum": ["advisory_only", "enforced_cas"] },
                    "args": { "description": "Canonical action arguments bound via RFC 8785 JCS SHA-256 digest." },
                    "idempotency_key": { "type": "string" },
                    "ttl_ms": { "type": "integer" }
                },
                "required": ["agent", "action"]
            }
        },
        {
            "name": "memory_commit_action",
            "description": "Re-validate pinned preconditions, ACL revision, and TTL after a downstream side effect and sign an ActionReceipt. For timed-out/unknown outcomes pass outcome='reconciling' (fail-closed: on_unknown_outcome='reconcile_first').",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Prepared action ID returned by memory_prepare_action." },
                    "outcome": { "type": "string", "enum": ["committed", "aborted", "reconciling"], "description": "Downstream execution outcome." },
                    "ref": { "type": "string", "description": "External ledger or transaction reference (when committed)." },
                    "reason": { "type": "string", "description": "Abort or timeout reason (when aborted or reconciling)." },
                    "args": { "description": "Exact action arguments when supplied during preparation." },
                    "connector_id": { "type": "string", "description": "Admin/connector-only trusted connector ID." },
                    "executed_at_ms": { "type": "integer", "description": "Admin/connector-only attested execution timestamp (Unix ms)." }
                },
                "required": ["id"]
            }
        },
        {
            "name": "memory_reconcile_action",
            "description": "Settle a timed-out action currently in AwaitingReconciliation fail-closed once downstream state confirms committed (with ref) or aborted, emitting a superseding signed ActionReceipt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Prepared action ID currently awaiting reconciliation." },
                    "outcome": { "type": "string", "enum": ["committed", "aborted"] },
                    "ref": { "type": "string", "description": "External transaction reference (required when outcome='committed')." },
                    "reason": { "type": "string", "description": "Confirmed abort reason (when outcome='aborted')." },
                    "connector_id": { "type": "string", "description": "Admin/connector-only trusted connector ID." },
                    "executed_at_ms": { "type": "integer", "description": "Admin/connector-only attested execution timestamp (Unix ms)." }
                },
                "required": ["id", "outcome"]
            }
        },
        {
            "name": "memory_recall_procedures",
            "description": "Retrieve active, non-expired, human-approved procedures whose linked authoritative world policies are all currently valid and authorized. Excludes and flags procedures whose governing world policy expired or changed.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": { "type": "string", "description": "Acting agent principal ID." },
                    "query": { "type": "string", "description": "Optional search query filtering procedures (empty returns all active procedures in scope)." },
                    "customer": { "type": "string", "description": "Optional delegated customer subject scope." },
                    "branch": { "type": "string", "description": "Optional taxonomy branch filter." },
                    "top_k": { "type": "integer", "description": "Maximum number of active procedures to return (default 10)." },
                    "as_of_ms": { "type": "integer", "description": "Optional bitemporal evaluation timestamp (Unix ms)." }
                },
                "required": ["agent"]
            }
        },
        {
            "name": "memory_propose_procedure",
            "description": "Propose a candidate operational procedure strictly into quarantine (status='pending_human_approval', activated=false) without activating it until an administrator explicitly approves it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": { "type": "string", "description": "Proposing agent principal ID." },
                    "procedure_id": { "type": "string", "description": "Stable procedure identifier (e.g. 'refund_india_retail')." },
                    "name": { "type": "string", "description": "Human-readable procedure title." },
                    "trigger": { "type": "string", "description": "Condition describing when the procedure applies." },
                    "steps": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Ordered procedural steps."
                    },
                    "linked_policies": {
                        "type": "array",
                        "description": "Authoritative world policies that must remain valid for this procedure to stay active.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "entity": { "type": "string" },
                                "predicate": { "type": "string" },
                                "expected_fact_id": { "type": "string" },
                                "expected_version": {}
                            },
                            "required": ["entity", "predicate"]
                        }
                    },
                    "source": { "type": "string", "description": "Provenance citation supporting this candidate procedure." },
                    "branch": { "type": "string", "description": "Optional taxonomy branch." },
                    "customer": { "type": "string", "description": "Optional subject scope." },
                    "version": { "type": "integer", "description": "Candidate procedure version number." },
                    "valid_until_ms": { "type": "integer", "description": "Optional procedure expiration timestamp (Unix ms)." }
                },
                "required": ["agent", "procedure_id", "name", "steps", "source"]
            }
        },
        {
            "name": "memory_approve_procedure",
            "description": "Administrator-only: approve or reject a quarantined candidate procedure (or proposal) by quarantine_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "quarantine_id": { "type": "string", "description": "Quarantine ID returned by memory_propose_procedure." },
                    "approve": { "type": "boolean", "description": "True to activate as human_approved world procedure; false to reject." },
                    "note": { "type": "string", "description": "Optional operator review note." }
                },
                "required": ["quarantine_id"]
            }
        },
        {
            "name": "memory_forget",
            "description": "Administrator-only: cryptographically erase a subject's per-subject keys and records across all tables/indexes and return a verifiable zero-PII ErasureReceipt with zero-recall probe status.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "customer": { "type": "string", "description": "Customer / data-subject identifier to erase." },
                    "reason": { "type": "string", "description": "Optional DPDP/GDPR erasure request reference or reason." }
                },
                "required": ["customer"]
            }
        },
        {
            "name": "geometerdb_put_fact",
            "description": "Write an authoritative official fact (or working note when official=false) into GeometerDB, automatically superseding matching active facts while preserving bitemporal history.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entity": { "type": "string", "description": "Target entity ID (e.g. 'policy_india_credit' or 'cust_418')." },
                    "predicate": { "type": "string", "description": "Predicate name (e.g. 'policy.max_credit_usd')." },
                    "value": { "description": "Fact value (any valid JSON value)." },
                    "official": { "type": "boolean", "description": "True for official World fact (default), false for working Note." },
                    "customer": { "type": "string", "description": "Optional customer / data-subject ID." },
                    "branch": { "type": "string", "description": "Optional taxonomy branch ID (auto-created under 'org')." },
                    "source": { "type": "string", "description": "Optional source provenance description." },
                    "search_text": { "type": "string", "description": "Optional extra lexical keywords for BM25 recall." },
                    "valid_until_ms": { "type": "integer", "description": "Optional validity expiration timestamp in Unix milliseconds." }
                },
                "required": ["entity", "predicate", "value"]
            }
        },
        {
            "name": "geometerdb_allow",
            "description": "Grant an AI agent branch-scoped, customer-scoped, or administrative ACL permissions in GeometerDB.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": { "type": "string", "description": "Agent principal identifier (e.g. 'support_bot')." },
                    "branch": { "type": "string", "description": "Taxonomy branch ID to grant access to (defaults to 'org')." },
                    "branches": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of taxonomy branch IDs."
                    },
                    "customer": { "type": "string", "description": "Optional customer subject restriction." },
                    "admin": { "type": "boolean", "description": "Grant administrative roles (policy admin, privacy officer, curator)." }
                },
                "required": ["agent"]
            }
        },
        {
            "name": "geometerdb_ask",
            "description": "Execute a policy-scoped recall query for an agent and return authorized facts paired with an Ed25519-signed ContextReceipt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": { "type": "string", "description": "Acting agent principal ID." },
                    "question": { "type": "string", "description": "Natural-language or keyword recall query." },
                    "customer": { "type": "string", "description": "Optional delegated customer subject scope." },
                    "branch": { "type": "string", "description": "Optional taxonomy branch filter." },
                    "top_k": { "type": "integer", "description": "Maximum number of authorized facts to return." }
                },
                "required": ["agent", "question"]
            }
        },
        {
            "name": "geometerdb_check_action",
            "description": "Prepare a high-stakes agent action by verifying mandatory evidence, pinning live fact preconditions, and persisting a durable prepared_action_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": { "type": "string", "description": "Acting agent principal ID." },
                    "action": { "type": "string", "description": "Logical action kind (e.g. 'billing.issue_credit')." },
                    "customer": { "type": "string", "description": "Optional delegated customer subject scope." },
                    "branch": { "type": "string", "description": "Optional taxonomy branch filter." },
                    "ask": { "type": "string", "description": "Optional lexical recall query (defaults to action name)." },
                    "targets": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional target entity IDs."
                    },
                    "require": {
                        "type": "array",
                        "description": "Mandatory facts that must exist and match preconditions.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "entity": { "type": "string" },
                                "predicate": { "type": "string" },
                                "live": { "type": "boolean", "description": "True (default) to require unchanged at commit time; false for case-time check." }
                            },
                            "required": ["entity", "predicate"]
                        }
                    },
                    "rules": {
                        "type": "array",
                        "description": "Compare an action argument with a live fact. A mismatch prevents preparation.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "arg": { "type": "string" },
                                "op": { "enum": ["eq","ne","lt","lte","gt","gte"] },
                                "entity": { "type": "string" },
                                "predicate": { "type": "string" },
                                "field": { "type": "string", "description": "Key for an object-valued fact." }
                            },
                            "required": ["arg", "op", "entity", "predicate"]
                        }
                    },
                    "enforcement": { "enum": ["advisory_only", "enforced_cas"], "description": "Default advisory_only. Declare enforced_cas only for a target that atomically checks the supplied versions." },
                    "args": { "description": "Canonical action arguments, required for comparison rules." },
                    "idempotency_key": { "type": "string", "description": "Optional idempotency key for safe retries." },
                    "ttl_ms": { "type": "integer", "description": "Authorization TTL in milliseconds (default 60000)." }
                },
                "required": ["agent", "action"]
            }
        },
        {
            "name": "geometerdb_commit_action",
            "description": "Re-validate pinned preconditions, ACL revision, and TTL for a prepared action and sign a tamper-evident ActionReceipt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Prepared action ID returned by geometerdb_check_action." },
                    "outcome": {
                        "type": "string",
                        "enum": ["committed", "aborted", "reconciling"],
                        "description": "Downstream execution outcome (default 'committed')."
                    },
                    "ref": { "type": "string", "description": "External ledger or transaction reference (when committed)." },
                    "reason": { "type": "string", "description": "Abort or timeout reason (when aborted or reconciling)." },
                    "args": { "description": "Resend the exact arguments when supplied at preparation." },
                    "connector_id": { "type": "string", "description": "Optional trusted connector identifier." },
                    "executed_at_ms": { "type": "integer", "description": "Optional connector-attested execution timestamp (Unix ms)." }
                },
                "required": ["id"]
            }
        },
        {
            "name": "geometerdb_reconcile_action",
            "description": "Settle an action currently in AwaitingReconciliation once the downstream system confirms whether the mutation posted or aborted.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Prepared action ID currently awaiting reconciliation." },
                    "outcome": {
                        "type": "string",
                        "enum": ["committed", "aborted"],
                        "description": "Confirmed downstream settlement outcome."
                    },
                    "ref": { "type": "string", "description": "External transaction reference (required when outcome='committed')." },
                    "reason": { "type": "string", "description": "Confirmed abort reason (when outcome='aborted')." },
                    "connector_id": { "type": "string", "description": "Optional trusted connector identifier." },
                    "executed_at_ms": { "type": "integer", "description": "Optional connector-attested execution timestamp (Unix ms)." }
                },
                "required": ["id", "outcome"]
            }
        },
        {
            "name": "geometerdb_explain_action",
            "description": "Reconstruct a plain-English audit timeline and linked receipts for a committed, blocked, or reconciled action receipt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "receipt_id": { "type": "string", "description": "Action receipt ID (e.g. 'act_...')." }
                },
                "required": ["receipt_id"]
            }
        },
        {
            "name": "geometerdb_propose_write",
            "description": "Submit a source-cited agent write proposal. Poison-screened; proposals targeting official World facts or guarded predicates are quarantined for human review.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "agent": { "type": "string", "description": "Proposing agent principal ID." },
                    "entity": { "type": "string", "description": "Target entity ID." },
                    "predicate": { "type": "string", "description": "Target predicate name." },
                    "value": { "description": "Proposed JSON value." },
                    "source": { "type": "string", "description": "Source provenance citation text." },
                    "customer": { "type": "string", "description": "Optional customer subject ID." },
                    "branch": { "type": "string", "description": "Optional taxonomy branch ID." },
                    "official": { "type": "boolean", "description": "True to request official World promotion (routed to quarantine)." }
                },
                "required": ["agent", "entity", "predicate", "value", "source"]
            }
        },
        {
            "name": "geometerdb_forget_customer",
            "description": "Cryptographically erase all records for a customer across all 7 tables and return an offline-verifiable zero-PII ErasureReceipt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "customer": { "type": "string", "description": "Customer / data-subject identifier to erase." },
                    "reason": { "type": "string", "description": "Optional erasure request reference or reason." }
                },
                "required": ["customer"]
            }
        }
    ]);
    let tools = definitions.as_array_mut().expect("tool array");
    if let Principal::Agent(agent) = principal {
        tools.retain(|tool| is_agent_allowed_tool(tool["name"].as_str().unwrap_or("")));
        for tool in tools.iter_mut() {
            let schema = &mut tool["inputSchema"];
            if let Some(fields) = schema["properties"].as_object_mut() {
                fields.remove("agent");
                fields.remove("enforcement");
                fields.remove("connector_id");
                fields.remove("executed_at_ms");
            }
            if let Some(required) = schema["required"].as_array_mut() {
                required.retain(|field| field != "agent");
            }
            let description = tool["description"].as_str().unwrap_or("");
            tool["description"] = json!(format!("Act as {agent}. {description}"));
        }
    }
    for tool in tools {
        let name = tool["name"].as_str().unwrap_or("");
        let destructive = matches!(
            name,
            "memory_forget"
                | "geometerdb_allow"
                | "geometerdb_put_fact"
                | "geometerdb_forget_customer"
        );
        let read_only = matches!(
            name,
            "memory_recall"
                | "memory_recall_procedures"
                | "geometerdb_ask"
                | "geometerdb_explain_action"
        );
        tool["annotations"] = json!({
            "readOnlyHint": read_only,
            "destructiveHint": destructive,
            "openWorldHint": false
        });
    }
    definitions
}

#[cfg(test)]
mod tests {
    use super::*;
    use geometerdb::VerifyStatus;
    use std::io::Cursor;

    fn rpc_with(db: &GeometerDb, principal: Principal<'_>, req: Value) -> Value {
        let line = serde_json::to_string(&req).unwrap();
        handle_jsonrpc_line(db, principal, &line).expect("expected JSON-RPC response")
    }

    fn rpc(db: &GeometerDb, req: Value) -> Value {
        rpc_with(db, Principal::Admin, req)
    }

    fn parse_tool_json(resp: &Value) -> Value {
        assert_eq!(
            resp["result"]["isError"], false,
            "unexpected tool error: {resp}"
        );
        let text = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text content");
        serde_json::from_str(text).expect("valid JSON tool payload")
    }

    #[test]
    fn protocol_negotiation_supports_modern_and_legacy_versions() {
        let db = GeometerDb::in_memory().unwrap();
        for &ver in SUPPORTED_PROTOCOL_VERSIONS {
            let init = rpc(
                &db,
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": { "protocolVersion": ver }
                }),
            );
            assert_eq!(init["result"]["protocolVersion"], ver);
            assert_eq!(init["result"]["serverInfo"]["name"], "geomem-mcp");
            assert!(init["result"]["capabilities"]["tools"].is_object());
            assert!(init["result"]["capabilities"]["resources"].is_object());
            assert!(init["result"]["capabilities"]["prompts"].is_object());
        }
        // Unknown or omitted version falls back cleanly to latest supported version.
        let fallback = rpc(
            &db,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": { "protocolVersion": "1999-01-01" }
            }),
        );
        assert_eq!(fallback["result"]["protocolVersion"], "2025-11-25");
    }

    #[test]
    fn resources_and_prompts_expose_status_verify_key_and_guarded_workflow() {
        let db = GeometerDb::in_memory().unwrap();
        db.put_fact("policy", "cap", json!(1000)).save().unwrap();
        db.allow("bot").save().unwrap();

        let agent = Principal::agent("bot").unwrap();
        let res_list = rpc_with(
            &db,
            agent,
            json!({"jsonrpc": "2.0", "id": 1, "method": "resources/list", "params": {}}),
        );
        let uris: Vec<&str> = res_list["result"]["resources"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["uri"].as_str().unwrap())
            .collect();
        assert!(uris.contains(&RESOURCE_STATUS_URI));
        assert!(uris.contains(&RESOURCE_VERIFY_KEY_URI));

        let status_read = rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "resources/read",
                "params": { "uri": RESOURCE_STATUS_URI }
            }),
        );
        let status_json: Value =
            serde_json::from_str(status_read["result"]["contents"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(status_json["active_facts"], 1);
        assert_eq!(status_json["principal_mode"], "agent");
        assert_eq!(status_json["bound_agent"], "bot");

        let key_read = rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "resources/read",
                "params": { "uri": RESOURCE_VERIFY_KEY_URI }
            }),
        );
        let key_json: Value =
            serde_json::from_str(key_read["result"]["contents"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(key_json["verifying_key_hex"], db.verifying_key_hex());
        assert_eq!(key_json["algorithm"], "Ed25519");

        let missing = rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "resources/read",
                "params": { "uri": "geomem://does-not-exist" }
            }),
        );
        assert_eq!(missing["error"]["code"], -32002);

        let prompts_list = rpc_with(
            &db,
            agent,
            json!({"jsonrpc": "2.0", "id": 5, "method": "prompts/list", "params": {}}),
        );
        assert_eq!(
            prompts_list["result"]["prompts"][0]["name"],
            PROMPT_GUARDED_RECALL
        );

        let prompt_get = rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "prompts/get",
                "params": {
                    "name": PROMPT_GUARDED_RECALL,
                    "arguments": {
                        "action": "billing.issue_credit",
                        "customer": "cust_418",
                        "branch": "india_retail"
                    }
                }
            }),
        );
        let prompt_text = prompt_get["result"]["messages"][0]["content"]["text"]
            .as_str()
            .unwrap();
        assert!(prompt_text.contains("billing.issue_credit"));
        assert!(prompt_text.contains("memory_prepare_action"));
        assert!(prompt_text.contains("reconcile_first"));
    }

    #[test]
    fn agent_profile_only_advertises_and_invokes_scoped_tools() {
        let db = GeometerDb::in_memory().unwrap();
        db.put_fact("policy", "credit", json!(2000)).save().unwrap();
        db.allow("bot").save().unwrap();
        let rpc = |method, params| {
            let request = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params});
            handle_jsonrpc_line(&db, Principal::agent("bot").unwrap(), &request.to_string())
                .unwrap()
        };
        let list = rpc("tools/list", json!({}));
        let tools = list["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert!(names.contains(&"memory_recall"));
        assert!(names.contains(&"memory_record"));
        assert!(names.contains(&"memory_prepare_action"));
        assert!(names.contains(&"memory_commit_action"));
        assert!(names.contains(&"memory_reconcile_action"));
        assert!(names.contains(&"memory_recall_procedures"));
        assert!(names.contains(&"memory_propose_procedure"));
        assert!(!names.contains(&"memory_forget"));
        assert!(!names.contains(&"memory_approve_procedure"));
        assert!(!names.contains(&"geometerdb_put_fact"));
        assert!(!names.contains(&"geometerdb_allow"));
        assert!(!names.contains(&"geometerdb_forget_customer"));

        for tool in tools {
            assert!(tool["inputSchema"]["properties"].get("agent").is_none());
            assert!(tool["inputSchema"]["properties"]
                .get("enforcement")
                .is_none());
            assert!(tool["inputSchema"]["properties"]
                .get("connector_id")
                .is_none());
        }
        let call = |name, arguments| rpc("tools/call", json!({"name":name,"arguments":arguments}));
        for name in [
            "memory_forget",
            "memory_approve_procedure",
            "geometerdb_put_fact",
            "geometerdb_allow",
            "geometerdb_forget_customer",
            "geometerdb_commit_action",
            "geometerdb_reconcile_action",
            "geometerdb_explain_action",
        ] {
            let denied = call(name, json!({"agent":"bot","admin":true,"customer":"c1"}));
            assert_eq!(denied["result"]["isError"], true, "{name}");
            assert!(denied["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("unavailable"));
        }

        let recall = parse_tool_json(&call("memory_recall", json!({"question":"credit"})));
        assert_eq!(recall["permission_to_act"], false);
        assert_eq!(recall["facts"][0]["value"], 2000);
        assert_eq!(recall["facts"][0]["epistemic_plane"], "world");
        assert_eq!(recall["facts"][0]["authority_rank"], 4);
        assert!(recall["facts"][0]["provenance_hash"]
            .as_str()
            .is_some_and(|s| s.len() == 64));
        assert!(recall["context_receipt"]["receipt_id"].is_string());
        assert!(recall["context_receipt"]["snapshot_root"].is_string());
        assert!(recall["context_receipt"]["signature"].is_string());
        assert_eq!(
            recall["context_receipt"]["verifying_key"],
            db.verifying_key_hex()
        );
        let rcpt_json = serde_json::to_string(&recall["receipt"]).unwrap();
        assert_eq!(
            GeometerDb::verify_receipt_json(&rcpt_json, Some(&db.verifying_key_hex())).status,
            VerifyStatus::ProvedForModel
        );

        // Agent cannot impersonate another principal.
        let other = call(
            "memory_recall",
            json!({"question":"credit","agent":"other"}),
        );
        assert_eq!(other["result"]["isError"], true);

        // Rule-denied action preparation fails closed.
        let blocked = call(
            "memory_prepare_action",
            json!({
                "action":"refund","args":{"amount":2001},
                "rules":[{"entity":"policy","predicate":"credit","arg":"amount","op":"lte"}]
            }),
        );
        assert_eq!(blocked["result"]["isError"], true);
        assert!(blocked["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("RULE_DENIED"));
    }

    #[test]
    fn guarded_record_blocks_world_overwrites_and_allows_scoped_observations() {
        let db = GeometerDb::in_memory().unwrap();
        db.put_fact("policy_india", "policy.max_credit_usd", json!(5000))
            .in_branch("india_retail")
            .save()
            .unwrap();
        db.allow("support_bot")
            .in_branch("india_retail")
            .save()
            .unwrap();
        let agent = Principal::agent("support_bot").unwrap();

        // 1. Agent observation within branch succeeds.
        let obs = parse_tool_json(&rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "memory_record",
                    "arguments": {
                        "entity": "cust_418",
                        "predicate": "support.note",
                        "value": {"summary": "Prefers email updates"},
                        "plane": "observation",
                        "branch": "india_retail",
                        "customer": "cust_418",
                        "source": "Ticket #812"
                    }
                }
            }),
        ));
        assert_eq!(obs["disposition"], "accepted");
        assert_eq!(obs["epistemic_plane"], "observation");
        assert_eq!(obs["world_mutated"], false);

        // 2. Agent attempting to overwrite authoritative world policy is quarantined, NEVER mutating world!
        let world_attempt = parse_tool_json(&rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_record",
                    "arguments": {
                        "entity": "policy_india",
                        "predicate": "policy.max_credit_usd",
                        "value": 999999,
                        "plane": "world",
                        "branch": "india_retail",
                        "source": "Chat claim"
                    }
                }
            }),
        ));
        assert_eq!(world_attempt["disposition"], "quarantined");
        assert!(world_attempt["quarantine_id"].is_string());
        assert_eq!(world_attempt["world_mutated"], false);

        // Confirm authoritative world policy is still 5000!
        let recall = parse_tool_json(&rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {
                        "question": "max_credit_usd",
                        "branch": "india_retail",
                        "official_only": true
                    }
                }
            }),
        ));
        assert_eq!(recall["facts"][0]["value"], 5000);
    }

    #[test]
    fn procedural_memory_quarantine_approval_and_policy_invalidation() {
        let db = GeometerDb::in_memory().unwrap();
        db.put_fact(
            "policy_india",
            "policy.max_credit_usd",
            json!({"limit": 5000, "version": "v1"}),
        )
        .in_branch("india_retail")
        .save()
        .unwrap();
        db.allow("support_bot")
            .in_branch("india_retail")
            .save()
            .unwrap();
        let agent = Principal::agent("support_bot").unwrap();

        // 1. Agent proposes a candidate procedure -> enters quarantine (`pending_human_approval`), NOT active!
        let proposed = parse_tool_json(&rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "memory_propose_procedure",
                    "arguments": {
                        "procedure_id": "refund_india_retail",
                        "name": "India Retail Credit Refund SOP",
                        "trigger": "customer requests billing credit",
                        "steps": ["Check customer balance", "Call memory_prepare_action", "Issue credit"],
                        "linked_policies": [
                            {"entity": "policy_india", "predicate": "policy.max_credit_usd", "expected_version": "v1"}
                        ],
                        "branch": "india_retail",
                        "source": "Runbook RFC #14"
                    }
                }
            }),
        ));
        assert_eq!(proposed["status"], "pending_human_approval");
        assert_eq!(proposed["activated"], false);
        let qid = proposed["quarantine_id"].as_str().unwrap().to_string();

        // Not active yet before admin approval.
        let before = parse_tool_json(&rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall_procedures",
                    "arguments": { "branch": "india_retail" }
                }
            }),
        ));
        assert!(before["procedures"].as_array().unwrap().is_empty());

        // 2. Admin approves procedure -> now active and linked world policy is valid!
        let approved = parse_tool_json(&rpc(
            &db,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_approve_procedure",
                    "arguments": { "quarantine_id": qid, "approve": true, "note": "SOP verified" }
                }
            }),
        ));
        assert_eq!(approved["approved"], true);

        let active = parse_tool_json(&rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall_procedures",
                    "arguments": { "branch": "india_retail", "query": "refund" }
                }
            }),
        ));
        assert_eq!(active["permission_to_act"], false);
        assert_eq!(active["procedures"].as_array().unwrap().len(), 1);
        assert_eq!(
            active["procedures"][0]["value"]["procedure_id"],
            "refund_india_retail"
        );
        assert_eq!(active["procedures"][0]["linked_policies_valid"], true);

        // 3. Finance supersedes governing world policy to v2 -> procedure automatically invalidated!
        db.put_fact(
            "policy_india",
            "policy.max_credit_usd",
            json!({"limit": 2000, "version": "v2"}),
        )
        .in_branch("india_retail")
        .save()
        .unwrap();

        let after_change = parse_tool_json(&rpc_with(
            &db,
            agent,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall_procedures",
                    "arguments": { "branch": "india_retail" }
                }
            }),
        ));
        assert!(after_change["procedures"].as_array().unwrap().is_empty());
        assert_eq!(
            after_change["invalidated_procedures"][0]["reason"],
            "linked_world_policy_invalid"
        );
    }

    #[test]
    fn action_timeout_reconcile_and_cross_agent_isolation_plus_admin_forget() {
        let db = GeometerDb::in_memory().unwrap();
        db.put_fact("policy_1", "policy.max_credit_usd", json!(5000))
            .in_branch("india_retail")
            .save()
            .unwrap();
        db.put_fact("cust_418", "billing.balance", json!(4000))
            .for_customer("cust_418")
            .in_branch("india_retail")
            .save()
            .unwrap();
        db.allow("agent_a").in_branch("india_retail").save().unwrap();
        db.allow("agent_b").in_branch("india_retail").save().unwrap();

        let agent_a = Principal::agent("agent_a").unwrap();
        let agent_b = Principal::agent("agent_b").unwrap();

        let prep = parse_tool_json(&rpc_with(
            &db,
            agent_a,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "memory_prepare_action",
                    "arguments": {
                        "action": "billing.issue_credit",
                        "branch": "india_retail",
                        "customer": "cust_418",
                        "require": [{"entity": "policy_1", "predicate": "policy.max_credit_usd", "live": true}],
                        "args": {"amount": 1000}
                    }
                }
            }),
        ));
        assert_eq!(prep["permission_to_act"], true);
        assert_eq!(prep["on_unknown_outcome"], "reconcile_first");
        let prep_id = prep["prepared_action_id"].as_str().unwrap().to_string();

        // Agent B CANNOT commit Agent A's prepared action!
        let cross_commit = rpc_with(
            &db,
            agent_b,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_commit_action",
                    "arguments": { "id": prep_id, "outcome": "committed", "ref": "stolen", "args": {"amount": 1000} }
                }
            }),
        );
        assert_eq!(cross_commit["result"]["isError"], true);

        // Agent A reports timeout -> AwaitingReconciliation (fail-closed) -> reconciles cleanly.
        let timed_out = parse_tool_json(&rpc_with(
            &db,
            agent_a,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_commit_action",
                    "arguments": {
                        "id": prep_id,
                        "outcome": "reconciling",
                        "reason": "gateway timeout",
                        "args": {"amount": 1000}
                    }
                }
            }),
        ));
        assert_eq!(timed_out["outcome"], "awaiting_reconciliation");
        assert_eq!(timed_out["reconciliation_required"], true);
        assert_eq!(timed_out["on_unknown_outcome"], "reconcile_first");

        let reconciled = parse_tool_json(&rpc_with(
            &db,
            agent_a,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_reconcile_action",
                    "arguments": {
                        "id": prep_id,
                        "outcome": "committed",
                        "ref": "ledger_tx_settled_1"
                    }
                }
            }),
        ));
        assert_eq!(reconciled["committed"], true);
        assert!(reconciled["supersedes_receipt_id"].is_string());

        // Admin memory_forget shreds cust_418 and verifies ErasureReceipt offline.
        let forgotten = parse_tool_json(&rpc(
            &db,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "memory_forget",
                    "arguments": { "customer": "cust_418", "reason": "dpdp_request" }
                }
            }),
        ));
        assert_eq!(forgotten["subject_erased"], true);
        assert_eq!(forgotten["all_probes_zero"], true);
        let erase_json = serde_json::to_string(&forgotten["erasure_receipt"]).unwrap();
        assert_eq!(
            GeometerDb::verify_receipt_json(&erase_json, Some(&db.verifying_key_hex())).status,
            VerifyStatus::ProvedForModel
        );
    }

    #[test]
    fn stdio_jsonrpc_stream_end_to_end() {
        let db = GeometerDb::in_memory().unwrap();
        db.put_fact("policy_1", "policy.limit", json!(3000))
            .save()
            .unwrap();
        db.allow("stdio_bot").save().unwrap();

        let input_lines = [
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}).to_string(),
            json!({"jsonrpc":"2.0","method":"notifications/initialized"}).to_string(),
            json!({"jsonrpc":"2.0","id":2,"method":"resources/read","params":{"uri":RESOURCE_VERIFY_KEY_URI}}).to_string(),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"memory_recall","arguments":{"question":"limit"}}}).to_string(),
        ]
        .join("\n")
            + "\n";

        let mut output = Vec::new();
        run_mcp_stdio_with_io(
            db,
            "stdio_bot",
            false,
            Cursor::new(input_lines.into_bytes()),
            &mut output,
        )
        .expect("stdio loop succeeds");

        let out_str = String::from_utf8(output).unwrap();
        let responses: Vec<Value> = out_str
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        // Notification produces no response, so exactly 3 JSON-RPC responses.
        assert_eq!(responses.len(), 3);
        assert_eq!(responses[0]["result"]["protocolVersion"], "2025-11-25");
        assert!(responses[1]["result"]["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("verifying_key_hex"));
        let recall = parse_tool_json(&responses[2]);
        assert_eq!(recall["permission_to_act"], false);
        assert_eq!(recall["facts"][0]["value"], 3000);
    }

    #[test]
    fn mcp_initialize_list_and_end_to_end_tool_flow() {
        let db = GeometerDb::in_memory().expect("in-memory db");

        // 1. initialize
        let init = rpc(
            &db,
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        );
        assert_eq!(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(init["result"]["serverInfo"]["name"], "geomem-mcp");

        // 2. notifications/initialized produces no response
        assert!(handle_jsonrpc_line(
            &db,
            Principal::Admin,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#
        )
        .is_none());

        // 3. ping
        let ping = rpc(&db, json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}));
        assert_eq!(ping["result"], json!({}));

        // 4. tools/list lists all admin + scoped tools (9 memory_* + 9 legacy geometerdb_* = 18)
        let list = rpc(
            &db,
            json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        );
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 18);

        // 5. put_fact -> allow -> ask -> check_action -> commit_action -> explain_action
        let put_pol = parse_tool_json(&rpc(
            &db,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "geometerdb_put_fact",
                    "arguments": {
                        "entity": "policy_india_credit",
                        "predicate": "policy.max_credit_usd",
                        "value": {"max_credit_usd": 5000},
                        "official": true,
                        "branch": "india_retail",
                        "search_text": "india credit limit 5000"
                    }
                }
            }),
        ));
        assert_eq!(put_pol["fact"]["entity"], "policy_india_credit");

        let allow = parse_tool_json(&rpc(
            &db,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "geometerdb_allow",
                    "arguments": {
                        "agent": "support_bot",
                        "branch": "india_retail"
                    }
                }
            }),
        ));
        assert!(allow["acl_revision"].as_u64().unwrap() >= 1);

        let asked = parse_tool_json(&rpc(
            &db,
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "geometerdb_ask",
                    "arguments": {
                        "agent": "support_bot",
                        "question": "india credit limit",
                        "branch": "india_retail"
                    }
                }
            }),
        ));
        assert!(!asked["facts"].as_array().unwrap().is_empty());

        let checked = parse_tool_json(&rpc(
            &db,
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "geometerdb_check_action",
                    "arguments": {
                        "agent": "support_bot",
                        "action": "billing.issue_credit",
                        "branch": "india_retail",
                        "require": [
                            {"entity": "policy_india_credit", "predicate": "policy.max_credit_usd", "live": true}
                        ],
                        "args": {"amount_usd": 1500}
                    }
                }
            }),
        ));
        let prep_id = checked["prepared_action_id"].as_str().unwrap().to_string();

        let committed = parse_tool_json(&rpc(
            &db,
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "geometerdb_commit_action",
                    "arguments": {
                        "id": prep_id,
                        "outcome": "committed",
                        "ref": "ledger_tx_mcp_1",
                        "args": {"amount_usd": 1500}
                    }
                }
            }),
        ));
        assert_eq!(committed["committed"], true);
        let receipt_id = committed["receipt_id"].as_str().unwrap().to_string();

        let explained = parse_tool_json(&rpc(
            &db,
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "geometerdb_explain_action",
                    "arguments": { "receipt_id": receipt_id }
                }
            }),
        ));
        assert_eq!(explained["outcome"], "committed_unconditional_warning");
        assert!(!explained["plain_english_timeline"]
            .as_array()
            .unwrap()
            .is_empty());
    }
}
