// Purpose: End-to-end stdio JSON-RPC integration tests spawning the standalone `geomem-mcp`
//          binary as a child process against a real SQLite database and verifying protocol
//          negotiation, resources, prompts, epistemic recall, guarded writes, procedures,
//          precondition pinning + reconciliation, and admin-gated subject erasure.
// Why:     Validates the real developer experience when Claude Desktop, Claude Code, Cursor, or
//          Antigravity spawns `geomem-mcp --db <path> --agent <id>`.
// Architectural layer: crates/geometerdb-cli (integration test suite).

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use geometerdb::{GeometerDb, VerifyStatus};
use serde_json::{json, Value};

fn run_geomem_mcp(db_path: &Path, extra_args: &[&str], requests: &[Value]) -> Vec<Value> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_geomem-mcp"));
    cmd.env_remove("GEOMETERDB_POSTGRES_URL")
        .arg("--db")
        .arg(db_path)
        .args(extra_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().expect("spawn geomem-mcp");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for req in requests {
            writeln!(stdin, "{}", serde_json::to_string(req).unwrap()).expect("write request");
        }
    }
    let output = child.wait_with_output().expect("wait for geomem-mcp");
    assert!(
        output.status.success(),
        "geomem-mcp failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .expect("utf8 stdout")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid JSON-RPC response"))
        .collect()
}

fn tool_payload(resp: &Value) -> Value {
    assert_eq!(resp["result"]["isError"], false, "tool error: {resp}");
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    serde_json::from_str(text).expect("valid JSON tool payload")
}

#[test]
fn geomem_mcp_binary_end_to_end_agent_and_admin_lifecycle() {
    let temp = tempfile::tempdir().unwrap();
    let db_path = temp.path().join("mcp.db");

    // Seed an authoritative world policy, customer record, and scoped agent grant.
    let pubkey = {
        let db = GeometerDb::open(&db_path).unwrap();
        db.put_fact(
            "policy_india",
            "policy.max_credit_usd",
            json!({"limit": 5000, "version": "v1"}),
        )
        .in_branch("india_retail")
        .source("Finance handbook v1")
        .save()
        .unwrap();
        db.put_fact("cust_418", "billing.balance", json!({"remaining": 4000}))
            .for_customer("cust_418")
            .in_branch("india_retail")
            .save()
            .unwrap();
        db.allow("support_bot")
            .in_branch("india_retail")
            .save()
            .unwrap();
        db.verifying_key_hex()
    };

    // 1. Agent session over real stdio JSON-RPC.
    let agent_resps = run_geomem_mcp(
        &db_path,
        &["--agent", "support_bot"],
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}),
            json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            json!({"jsonrpc":"2.0","id":2,"method":"resources/read","params":{"uri":"geomem://verify-key"}}),
            json!({"jsonrpc":"2.0","id":3,"method":"prompts/get","params":{"name":"guarded_recall_before_action","arguments":{"action":"billing.issue_credit"}}}),
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"memory_recall","arguments":{"question":"max_credit_usd","branch":"india_retail","customer":"cust_418"}}}),
            json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"memory_record","arguments":{"entity":"policy_india","predicate":"policy.max_credit_usd","value":999999,"plane":"world","branch":"india_retail","source":"untrusted ticket"}}}),
            json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"memory_propose_procedure","arguments":{"procedure_id":"credit_sop","name":"Credit SOP","steps":["Check policy","Prepare action"],"linked_policies":[{"entity":"policy_india","predicate":"policy.max_credit_usd","expected_version":"v1"}],"branch":"india_retail","source":"Runbook #1"}}}),
            json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"memory_forget","arguments":{"customer":"cust_418"}}}),
        ],
    );
    assert_eq!(agent_resps.len(), 7);
    assert_eq!(agent_resps[0]["result"]["protocolVersion"], "2025-06-18");

    let key_doc: Value =
        serde_json::from_str(agent_resps[1]["result"]["contents"][0]["text"].as_str().unwrap())
            .unwrap();
    assert_eq!(key_doc["verifying_key_hex"], pubkey);

    assert!(agent_resps[2]["result"]["messages"][0]["content"]["text"]
        .as_str()
        .unwrap()
        .contains("memory_prepare_action"));

    let recall = tool_payload(&agent_resps[3]);
    assert_eq!(recall["permission_to_act"], false);
    assert_eq!(recall["facts"][0]["epistemic_plane"], "world");
    assert_eq!(recall["context_receipt"]["verifying_key"], pubkey);
    let rcpt_json = serde_json::to_string(&recall["receipt"]).unwrap();
    assert_eq!(
        GeometerDb::verify_receipt_json(&rcpt_json, Some(&pubkey)).status,
        VerifyStatus::ProvedForModel
    );

    let blocked_world = tool_payload(&agent_resps[4]);
    assert_eq!(blocked_world["disposition"], "quarantined");
    assert_eq!(blocked_world["world_mutated"], false);

    let proposed_proc = tool_payload(&agent_resps[5]);
    assert_eq!(proposed_proc["status"], "pending_human_approval");
    assert_eq!(proposed_proc["activated"], false);
    let proc_qid = proposed_proc["quarantine_id"].as_str().unwrap().to_string();

    // Non-admin agent is strictly blocked from memory_forget!
    assert_eq!(agent_resps[6]["result"]["isError"], true);

    // 2. Admin session approves procedure and erases customer.
    let admin_resps = run_geomem_mcp(
        &db_path,
        &["--admin"],
        &[
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"memory_approve_procedure","arguments":{"quarantine_id":proc_qid,"approve":true,"note":"verified"}}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"memory_recall_procedures","arguments":{"agent":"support_bot","branch":"india_retail"}}}),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"memory_forget","arguments":{"customer":"cust_418","reason":"dpdp-12"}}}),
        ],
    );
    assert_eq!(admin_resps.len(), 3);
    assert_eq!(tool_payload(&admin_resps[0])["approved"], true);
    let procs = tool_payload(&admin_resps[1]);
    assert_eq!(procs["procedures"].as_array().unwrap().len(), 1);
    assert_eq!(procs["procedures"][0]["value"]["procedure_id"], "credit_sop");

    let erased = tool_payload(&admin_resps[2]);
    assert_eq!(erased["all_probes_zero"], true);
    let erase_json = serde_json::to_string(&erased["erasure_receipt"]).unwrap();
    assert_eq!(
        GeometerDb::verify_receipt_json(&erase_json, Some(&pubkey)).status,
        VerifyStatus::ProvedForModel
    );
}
