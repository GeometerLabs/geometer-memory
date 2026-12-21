// Purpose: Integration tests proving deterministic MMR submodular packing in
//          `MemoryEngine::get_memory_blocks` prunes near-duplicate facts under tight
//          token budgets, increases unique-fact diversity, preserves deterministic
//          `memory_snapshot_id`, and emits offline-verifiable signed `ContextReceipt`s.
// Architectural layer: crates/memory-query (integration test suite).
// Created: 2026-12-08.

use memory_core::acl::{
    BranchGrant, GrantEffect, PrincipalContext, PrincipalGrant, Role, Sensitivity,
};
use memory_core::authority::AuthorityTier;
use memory_core::epistemic::{
    pack_memory_block, BlockMutability, EpistemicPlane, MemoryBlockEntry, MemoryBlockSpec,
};
use memory_core::receipt::verify_context_receipt;
use memory_core::taxonomy::PrefixCode;
use memory_core::verify_types::VerifyStatus;
use memory_query::{BlocksRequest, IngestFactInput, MemoryEngine};
use serde_json::json;

fn admin_principal(tenant_id: &str) -> PrincipalContext {
    PrincipalContext::single(PrincipalGrant {
        principal_id: "policy_admin".to_string(),
        tenant_id: tenant_id.to_string(),
        roles: vec![Role::PolicyAdmin, Role::Curator, Role::AgentRuntime],
        branch_grants: vec![BranchGrant {
            rule_id: "allow_root".to_string(),
            prefix: PrefixCode::root(),
            branch_label: "Org".to_string(),
            effect: GrantEffect::Allow,
            max_sensitivity: Sensitivity::RestrictedPii,
            operations: vec![],
        }],
        allowed_planes: vec![
            EpistemicPlane::World,
            EpistemicPlane::Experience,
            EpistemicPlane::Observation,
            EpistemicPlane::Opinion,
        ],
        allowed_blocks: vec!["active_policy".to_string()],
        max_sensitivity: Sensitivity::RestrictedPii,
        subject_scope: None,
    })
}

fn world_policy_fact(
    fact_id: &str,
    entity_id: &str,
    predicate: &str,
    value: &str,
    valid_from: i64,
) -> IngestFactInput {
    IngestFactInput {
        fact_id: Some(fact_id.to_string()),
        plane: EpistemicPlane::World,
        authority: AuthorityTier::Supplied,
        entity_id: entity_id.to_string(),
        predicate: predicate.to_string(),
        value: json!(value),
        sensitivity: Sensitivity::Internal,
        subject_id: None,
        branch_prefix_hex: Some(PrefixCode::root().to_hex()),
        branch_id: None,
        episode_id: None,
        episode_sha256: Some("11".repeat(32)),
        span: Some((0, 24)),
        extractor_id: Some("sync_erp".to_string()),
        confidence: 1.0,
        valid_from: Some(valid_from),
        valid_to: None,
        is_taxonomy_edge: false,
        proposed_parent_uuid: None,
        proposed_child_uuid: None,
        proposed_relation: None,
        solely_semantic: false,
        lorentz: None,
        euclid: None,
        search_text: None,
        edges: vec![],
        blind_tokens: vec![],
        sealed_transport_verified: false,
    }
}

#[test]
fn guarded_memory_blocks_mmr_increases_diversity_and_preserves_signed_receipt_determinism() {
    let engine = MemoryEngine::open_in_memory([0x55; 32], [0x66; 32]).expect("engine");
    let principal = admin_principal("tenant_mmr");

    // Tight token budget for `active_policy` that fits ~3 policy lines, not all 5.
    let tight_spec = MemoryBlockSpec {
        name: "active_policy".to_string(),
        mutability: BlockMutability::ReadOnly,
        planes: vec![EpistemicPlane::World],
        min_authority: 3,
        max_tokens: 85,
        ttl_seconds: None,
    };
    engine.set_block_spec(tight_spec.clone());

    // Ingest 3 near-duplicate refund rules (with newest timestamps) + 2 distinct policies.
    let facts = vec![
        (
            "f_refund_dup1",
            "pol_refund_a",
            "policy.refund_window",
            "EU customers receive 14 day digital refund window on web orders",
            5000,
            "refund",
        ),
        (
            "f_refund_dup2",
            "pol_refund_b",
            "policy.refund_window",
            "EU customers receive 14-day digital refund window on web orders",
            4900,
            "refund",
        ),
        (
            "f_refund_dup3",
            "pol_refund_c",
            "policy.refund_window",
            "EU customers receive a 14 day digital refund window on web orders",
            4800,
            "refund",
        ),
        (
            "f_escalation",
            "pol_dispute",
            "policy.escalation_threshold",
            "Billing disputes above 500 EUR must escalate to Finance Director",
            3000,
            "escalation",
        ),
        (
            "f_sla",
            "pol_support",
            "policy.incident_sla",
            "Production severity one outages require engineering response within 15 minutes",
            2000,
            "sla",
        ),
    ];

    let mut naive_entries: Vec<MemoryBlockEntry> = Vec::new();
    for &(fid, eid, pred, val, ts, _) in &facts {
        engine
            .ingest_fact(
                &principal,
                world_policy_fact(fid, eid, pred, val, ts),
                ts,
            )
            .expect("ingest policy fact");
        naive_entries.push(MemoryBlockEntry {
            fact_id: fid.to_string(),
            plane: EpistemicPlane::World,
            authority_tier: AuthorityTier::Supplied.rank(),
            priority: (AuthorityTier::Supplied.rank() as i32) * 10,
            recorded_at: ts,
            content: format!("{eid}.{pred} = \"{val}\""),
        });
    }

    // Baseline naive rank-truncation (`pack_memory_block`) packs all 3 near-duplicate refund
    // facts first (newest recorded_at) and crowds out escalation & SLA!
    let naive_rendered = pack_memory_block(&tight_spec, &naive_entries);
    let unique_topics = |ids: &[String]| -> usize {
        let mut topics = std::collections::BTreeSet::new();
        for id in ids {
            if let Some(f) = facts.iter().find(|f| f.0 == id.as_str()) {
                topics.insert(f.5);
            }
        }
        topics.len()
    };
    let naive_diversity = unique_topics(&naive_rendered.included_fact_ids);
    assert_eq!(naive_diversity, 1, "naive packing should fill budget with refund duplicates");

    // Guarded Memory Blocks via MemoryEngine uses deterministic MMR packing
    let req = BlocksRequest {
        block_names: vec!["active_policy".to_string()],
        query_text: None,
        as_of: 6000,
        recorded_as_of: None,
        branch_id: None,
        subject_id: None,
        entity_id: None,
        session_id: None,
    };

    let resp_1 = engine
        .get_memory_blocks(&principal, req.clone())
        .expect("blocks call 1");
    let resp_2 = engine
        .get_memory_blocks(&principal, req)
        .expect("blocks call 2");

    assert_eq!(resp_1.blocks.len(), 1);
    let blk_1 = &resp_1.blocks[0];
    let blk_2 = &resp_2.blocks[0];

    // Token budget strictly respected and MMR strictly improves unique-topic diversity
    assert!(blk_1.estimated_tokens <= tight_spec.max_tokens);
    let mmr_diversity = unique_topics(&blk_1.included_fact_ids);
    assert_eq!(
        mmr_diversity, 3,
        "MMR packing must include 1 refund + escalation + SLA (got {:?})",
        blk_1.included_fact_ids
    );
    assert!(mmr_diversity > naive_diversity);
    assert!(blk_1.truncated_count >= 2);

    // 100% deterministic across repeated calls (content, IDs, and memory_snapshot_id)
    assert_eq!(blk_1.rendered_text, blk_2.rendered_text);
    assert_eq!(blk_1.included_fact_ids, blk_2.included_fact_ids);
    assert_eq!(
        resp_1.receipt.payload.memory_snapshot_id,
        resp_2.receipt.payload.memory_snapshot_id
    );

    // Signed ContextReceipt verifies offline and carries exact included fact lineage
    let verifying_key_hex = engine.verifying_key_hex();
    let v1 = verify_context_receipt(&resp_1.receipt, Some(&verifying_key_hex));
    let v2 = verify_context_receipt(&resp_2.receipt, Some(&verifying_key_hex));
    assert_eq!(v1, VerifyStatus::ProvedForModel);
    assert_eq!(v2, VerifyStatus::ProvedForModel);

    let receipt_ids: std::collections::BTreeSet<String> = resp_1
        .receipt
        .payload
        .facts
        .iter()
        .map(|f| f.fact_id.clone())
        .collect();
    let block_ids: std::collections::BTreeSet<String> =
        blk_1.included_fact_ids.iter().cloned().collect();
    assert_eq!(receipt_ids, block_ids);
}
