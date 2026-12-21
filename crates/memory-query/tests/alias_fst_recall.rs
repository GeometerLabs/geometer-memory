// Purpose: Integration tests proving Stage-2 AliasFst entity linking inside
//          `MemoryEngine::recall` resolves exact aliases and unambiguous edit-distance-1
//          entity typos into PPR recall seeds, refuses ambiguous typos, and enforces
//          Stage-1 ACL/branch fencing with zero unauthorized entity leakage (T2).
// Architectural layer: crates/memory-query (integration test suite).
// Created: 2026-12-08.

use memory_core::acl::{
    BranchGrant, GrantEffect, PrincipalContext, PrincipalGrant, Role, Sensitivity,
};
use memory_core::authority::AuthorityTier;
use memory_core::epistemic::EpistemicPlane;
use memory_core::receipt::verify_context_receipt;
use memory_core::taxonomy::PrefixCode;
use memory_core::verify_types::VerifyStatus;
use memory_query::{EdgeInput, IngestFactInput, MemoryEngine, RecallRequest};
use memory_store_sql::StoredEntity;
use serde_json::json;

fn branch_principal(tenant_id: &str, allowed_prefix: PrefixCode) -> PrincipalContext {
    PrincipalContext::single(PrincipalGrant {
        principal_id: "analyst_1".to_string(),
        tenant_id: tenant_id.to_string(),
        roles: vec![Role::PolicyAdmin, Role::Curator, Role::AgentRuntime],
        branch_grants: vec![BranchGrant {
            rule_id: "allow_branch".to_string(),
            prefix: allowed_prefix,
            branch_label: "Allowed".to_string(),
            effect: GrantEffect::Allow,
            max_sensitivity: Sensitivity::RestrictedPii,
            operations: vec![],
        }],
        allowed_planes: vec![EpistemicPlane::World],
        allowed_blocks: vec![],
        max_sensitivity: Sensitivity::RestrictedPii,
        subject_scope: None,
    })
}

fn world_fact(
    fact_id: &str,
    entity_id: &str,
    predicate: &str,
    value: &str,
    branch_prefix: &PrefixCode,
    edges: Vec<EdgeInput>,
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
        branch_prefix_hex: Some(branch_prefix.to_hex()),
        branch_id: None,
        episode_id: None,
        episode_sha256: Some("22".repeat(32)),
        span: Some((0, 16)),
        extractor_id: Some("sync_crm".to_string()),
        confidence: 1.0,
        valid_from: Some(1000),
        valid_to: None,
        is_taxonomy_edge: false,
        proposed_parent_uuid: None,
        proposed_child_uuid: None,
        proposed_relation: None,
        solely_semantic: false,
        lorentz: None,
        euclid: None,
        search_text: None,
        edges,
        blind_tokens: vec![],
        sealed_transport_verified: false,
    }
}

fn make_entity(
    tenant_id: &str,
    entity_id: &str,
    canonical_name: &str,
    aliases: &[&str],
    branch_prefix: &PrefixCode,
) -> StoredEntity {
    StoredEntity {
        tenant_id: tenant_id.to_string(),
        entity_id: entity_id.to_string(),
        canonical_name: canonical_name.to_string(),
        entity_kind: "organization".to_string(),
        taxonomy_node_uuid: None,
        branch_prefix_hex: Some(branch_prefix.to_hex()),
        aliases: aliases.iter().map(|s| s.to_string()).collect(),
        created_at: 1000,
    }
}

#[test]
fn alias_fst_resolves_ed1_typo_into_recall_and_respects_acl_fencing() {
    let engine = MemoryEngine::open_in_memory([0x77; 32], [0x88; 32]).expect("engine");
    let tenant = "tenant_fst";

    let root = PrefixCode::root();
    let branch_public = root.push_child(1);
    let branch_secret = root.push_child(2);

    let admin = branch_principal(tenant, root.clone());
    let public_reader = branch_principal(tenant, branch_public.clone());

    // Authorized entity with aliases in branch_public
    engine
        .upsert_entity(
            &admin,
            make_entity(
                tenant,
                "ent_kestrel",
                "Kestrel Robotics",
                &["Kestrel", "Kestrel Labs"],
                &branch_public,
            ),
        )
        .expect("upsert kestrel");

    // 1-hop neighbor entity connected from ent_kestrel
    engine
        .upsert_entity(
            &admin,
            make_entity(
                tenant,
                "ent_warehouse",
                "Whitefield Depot",
                &["Whitefield"],
                &branch_public,
            ),
        )
        .expect("upsert warehouse");

    // Unauthorized entity in branch_secret whose alias is edit-distance-1 from Kestrel ("Kestril")
    // AND has its own secret alias ("CobaltVault"). Under Stage-1 fencing, `public_reader`
    // must NOT see `ent_secret` in the AliasFst, so `Kestrl` must remain unambiguous for
    // `ent_kestrel`, and `CobaltVult` must return zero hits!
    engine
        .upsert_entity(
            &admin,
            make_entity(
                tenant,
                "ent_secret",
                "Kestril Defense",
                &["Kestril", "CobaltVault"],
                &branch_secret,
            ),
        )
        .expect("upsert secret");

    // Fact value intentionally does NOT contain "Kestrel" so BM25 alone cannot match "Kestrl".
    engine
        .ingest_fact(
            &admin,
            world_fact(
                "f_kestrel_hq",
                "ent_kestrel",
                "hq.city",
                "Bengaluru",
                &branch_public,
                vec![EdgeInput {
                    edge_id: Some("e_kestrel_depot".to_string()),
                    src_entity_id: "ent_kestrel".to_string(),
                    dst_entity_id: "ent_warehouse".to_string(),
                    relation: "operates".to_string(),
                    weight: 1.0,
                    branch_prefix_hex: Some(branch_public.to_hex()),
                    sensitivity: Some(Sensitivity::Internal),
                    subject_id: None,
                    valid_from: Some(1000),
                    valid_to: None,
                }],
            ),
            1000,
        )
        .expect("ingest kestrel fact");

    engine
        .ingest_fact(
            &admin,
            world_fact(
                "f_depot_cap",
                "ent_warehouse",
                "capacity.pallets",
                "4200",
                &branch_public,
                vec![],
            ),
            1000,
        )
        .expect("ingest depot fact");

    engine
        .ingest_fact(
            &admin,
            world_fact(
                "f_secret_code",
                "ent_secret",
                "clearance.level",
                "Restricted-9",
                &branch_secret,
                vec![],
            ),
            1000,
        )
        .expect("ingest secret fact");

    // 1. Edit-distance-1 typo ("Kestrl") must resolve to `ent_kestrel` via AliasFst for
    //    `public_reader` and pull both `f_kestrel_hq` and 1-hop `f_depot_cap` via fenced PPR.
    let mut typo_req = RecallRequest::action_grade("Where is Kestrl headquartered?", 2000);
    typo_req.recorded_as_of = Some(2000);
    typo_req.top_k = 10;

    let typo_resp_1 = engine
        .recall(&public_reader, typo_req.clone())
        .expect("recall with typo");

    let hit_ids: Vec<&str> = typo_resp_1
        .facts
        .iter()
        .map(|h| h.fact_id.as_str())
        .collect();
    assert!(
        hit_ids.contains(&"f_kestrel_hq"),
        "expected edit-distance-1 AliasFst match for Kestrl -> ent_kestrel, got {hit_ids:?}"
    );
    assert!(
        hit_ids.contains(&"f_depot_cap"),
        "expected 1-hop PPR neighbor f_depot_cap from AliasFst seed, got {hit_ids:?}"
    );
    assert!(
        !hit_ids.contains(&"f_secret_code"),
        "unauthorized secret branch fact leaked into recall"
    );

    // Offline-verifiable Ed25519 ContextReceipt + deterministic memory_snapshot_id
    let verifying_key_hex = engine.verifying_key_hex();
    let v = verify_context_receipt(&typo_resp_1.receipt, Some(&verifying_key_hex));
    assert_eq!(
        v,
        VerifyStatus::ProvedForModel,
        "receipt verification failed: {v:?}"
    );

    let typo_resp_2 = engine
        .recall(&public_reader, typo_req)
        .expect("repeat recall");
    assert_eq!(
        typo_resp_1.receipt.payload.memory_snapshot_id,
        typo_resp_2.receipt.payload.memory_snapshot_id
    );

    // 2. Unauthorized entity alias typo ("CobaltVult" -> "CobaltVault") yields 0 hits for public_reader.
    let mut secret_req = RecallRequest::action_grade("Show CobaltVult details", 2000);
    secret_req.recorded_as_of = Some(2000);
    secret_req.top_k = 10;
    let secret_probe = engine.recall(&public_reader, secret_req).expect("secret probe");
    assert!(
        secret_probe.facts.is_empty(),
        "unauthorized entity alias must not resolve via AliasFst, got {:?}",
        secret_probe.facts
    );

    // 3. Ambiguous edit-distance-1 typo for `admin` (who can see BOTH "Kestrel" and "Kestril"):
    //    "Kestrl" is edit-distance-1 from both `ent_kestrel` ("kestrel") and `ent_secret` ("kestril"),
    //    so AliasFst must refuse to guess.
    let mut ambiguous_req = RecallRequest::action_grade("Kestrl", 2000);
    ambiguous_req.recorded_as_of = Some(2000);
    ambiguous_req.top_k = 10;
    let ambiguous_probe = engine.recall(&admin, ambiguous_req).expect("ambiguous probe");
    assert!(
        ambiguous_probe.facts.is_empty(),
        "ambiguous edit-distance-1 typo across two authorized entities must not guess, got {:?}",
        ambiguous_probe.facts
    );
}
