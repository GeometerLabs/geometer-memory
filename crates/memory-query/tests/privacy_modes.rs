// Purpose: End-to-end integration tests for ADR 0007 privacy modes (`standard-vpc`, `trust-vault`,
//          `trust-sealed`), blind-index retrieval, honest receipts, immutability, and visualiser
//          structural metadata in `memory-query`.
// Architectural layer: crates/memory-query (integration tests).

use std::fs;

use memory_core::acl::{BranchGrant, GrantEffect, PrincipalContext, PrincipalGrant, Role, Sensitivity};
use memory_core::authority::AuthorityTier;
use memory_core::epistemic::EpistemicPlane;
use memory_core::guard::GuardCode;
use memory_core::privacy::{PrivacyMode, SealedAttestationEvidence, TRUST_VAULT_RECEIPT_NOTE};
use memory_core::receipt::{verify_context_receipt, verify_erasure_receipt, verify_hash_chain};
use memory_core::taxonomy::PrefixCode;
use memory_core::verify_types::VerifyStatus;
use memory_query::{
    BlocksRequest, EdgeInput, IngestFactInput, IngestFactOutcome, MemoryEngine, QueryError,
    RecallRequest, VisualiserNeighborhoodRequest,
};
use memory_store_sql::{FactQueryFilter, MemorySqlStore, StoredEntity};
use serde_json::{json, Value};

const VALID_GTV1_TEXT: &str =
    "gtv1.AQERERERERERERERERERERERIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIzRFVmqqqqqqqqqqqqqqqqqqqqqg";
const VALID_GTV1_JSON: &str =
    "gtv1.AQIBAgMEBQYHCAkKCwwNDg8QoKGio6SlpqeoqaqrrK2ur7CxsrO0tba3uLm6u7y9vr_erb7vEBESExQVFhcYGRobHB0eHyAhIiMkJSYnKCkqKywtLi8";
const VALID_BLIND_EXACT: &str = "gts1.ABEiM0RVZneImaq7zN3u_w";
const VALID_BLIND_WORD: &str = "gtt1.3q2-7wEjRWeJq83vECAwQA";

fn sev_snp_evidence() -> SealedAttestationEvidence {
    SealedAttestationEvidence {
        tee_kind: "sev-snp".to_string(),
        measurement_hex: "97b230e54d2f456c3354a9d723d470565921268c68cea514802589b68301f2dd9e78d627b67a64d5fed0c048bb071bde".to_string(),
        report_data_hex: "991cb1bda9aa9986c298a12005c13d65355894fdc45db5d074b69cb9b3d5dc5a5fb5ffd7d6c7ce4d68e828df9d2f0b076d17a4e0e11264b588f3b882e7875fa4".to_string(),
        hpke_pubkey_hex: "5fb5ffd7d6c7ce4d68e828df9d2f0b076d17a4e0e11264b588f3b882e7875fa4".to_string(),
        evidence_sha256: "ff29508bb35c4239eb49ca912aa19c45c4dfb87818dc54628f37e165fa59de67".to_string(),
    }
}

fn admin_principal(tenant_id: &str, principal_id: &str) -> PrincipalContext {
    PrincipalContext::single(PrincipalGrant {
        principal_id: principal_id.to_string(),
        tenant_id: tenant_id.to_string(),
        roles: vec![
            Role::PolicyAdmin,
            Role::SecurityAdmin,
            Role::PrivacyOfficer,
            Role::Curator,
            Role::SyncService,
            Role::AgentRuntime,
        ],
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
        allowed_blocks: vec![],
        max_sensitivity: Sensitivity::RestrictedPii,
        subject_scope: None,
    })
}

fn viewer_principal(tenant_id: &str, principal_id: &str) -> PrincipalContext {
    PrincipalContext::single(PrincipalGrant {
        principal_id: principal_id.to_string(),
        tenant_id: tenant_id.to_string(),
        roles: vec![Role::Viewer],
        branch_grants: vec![BranchGrant {
            rule_id: "viewer_root".to_string(),
            prefix: PrefixCode::root(),
            branch_label: "Org".to_string(),
            effect: GrantEffect::Allow,
            max_sensitivity: Sensitivity::Internal,
            operations: vec![],
        }],
        allowed_planes: vec![EpistemicPlane::World],
        allowed_blocks: vec![],
        max_sensitivity: Sensitivity::Internal,
        subject_scope: None,
    })
}

fn fact_input(
    entity_id: &str,
    predicate: &str,
    value: Value,
    subject_id: Option<&str>,
    blind_tokens: Vec<String>,
) -> IngestFactInput {
    IngestFactInput {
        fact_id: None,
        plane: EpistemicPlane::World,
        authority: AuthorityTier::Supplied,
        entity_id: entity_id.to_string(),
        predicate: predicate.to_string(),
        value,
        sensitivity: Sensitivity::Internal,
        subject_id: subject_id.map(str::to_string),
        branch_prefix_hex: Some(PrefixCode::root().to_hex()),
        branch_id: None,
        episode_id: None,
        episode_sha256: Some("aa".repeat(32)),
        span: Some((0, 32)),
        extractor_id: Some("client_vault_sdk".to_string()),
        confidence: 1.0,
        valid_from: None,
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
        blind_tokens,
        sealed_transport_verified: false,
    }
}

#[test]
fn privacy_mode_acl_and_immutability_enforced_in_engine() {
    let engine = MemoryEngine::open_in_memory([0x11; 32], [0x22; 32]).unwrap();
    let tenant = "t_mode_immut";
    let admin = admin_principal(tenant, "sec_admin");
    let viewer = viewer_principal(tenant, "readonly_viewer");

    // Default unset tenant resolves to StandardVpc.
    assert_eq!(
        engine.get_tenant_privacy_mode(tenant).unwrap(),
        PrivacyMode::StandardVpc
    );
    assert!(engine.get_tenant_privacy_record(tenant).unwrap().is_none());

    // Viewer lacks ManageAcl / ManageTaxonomy -> AclDenied.
    assert!(matches!(
        engine.set_tenant_privacy_mode(&viewer, PrivacyMode::TrustVault, None, 100),
        Err(QueryError::AclDenied { .. })
    ));

    // Admin sets TrustVault -> persisted.
    let rec = engine
        .set_tenant_privacy_mode(&admin, PrivacyMode::TrustVault, None, 100)
        .expect("set trust-vault");
    assert_eq!(rec.privacy_mode, PrivacyMode::TrustVault);
    assert_eq!(
        engine.get_tenant_privacy_mode(tenant).unwrap(),
        PrivacyMode::TrustVault
    );

    // Idempotent re-declaration succeeds.
    let rec_again = engine
        .set_tenant_privacy_mode(&admin, PrivacyMode::TrustVault, None, 150)
        .expect("idempotent trust-vault");
    assert_eq!(rec_again, rec);

    // Attempt to switch to StandardVpc or TrustSealed MUST fail with PrivacyModeImmutable.
    assert!(matches!(
        engine.set_tenant_privacy_mode(&admin, PrivacyMode::StandardVpc, None, 200),
        Err(QueryError::PrivacyModeImmutable(_))
    ));
    assert!(matches!(
        engine.set_tenant_privacy_mode(&admin, PrivacyMode::TrustSealed, Some(sev_snp_evidence()), 200),
        Err(QueryError::PrivacyModeImmutable(_))
    ));
}

#[test]
fn trust_vault_rejects_plaintext_indexes_blind_tokens_emits_honest_receipts_and_scrubs_visualiser() {
    let tmp = tempfile::tempdir().unwrap();
    let engine = MemoryEngine::open(tmp.path(), [0x33; 32], [0x44; 32]).unwrap();
    let tenant = "t_vault";
    let admin = admin_principal(tenant, "vault_admin");

    engine
        .set_tenant_privacy_mode(&admin, PrivacyMode::TrustVault, None, 100)
        .unwrap();

    // 1. Plaintext string and structured JSON writes MUST be refused with VaultCiphertextRequired.
    let plain_res = engine
        .ingest_fact(
            &admin,
            fact_input(
                "ent_cust_1",
                "customer.note",
                json!("SUPER_SECRET_PLAINTEXT_NEVER_PERSIST"),
                Some("subj_alice"),
                vec![VALID_BLIND_EXACT.to_string()],
            ),
            110,
        )
        .unwrap();
    assert!(matches!(
        plain_res,
        IngestFactOutcome::Refused {
            code: GuardCode::VaultCiphertextRequired,
            ..
        }
    ));

    // Malformed blind token MUST also be refused with VaultCiphertextRequired.
    let bad_tok_res = engine
        .ingest_fact(
            &admin,
            fact_input(
                "ent_cust_1",
                "customer.note",
                json!(VALID_GTV1_TEXT),
                Some("subj_alice"),
                vec!["plaintext_search_term".to_string()],
            ),
            112,
        )
        .unwrap();
    assert!(matches!(
        bad_tok_res,
        IngestFactOutcome::Refused {
            code: GuardCode::VaultCiphertextRequired,
            ..
        }
    ));

    // 2. Valid `gtv1.` bare string AND single-field `{ "ciphertext": "gtv1...." }` succeed!
    let mut input1 = fact_input(
        "ent_cust_1",
        "vault.record",
        json!(VALID_GTV1_TEXT),
        Some("subj_alice"),
        vec![VALID_BLIND_EXACT.to_string(), VALID_BLIND_WORD.to_string()],
    );
    input1.edges.push(EdgeInput {
        edge_id: Some("e_vault_1".into()),
        src_entity_id: "ent_cust_1".into(),
        dst_entity_id: "ent_cust_2".into(),
        relation: "SECRET_RELATION_NAME_DO_NOT_LEAK".into(),
        weight: 1.0,
        branch_prefix_hex: Some(PrefixCode::root().to_hex()),
        sensitivity: Some(Sensitivity::Internal),
        subject_id: Some("subj_alice".into()),
        valid_from: None,
        valid_to: None,
    });
    let ok1 = engine.ingest_fact(&admin, input1, 120).unwrap();
    let fact1_id = match ok1 {
        IngestFactOutcome::Allowed { fact_id, .. } => fact_id,
        other => panic!("expected Allowed, got {other:?}"),
    };

    let ok2 = engine
        .ingest_fact(
            &admin,
            fact_input(
                "ent_cust_2",
                "vault.record",
                json!({ "ciphertext": VALID_GTV1_JSON }),
                Some("subj_bob"),
                vec![VALID_BLIND_WORD.to_string()],
            ),
            130,
        )
        .unwrap();
    let fact2_id = match ok2 {
        IngestFactOutcome::Allowed { fact_id, .. } => fact_id,
        other => panic!("expected Allowed, got {other:?}"),
    };

    // 3. Verify ZERO plaintext and ZERO BM25/vector indexing in SQLite & memory-index.
    let stored_facts = engine
        .sql()
        .query_facts(tenant, &FactQueryFilter::live(200))
        .unwrap();
    assert_eq!(stored_facts.len(), 2);
    for f in &stored_facts {
        assert!(f.value_cipher.is_none());
        let val_str = f
            .value_json
            .as_ref()
            .and_then(|v| v.as_str())
            .expect("value_json must be bare gtv1 string");
        assert!(val_str.starts_with("gtv1."));
    }

    // BM25 must have 0 hits for the ciphertext or entity!
    let bm25_hits = engine
        .index()
        .read()
        .query_bm25_filtered(tenant, "gtv1 vault record ent_cust_1", 10, |_| true);
    assert!(
        bm25_hits.is_empty(),
        "trust-vault facts must NEVER be indexed in BM25"
    );

    // Raw SQLite database file on disk must contain ZERO rejected plaintext!
    let sqlite_bytes = fs::read(tmp.path().join("memory.sqlite")).unwrap();
    let needle = b"SUPER_SECRET_PLAINTEXT_NEVER_PERSIST";
    assert!(
        !sqlite_bytes.windows(needle.len()).any(|w| w == needle),
        "SQLite file must contain zero rejected plaintext bytes"
    );

    // 4. Blind-index recall via `query_vault_records` returns exact matching `gtv1.` records and
    //    signs an honest ADR 0007 `ContextReceipt`.
    let exact_resp = engine
        .query_vault_records(
            &admin,
            &[VALID_BLIND_EXACT.to_string()],
            200,
            None,
            vec![EpistemicPlane::World],
            AuthorityTier::HumanApproved,
            10,
        )
        .expect("query_vault_records exact");
    assert_eq!(exact_resp.query_plan, "VaultBlindIndex");
    assert_eq!(exact_resp.facts.len(), 1);
    assert_eq!(exact_resp.facts[0].fact_id, fact1_id);
    assert_eq!(exact_resp.facts[0].value, json!(VALID_GTV1_TEXT));
    assert_eq!(exact_resp.receipt.payload.privacy_mode, "trust-vault");
    assert_eq!(
        exact_resp.receipt.payload.privacy_note.as_deref(),
        Some(TRUST_VAULT_RECEIPT_NOTE)
    );
    assert!(exact_resp.receipt.payload.sealed_attestation_digest.is_none());
    assert_eq!(
        verify_context_receipt(&exact_resp.receipt, Some(&engine.verifying_key_hex())),
        VerifyStatus::ProvedForModel
    );

    let word_resp = engine
        .query_vault_records(
            &admin,
            &[VALID_BLIND_WORD.to_string()],
            200,
            None,
            vec![EpistemicPlane::World],
            AuthorityTier::HumanApproved,
            10,
        )
        .expect("query_vault_records word token");
    assert_eq!(word_resp.facts.len(), 2);
    assert!(word_resp.facts.iter().any(|h| h.fact_id == fact1_id));
    assert!(word_resp.facts.iter().any(|h| h.fact_id == fact2_id));

    // 5. Visualiser neighborhood in TrustVault exposes structural metadata ONLY (never entity
    //    canonical names or edge relation plaintext!).
    engine
        .upsert_entity(
            &admin,
            StoredEntity {
                tenant_id: tenant.to_string(),
                entity_id: "ent_cust_1".to_string(),
                canonical_name: "PLAINTEXT_ALICE_NAME_DO_NOT_LEAK".to_string(),
                aliases: vec!["Alice Secret".to_string()],
                taxonomy_node_uuid: None,
                branch_prefix_hex: Some(PrefixCode::root().to_hex()),
                entity_kind: "customer".to_string(),
                created_at: 100,
            },
        )
        .unwrap();

    let vis = engine
        .visualiser_neighborhood(
            &admin,
            VisualiserNeighborhoodRequest {
                center_id: "ent_cust_1".to_string(),
                hops: 2,
                limit: 50,
                as_of: 200,
                recorded_as_of: None,
                planes: vec![EpistemicPlane::World],
            },
        )
        .unwrap();
    assert_eq!(vis.privacy_mode, "trust-vault");
    let vis_json = serde_json::to_string(&vis).unwrap();
    assert!(
        !vis_json.contains("PLAINTEXT_ALICE_NAME_DO_NOT_LEAK"),
        "trust-vault visualiser must never expose canonical_name"
    );
    assert!(
        !vis_json.contains("SECRET_RELATION_NAME_DO_NOT_LEAK"),
        "trust-vault visualiser must never expose plaintext edge relation"
    );
    let meta = vis
        .vault_metadata
        .as_ref()
        .expect("trust-vault visualiser must attach structural vault_metadata");
    assert_eq!(meta.blind_index_count, 3);
    assert_eq!(meta.earliest_recorded_at, Some(120));
    assert_eq!(meta.latest_recorded_at, Some(130));
    assert_eq!(meta.plane_counts.get("world"), Some(&2));
    assert!(!meta.has_erased_records);

    // 6. Erasure of `subj_alice` purges blind indexes + facts, emits verified `trust-vault`
    //    `ErasureReceipt`, and removes `subj_alice` from blind-index recall!
    let erasure = engine
        .forget_subject(&admin, "subj_alice", "gdpr-vault-001", 250)
        .unwrap();
    assert_eq!(erasure.payload.privacy_mode, "trust-vault");
    assert_eq!(
        erasure.payload.privacy_note.as_deref(),
        Some(TRUST_VAULT_RECEIPT_NOTE)
    );
    assert!(erasure.payload.sealed_attestation_digest.is_none());
    assert!(erasure.payload.all_probes_zero());
    assert_eq!(
        verify_erasure_receipt(&erasure, Some(&engine.verifying_key_hex())),
        VerifyStatus::ProvedForModel
    );

    let after_erase = engine
        .query_vault_records(
            &admin,
            &[VALID_BLIND_EXACT.to_string()],
            260,
            None,
            vec![EpistemicPlane::World],
            AuthorityTier::HumanApproved,
            10,
        )
        .unwrap();
    assert!(
        after_erase.facts.is_empty(),
        "erased vault subject must have zero blind-index recall"
    );
}

#[test]
fn trust_sealed_enforces_attestation_and_binds_digest_into_all_receipts() {
    let engine = MemoryEngine::open_in_memory([0x55; 32], [0x66; 32]).unwrap();
    let tenant = "t_sealed";
    let admin = admin_principal(tenant, "sealed_admin");

    // Declare TrustSealed without evidence first -> writes MUST fail closed!
    engine
        .set_tenant_privacy_mode(&admin, PrivacyMode::TrustSealed, None, 100)
        .unwrap();
    let refused = engine
        .ingest_fact(
            &admin,
            fact_input(
                "ent_policy",
                "policy.refund_cap",
                json!(500),
                Some("subj_sealed_1"),
                vec![],
            ),
            110,
        )
        .unwrap();
    assert!(matches!(
        refused,
        IngestFactOutcome::Refused {
            code: GuardCode::SealedAttestationFailed,
            ..
        }
    ));

    // Bind global server enclave SEV-SNP attestation evidence.
    let ev = sev_snp_evidence();
    let expected_digest = ev.binding_digest();
    assert_eq!(
        expected_digest,
        "91994299a3ced7ffcd53f41be38d3fed03bbd44ecdcb22b61bf590f1d25a3248"
    );
    engine.set_server_sealed_evidence(Some(ev));
    assert_eq!(
        engine.get_sealed_attestation_digest(tenant).as_deref(),
        Some(expected_digest.as_str())
    );

    // Now write succeeds inside the attested enclave!
    let ok = engine
        .ingest_fact(
            &admin,
            fact_input(
                "ent_policy",
                "policy.refund_cap",
                json!(500),
                Some("subj_sealed_1"),
                vec![],
            ),
            120,
        )
        .unwrap();
    assert!(matches!(ok, IngestFactOutcome::Allowed { .. }));

    // 1. Recall receipt binds `trust-sealed` + exact `sealed_attestation_digest` and passes verifier.
    let recall_resp = engine
        .recall(&admin, RecallRequest::action_grade("refund_cap", 200))
        .expect("recall in trust-sealed");
    assert_eq!(recall_resp.facts.len(), 1);
    assert_eq!(recall_resp.receipt.payload.privacy_mode, "trust-sealed");
    assert!(recall_resp.receipt.payload.privacy_note.is_none());
    assert_eq!(
        recall_resp.receipt.payload.sealed_attestation_digest.as_deref(),
        Some(expected_digest.as_str())
    );
    assert_eq!(
        verify_context_receipt(&recall_resp.receipt, Some(&engine.verifying_key_hex())),
        VerifyStatus::ProvedForModel
    );

    // 2. Memory blocks receipt also binds `trust-sealed` + `sealed_attestation_digest`.
    let blocks_resp = engine
        .get_memory_blocks(
            &admin,
            BlocksRequest {
                block_names: vec!["active_policy".to_string()],
                query_text: None,
                as_of: 200,
                recorded_as_of: None,
                branch_id: None,
                subject_id: None,
                entity_id: None,
                session_id: None,
            },
        )
        .expect("get_memory_blocks in trust-sealed");
    assert_eq!(blocks_resp.receipt.payload.privacy_mode, "trust-sealed");
    assert_eq!(
        blocks_resp.receipt.payload.sealed_attestation_digest.as_deref(),
        Some(expected_digest.as_str())
    );
    assert_eq!(
        verify_context_receipt(&blocks_resp.receipt, Some(&engine.verifying_key_hex())),
        VerifyStatus::ProvedForModel
    );

    // 3. Erasure receipt also binds `trust-sealed` + `sealed_attestation_digest`.
    let erase_resp = engine
        .forget_subject(&admin, "subj_sealed_1", "dpdp-sealed-001", 250)
        .expect("forget_subject in trust-sealed");
    assert_eq!(erase_resp.payload.privacy_mode, "trust-sealed");
    assert_eq!(
        erase_resp.payload.sealed_attestation_digest.as_deref(),
        Some(expected_digest.as_str())
    );
    assert_eq!(
        verify_erasure_receipt(&erase_resp, Some(&engine.verifying_key_hex())),
        VerifyStatus::ProvedForModel
    );

    // 4. Full persisted audit hash chain verifies cleanly!
    let chain = engine.list_audit_chain(tenant).unwrap();
    assert_eq!(chain.len(), 3);
    let envelopes: Vec<Value> = chain.into_iter().map(|e| e.envelope_json).collect();
    verify_hash_chain(&envelopes).expect("hash chain must verify across all sealed receipts");
}
