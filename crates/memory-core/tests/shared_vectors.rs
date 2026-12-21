// Purpose: Verifies that `memory-core` and standalone `memory-verify` agree identically on all committed shared attestation vectors in `vectors/`.
// Architectural layer: Integration test for `crates/memory-core` (Phase 0 exit check).

use memory_core::receipt::{
    verify_context_receipt, verify_erasure_receipt, verify_hash_chain, verify_snapshot_manifest,
    ContextReceipt, ErasureReceipt, SnapshotManifest,
};
use memory_core::verify_types::VerifyStatus;
use std::path::PathBuf;

const PINNED_PUBKEY_HEX: &str = "2152f8d19b791d24453242e15f2eab6cb7cffa7b6a5ed30097960e069881db12";

fn vector_str(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../vectors")
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

#[test]
fn memory_core_matches_shared_vectors_identically() {
    let ctx_valid: ContextReceipt =
        serde_json::from_str(&vector_str("context_receipt_valid.json")).unwrap();
    assert_eq!(
        verify_context_receipt(&ctx_valid, Some(PINNED_PUBKEY_HEX)),
        VerifyStatus::ProvedForModel
    );

    let ctx_tampered: ContextReceipt =
        serde_json::from_str(&vector_str("context_receipt_tampered.json")).unwrap();
    assert_eq!(
        verify_context_receipt(&ctx_tampered, Some(PINNED_PUBKEY_HEX)),
        VerifyStatus::Counterexample
    );

    let manifest: SnapshotManifest =
        serde_json::from_str(&vector_str("snapshot_manifest_valid.json")).unwrap();
    assert_eq!(
        verify_snapshot_manifest(&manifest, Some(PINNED_PUBKEY_HEX)),
        VerifyStatus::ProvedForModel
    );

    let erasure: ErasureReceipt =
        serde_json::from_str(&vector_str("erasure_receipt_valid.json")).unwrap();
    assert_eq!(
        verify_erasure_receipt(&erasure, Some(PINNED_PUBKEY_HEX)),
        VerifyStatus::ProvedForModel
    );

    let chain_valid: Vec<serde_json::Value> =
        serde_json::from_str(&vector_str("receipt_chain_valid.json")).unwrap();
    assert!(verify_hash_chain(&chain_valid).is_ok());

    let chain_broken: Vec<serde_json::Value> =
        serde_json::from_str(&vector_str("receipt_chain_broken.json")).unwrap();
    assert!(verify_hash_chain(&chain_broken).is_err());

    let ctx_vault: ContextReceipt =
        serde_json::from_str(&vector_str("context_receipt_trust_vault_valid.json")).unwrap();
    assert_eq!(
        verify_context_receipt(&ctx_vault, Some(PINNED_PUBKEY_HEX)),
        VerifyStatus::ProvedForModel
    );

    let ctx_sealed: ContextReceipt =
        serde_json::from_str(&vector_str("context_receipt_trust_sealed_valid.json")).unwrap();
    assert_eq!(
        verify_context_receipt(&ctx_sealed, Some(PINNED_PUBKEY_HEX)),
        VerifyStatus::ProvedForModel
    );
}
