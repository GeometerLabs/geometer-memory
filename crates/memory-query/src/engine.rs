// Purpose: Thread-safe `MemoryEngine` orchestrating guarded writes, episodes, experiences,
//          4-stage recall, Guarded Memory Blocks, quarantine promotion, cryptographic erasure
//          with 4-path zero-recall probes, signed manifests, and ACL-pre-pruned visualiser graphs.
// Architectural layer: crates/memory-query (high-level memory engine facade over SQL, index, storage, and core).
// Provenance: New Geometer Memory module created 2026-12-07 integrating `memory-core`,
//             `memory-storage`, `memory-index`, and `memory-store-sql` (ADRs 0001–0006).

//! High-level thread-safe [`MemoryEngine`] powering `memory-server`, `memory-cli`, and the
//! enterprise verification scenarios.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use ed25519_dalek::SigningKey;
use geometerdb_query::erasure::{
    probe_bm25_subject_hits, probe_ppr_subject_hits, probe_sql_subject_hits,
    snapshot_subject_entity_ids,
};
use geometerdb_query::planner::{compute_scoped_branch_ranges, resolve_effective_subject_scope};
use hkdf::Hkdf;
use memory_core::acl::{
    acl_explain, evaluate_acl, AclDecision, AclTarget, BranchGrant, GrantEffect, Operation,
    PrincipalContext, PrincipalGrant, Role, Sensitivity,
};
use memory_core::authority::{AuthorityTier, ProtectedNamespaces};
use memory_core::bitemporal::{is_visible, TemporalQuery, INFINITY_TS};
use memory_core::epistemic::{default_enterprise_block_specs, EpistemicPlane, MemoryBlockSpec};
use memory_core::guard::{
    evaluate_write, filter_read_candidate_ref, GuardCode, ReadCandidateRef, ReadDisposition,
    ReadGuardRequest, WriteDecision, WriteRequest,
};
use memory_core::jcs::to_jcs_bytes;
use memory_core::poison::{scan_json_value, scan_text, PoisonVerdict};
use memory_core::privacy::{
    check_mode_transition, check_write_privacy, validate_blind_index, PrivacyMode,
    SealedAttestationEvidence, TRUST_VAULT_RECEIPT_NOTE,
};
use memory_core::receipt::{
    sign_erasure_receipt, sign_snapshot_manifest, sign_terms_acceptance_receipt, ErasureReceipt,
    ErasureReceiptPayload, SnapshotManifest, SnapshotManifestPayload, TermsAcceptancePayload,
    TermsAcceptanceReceipt, ATTEST_SCHEMA_VERSION, KIND_ERASURE_RECEIPT, KIND_SNAPSHOT_MANIFEST,
    KIND_TERMS_ACCEPTANCE,
};
use memory_core::snapshot::{
    compute_fact_digest, compute_memory_snapshot_id, hmac_subject_digest,
};
use memory_core::taxonomy::{PrefixCode, TaxonomyNodeInput, TaxonomySkeleton};
use memory_index::{
    all_eligible, Bm25Doc, BuildParams, HotVectorRecord, IndexedSegment, MultiTenantIndex,
    Restriction,
};
use memory_storage::compact::compact_segments;
use memory_storage::crypto::{
    seal_payload, unwrap_subject_key, wrap_subject_key, EnvelopeAad, SubjectKey, WrappedSubjectKey,
};
use memory_storage::lorentz::depth_from_poincare;
use memory_storage::math;
use memory_storage::operators::DEFAULT_APERTURE_K;
use memory_storage::segment::{SegmentReader, StorageRecord, TenantStorage};
use memory_storage::wal::WalEntry;
use memory_store_sql::{
    promote_quarantine_item, reject_quarantine_item, AuditChainEntry, FactQueryFilter,
    MemorySqlStore, PromotionOutcome, QuarantineItem, QuarantineKind, QuarantineStatus,
    ScopedFactQuery, SqliteStore, StoreError, StoredAclGrant, StoredEdge, StoredEntity,
    StoredEpisode, StoredExperience, StoredFact, StoredTaxonomy, SubjectKeyRecord,
    SubjectKeyStatus, TenantPrivacyRecord,
};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::planner::{
    collect_erased_subjects, compute_query_digest, decode_prefix_opt, decrypt_stored_fact,
    execute_get_memory_blocks, execute_recall, load_taxonomy_skeleton, receipt_privacy_fields,
    sign_and_persist_context_receipt, to_receipt_entry, BlocksRequest, BlocksResponse, QueryError,
    RecallContext, RecallHit, RecallRequest, RecallResponse,
};

/// Default hyperbolic dimension (`ℍ^8`, Lorentz vector length `9`, `c = 1.0`).
pub const DEFAULT_HYP_DIM: usize = 8;

/// Maximum unclustered visualiser nodes before deterministic supernode clustering engages.
pub const VISUALISER_CLUSTER_THRESHOLD: usize = 500;

const TENANT_MASTER_KEY_INFO: &[u8] = b"geometer-memory tenant-master-key v1\0";
const TENANT_HMAC_SALT_INFO: &[u8] = b"geometer-memory tenant-hmac-salt v1\0";

/// Automatic cleanup guard for ephemeral directories created by [`MemoryEngine::open_in_memory`].
struct EphemeralDirGuard(Option<PathBuf>);

impl Drop for EphemeralDirGuard {
    fn drop(&mut self) {
        if let Some(ref dir) = self.0 {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

// ---------------------------------------------------------------------------
// Input / Output DTOs for MemoryEngine
// ---------------------------------------------------------------------------

/// Associative edge submitted alongside a fact for Stage-3 PPR multi-hop recall.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeInput {
    #[serde(default)]
    pub edge_id: Option<String>,
    pub src_entity_id: String,
    pub dst_entity_id: String,
    pub relation: String,
    #[serde(default = "default_edge_weight")]
    pub weight: f64,
    #[serde(default)]
    pub branch_prefix_hex: Option<String>,
    #[serde(default)]
    pub sensitivity: Option<Sensitivity>,
    #[serde(default)]
    pub subject_id: Option<String>,
    #[serde(default)]
    pub valid_from: Option<i64>,
    #[serde(default)]
    pub valid_to: Option<i64>,
}

fn default_edge_weight() -> f64 {
    1.0
}

/// Candidate fact write submitted to [`MemoryEngine::ingest_fact`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestFactInput {
    #[serde(default)]
    pub fact_id: Option<String>,
    pub plane: EpistemicPlane,
    pub authority: AuthorityTier,
    pub entity_id: String,
    pub predicate: String,
    pub value: Value,
    #[serde(default = "default_sensitivity")]
    pub sensitivity: Sensitivity,
    #[serde(default)]
    pub subject_id: Option<String>,
    #[serde(default)]
    pub branch_prefix_hex: Option<String>,
    #[serde(default)]
    pub branch_id: Option<String>,
    #[serde(default)]
    pub episode_id: Option<String>,
    #[serde(default)]
    pub episode_sha256: Option<String>,
    #[serde(default)]
    pub span: Option<(u64, u64)>,
    #[serde(default)]
    pub extractor_id: Option<String>,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default)]
    pub valid_from: Option<i64>,
    #[serde(default)]
    pub valid_to: Option<i64>,
    #[serde(default)]
    pub is_taxonomy_edge: bool,
    #[serde(default)]
    pub proposed_parent_uuid: Option<String>,
    #[serde(default)]
    pub proposed_child_uuid: Option<String>,
    #[serde(default)]
    pub proposed_relation: Option<String>,
    #[serde(default)]
    pub solely_semantic: bool,
    /// Optional explicit `(hyp_dim + 1)` Lorentz vector (`c = 1.0`).
    #[serde(default)]
    pub lorentz: Option<Vec<f32>>,
    /// Optional explicit Euclidean vector factor.
    #[serde(default)]
    pub euclid: Option<Vec<f32>>,
    /// Optional extra searchable lexical text indexed in BM25 alongside predicate & value.
    #[serde(default)]
    pub search_text: Option<String>,
    /// Optional associative graph edges attached to this fact.
    #[serde(default)]
    pub edges: Vec<EdgeInput>,
    /// Keyed HMAC blind-index tokens (`gts1.` / `gtt1.`) for `trust-vault` client-encrypted facts.
    #[serde(default)]
    pub blind_tokens: Vec<String>,
    /// Whether this write arrived over a verified EHBP / TEE-attested `trust-sealed` transport.
    #[serde(default)]
    pub sealed_transport_verified: bool,
}

fn default_sensitivity() -> Sensitivity {
    Sensitivity::Internal
}

fn default_confidence() -> f64 {
    1.0
}

/// Three-way deterministic outcome of [`MemoryEngine::ingest_fact`] / [`MemoryEngine::update_memory_block`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum IngestFactOutcome {
    Allowed {
        fact_id: String,
        fact_digest: String,
        superseded_fact_id: Option<String>,
    },
    Quarantined {
        quarantine_id: String,
        code: GuardCode,
        reason: String,
    },
    Refused {
        code: GuardCode,
        reason: String,
    },
}

/// Episode ingestion request bundling source content with extracted candidate triples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestEpisodeInput {
    #[serde(default)]
    pub episode_id: Option<String>,
    pub source_uri: String,
    #[serde(default = "default_content_type")]
    pub content_type: String,
    pub content_text: String,
    #[serde(default)]
    pub subject_ids: Vec<String>,
    #[serde(default)]
    pub branch_prefix_hex: Option<String>,
    #[serde(default)]
    pub branch_id: Option<String>,
    #[serde(default = "default_sensitivity")]
    pub sensitivity: Sensitivity,
    #[serde(default)]
    pub extracted_triples: Vec<IngestFactInput>,
}

fn default_content_type() -> String {
    "text/plain".to_string()
}

/// Result of [`MemoryEngine::ingest_episode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestEpisodeOutcome {
    pub episode_id: String,
    pub episode_sha256: String,
    pub triple_outcomes: Vec<IngestFactOutcome>,
}

/// Append-only operational experience entry submitted to [`MemoryEngine::record_experience`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordExperienceInput {
    #[serde(default)]
    pub experience_id: Option<String>,
    pub agent_id: String,
    pub session_id: String,
    pub action: String,
    pub outcome: String,
    #[serde(default)]
    pub guard_code: Option<String>,
    #[serde(default)]
    pub receipt_digest: Option<String>,
    #[serde(default)]
    pub subject_id: Option<String>,
    #[serde(default)]
    pub branch_prefix_hex: Option<String>,
    #[serde(default)]
    pub branch_id: Option<String>,
    #[serde(default = "default_sensitivity")]
    pub sensitivity: Sensitivity,
    #[serde(default)]
    pub details_json: Option<Value>,
}

/// Request for an ACL-pre-pruned visualiser neighborhood subgraph (ADR 0006 T8).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualiserNeighborhoodRequest {
    pub center_id: String,
    #[serde(default = "default_vis_hops")]
    pub hops: usize,
    #[serde(default = "default_vis_limit")]
    pub limit: usize,
    pub as_of: i64,
    #[serde(default)]
    pub recorded_as_of: Option<i64>,
    #[serde(default)]
    pub planes: Vec<EpistemicPlane>,
}

fn default_vis_hops() -> usize {
    2
}

fn default_vis_limit() -> usize {
    VISUALISER_CLUSTER_THRESHOLD
}

/// Authorized node in a visualiser neighborhood response (zero denied or redacted stubs!).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualiserNode {
    pub id: String,
    pub label: String,
    pub entity_kind: String,
    pub branch_prefix_hex: Option<String>,
    /// Degree counted strictly over authorized visible edges only (ADR 0006 T8).
    pub visible_degree: usize,
    pub is_cluster: bool,
    pub cluster_member_count: Option<usize>,
}

/// Authorized edge in a visualiser neighborhood response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisualiserEdge {
    pub edge_id: String,
    pub src: String,
    pub dst: String,
    pub relation: String,
    pub weight: f64,
    pub plane: EpistemicPlane,
    pub authority_tier: AuthorityTier,
}

/// Structural-only metadata returned by [`MemoryEngine::visualiser_neighborhood`] in
/// `trust-vault` mode (ADR 0007: zero plaintext payloads, canonical names, or predicate values).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultVisualiserMetadata {
    pub blind_index_count: usize,
    pub earliest_recorded_at: Option<i64>,
    pub latest_recorded_at: Option<i64>,
    pub plane_counts: BTreeMap<String, usize>,
    pub erased_subject_count: usize,
    pub has_erased_records: bool,
}

fn default_privacy_mode_string() -> String {
    PrivacyMode::StandardVpc.as_str().to_string()
}

/// Complete ACL-pre-pruned visualiser neighborhood graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisualiserNeighborhoodResponse {
    pub center_id: String,
    pub nodes: Vec<VisualiserNode>,
    pub edges: Vec<VisualiserEdge>,
    pub clustered: bool,
    pub total_authorized_nodes: usize,
    #[serde(default = "default_privacy_mode_string")]
    pub privacy_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault_metadata: Option<VaultVisualiserMetadata>,
}

// ---------------------------------------------------------------------------
// MemoryEngine
// ---------------------------------------------------------------------------

/// High-level thread-safe Geometer Memory engine uniting SQL bitemporal EAVT persistence,
/// multi-tenant RLNG + BM25 indexing, per-tenant physical `TenantStorage`, cryptographic envelope
/// erasure, deterministic Write/Read Guards, 4-stage PPR retrieval, and Ed25519 attestation.
pub struct MemoryEngine {
    sql: Arc<SqliteStore>,
    index: Arc<RwLock<MultiTenantIndex>>,
    storage_root: PathBuf,
    _ephemeral_guard: EphemeralDirGuard,
    master_seed: [u8; 32],
    tenant_master_keys: RwLock<HashMap<String, [u8; 32]>>,
    tenant_hmac_salts: RwLock<HashMap<String, [u8; 32]>>,
    signing_key: SigningKey,
    protected_namespaces: ProtectedNamespaces,
    block_specs: RwLock<HashMap<String, MemoryBlockSpec>>,
    audit_lock: Mutex<()>,
    compaction_locks: RwLock<HashMap<String, Arc<Mutex<()>>>>,
    next_vector_id: AtomicU64,
    vector_id_to_fact: RwLock<HashMap<(String, u64), String>>,
    fact_to_vector_id: RwLock<HashMap<(String, String), u64>>,
    fact_lorentz: RwLock<HashMap<(String, String), Vec<f32>>>,
    sealed_evidence_by_tenant: RwLock<HashMap<String, SealedAttestationEvidence>>,
    server_sealed_evidence: RwLock<Option<SealedAttestationEvidence>>,
    hyp_dim: usize,
    euclid_dim: usize,
    aperture_k: f32,
}

impl MemoryEngine {
    /// Open (or initialize) a durable file-backed [`MemoryEngine`] rooted at `data_dir`.
    pub fn open(
        data_dir: impl AsRef<Path>,
        signing_key_seed: [u8; 32],
        master_seed: [u8; 32],
    ) -> Result<Self, QueryError> {
        let root = data_dir.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        let sql = Arc::new(SqliteStore::open_file(root.join("memory.sqlite"))?);
        Ok(Self::from_parts(
            sql,
            root,
            EphemeralDirGuard(None),
            signing_key_seed,
            master_seed,
        ))
    }

    /// Open an isolated in-memory SQLite [`MemoryEngine`] backed by an auto-cleaned ephemeral
    /// per-tenant storage directory (ideal for fast unit & integration tests).
    pub fn open_in_memory(
        signing_key_seed: [u8; 32],
        master_seed: [u8; 32],
    ) -> Result<Self, QueryError> {
        let sql = Arc::new(SqliteStore::open_in_memory()?);
        let temp_root = std::env::temp_dir()
            .join(format!("geometer_memory_inmem_{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&temp_root)?;
        Ok(Self::from_parts(
            sql,
            temp_root.clone(),
            EphemeralDirGuard(Some(temp_root)),
            signing_key_seed,
            master_seed,
        ))
    }

    fn from_parts(
        sql: Arc<SqliteStore>,
        storage_root: PathBuf,
        ephemeral_guard: EphemeralDirGuard,
        signing_key_seed: [u8; 32],
        master_seed: [u8; 32],
    ) -> Self {
        let block_specs_map: HashMap<String, MemoryBlockSpec> = default_enterprise_block_specs()
            .into_iter()
            .map(|s| (s.name.clone(), s))
            .collect();

        Self {
            sql,
            index: Arc::new(RwLock::new(MultiTenantIndex::new())),
            storage_root,
            _ephemeral_guard: ephemeral_guard,
            master_seed,
            tenant_master_keys: RwLock::new(HashMap::new()),
            tenant_hmac_salts: RwLock::new(HashMap::new()),
            signing_key: SigningKey::from_bytes(&signing_key_seed),
            protected_namespaces: ProtectedNamespaces::default_enterprise(),
            block_specs: RwLock::new(block_specs_map),
            audit_lock: Mutex::new(()),
            compaction_locks: RwLock::new(HashMap::new()),
            next_vector_id: AtomicU64::new(1),
            vector_id_to_fact: RwLock::new(HashMap::new()),
            fact_to_vector_id: RwLock::new(HashMap::new()),
            fact_lorentz: RwLock::new(HashMap::new()),
            sealed_evidence_by_tenant: RwLock::new(HashMap::new()),
            server_sealed_evidence: RwLock::new(None),
            hyp_dim: DEFAULT_HYP_DIM,
            euclid_dim: 0,
            aperture_k: DEFAULT_APERTURE_K,
        }
    }

    /// Return (creating lazily if needed) the per-tenant WAL/segment compaction lock.
    fn tenant_compaction_lock(&self, tenant_id: &str) -> Arc<Mutex<()>> {
        if let Some(lock) = self.compaction_locks.read().get(tenant_id) {
            return Arc::clone(lock);
        }
        let mut map = self.compaction_locks.write();
        Arc::clone(
            map.entry(tenant_id.to_string())
                .or_insert_with(|| Arc::new(Mutex::new(()))),
        )
    }

    /// Borrow the underlying SQLite store.
    pub fn sql(&self) -> &Arc<SqliteStore> {
        &self.sql
    }

    /// Borrow the multi-tenant index handle.
    pub fn index(&self) -> &Arc<RwLock<MultiTenantIndex>> {
        &self.index
    }

    /// Borrow the physical storage root directory containing `tenants/<tenant_id>/`.
    pub fn storage_root(&self) -> &Path {
        &self.storage_root
    }

    /// Lowercase hex encoding of this engine's Ed25519 attestation verifying key.
    pub fn verifying_key_hex(&self) -> String {
        hex::encode(self.signing_key.verifying_key().to_bytes())
    }

    /// Deterministically derive (and cache) the 32-byte per-tenant master encryption key via
    /// HKDF-SHA256 from `master_seed`.
    pub fn tenant_master_key(&self, tenant_id: &str) -> [u8; 32] {
        if let Some(&k) = self.tenant_master_keys.read().get(tenant_id) {
            return k;
        }
        let hk = Hkdf::<Sha256>::new(Some(tenant_id.as_bytes()), &self.master_seed);
        let mut out = [0u8; 32];
        hk.expand(TENANT_MASTER_KEY_INFO, &mut out)
            .expect("32-byte HKDF output is valid");
        self.tenant_master_keys
            .write()
            .insert(tenant_id.to_string(), out);
        out
    }

    /// Deterministically derive (and cache) the 32-byte per-tenant HMAC salt for zero-PII subject
    /// digests via HKDF-SHA256 from `master_seed`.
    pub fn tenant_hmac_salt(&self, tenant_id: &str) -> [u8; 32] {
        if let Some(&s) = self.tenant_hmac_salts.read().get(tenant_id) {
            return s;
        }
        let hk = Hkdf::<Sha256>::new(Some(tenant_id.as_bytes()), &self.master_seed);
        let mut out = [0u8; 32];
        hk.expand(TENANT_HMAC_SALT_INFO, &mut out)
            .expect("32-byte HKDF output is valid");
        self.tenant_hmac_salts
            .write()
            .insert(tenant_id.to_string(), out);
        out
    }

    /// Register or replace a custom [`MemoryBlockSpec`].
    pub fn set_block_spec(&self, spec: MemoryBlockSpec) {
        self.block_specs.write().insert(spec.name.clone(), spec);
    }

    // -----------------------------------------------------------------------
    // 0. Privacy Modes & Sealed Enclave Attestation (ADR 0007)
    // -----------------------------------------------------------------------

    /// Configure (or clear) global server-level TEE hardware attestation evidence for this node.
    ///
    /// When running inside an attested AMD SEV-SNP / Intel TDX Confidential VM, binding the node's
    /// verified [`SealedAttestationEvidence`] attaches its deterministic `binding_digest()` to
    /// every `trust-sealed` receipt issued for tenants in `trust-sealed` mode.
    pub fn set_server_sealed_evidence(&self, evidence: Option<SealedAttestationEvidence>) {
        *self.server_sealed_evidence.write() = evidence;
    }

    /// Declare a tenant's immutable ADR 0007 [`PrivacyMode`] (`standard-vpc`, `trust-vault`, or
    /// `trust-sealed`). Enforces `Operation::ManageAcl` or `Operation::ManageTaxonomy`, checks
    /// [`check_mode_transition`], validates optional [`SealedAttestationEvidence`], and persists
    /// immutably in SQL (`tenant_privacy_modes`).
    pub fn set_tenant_privacy_mode(
        &self,
        principal: &PrincipalContext,
        mode: PrivacyMode,
        sealed_evidence: Option<SealedAttestationEvidence>,
        now: i64,
    ) -> Result<TenantPrivacyRecord, QueryError> {
        let tenant_id = principal.effective.tenant_id.clone();
        let acl_dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.clone(),
                branch_prefix: Some(PrefixCode::root()),
                sensitivity: Sensitivity::Internal,
                plane: EpistemicPlane::World,
                subject_id: None,
                operation: Operation::ManageAcl,
            },
        );
        let tax_dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.clone(),
                branch_prefix: Some(PrefixCode::root()),
                sensitivity: Sensitivity::Internal,
                plane: EpistemicPlane::World,
                subject_id: None,
                operation: Operation::ManageTaxonomy,
            },
        );
        if !acl_dec.allowed && !tax_dec.allowed {
            return Err(QueryError::AclDenied {
                reason_code: acl_dec.reason_code,
                explanation: acl_dec.explanation,
            });
        }

        if let Some(existing) = self.sql.get_tenant_privacy_mode(&tenant_id)? {
            if check_mode_transition(existing.privacy_mode, mode).is_err() {
                return Err(QueryError::PrivacyModeImmutable(format!(
                    "tenant '{}' privacy mode is immutable: current='{}', requested='{}'",
                    tenant_id,
                    existing.privacy_mode.as_str(),
                    mode.as_str()
                )));
            }
        }

        let (measurement_hex, attestation_digest, validated_tenant_evidence) = match mode {
            PrivacyMode::TrustSealed => {
                if let Some(ev) = sealed_evidence {
                    ev.validate()?;
                    let meas = ev.measurement_hex.clone();
                    let digest = ev.binding_digest();
                    (Some(meas), Some(digest), Some(ev))
                } else if let Some(server_ev) = self.server_sealed_evidence.read().clone() {
                    server_ev.validate()?;
                    let meas = server_ev.measurement_hex.clone();
                    let digest = server_ev.binding_digest();
                    (Some(meas), Some(digest), None)
                } else {
                    (None, None, None)
                }
            }
            PrivacyMode::StandardVpc | PrivacyMode::TrustVault => {
                if sealed_evidence.is_some() {
                    return Err(QueryError::InvalidArgument(format!(
                        "sealed_evidence is only valid for 'trust-sealed' mode (got '{}')",
                        mode.as_str()
                    )));
                }
                (None, None, None)
            }
        };

        let record = self
            .sql
            .set_tenant_privacy_mode(
                &tenant_id,
                mode,
                measurement_hex.as_deref(),
                attestation_digest.as_deref(),
                now,
            )
            .map_err(|e| match e {
                StoreError::Conflict(ref msg) if msg.starts_with("privacy_mode_immutable") => {
                    QueryError::PrivacyModeImmutable(format!(
                        "tenant '{}' {}",
                        tenant_id, msg
                    ))
                }
                other => QueryError::Sql(other),
            })?;

        if let Some(ev) = validated_tenant_evidence {
            self.sealed_evidence_by_tenant
                .write()
                .insert(tenant_id, ev);
        }

        Ok(record)
    }

    /// Return the active [`PrivacyMode`] for `tenant_id` (defaults to [`PrivacyMode::StandardVpc`]
    /// if unset).
    pub fn get_tenant_privacy_mode(&self, tenant_id: &str) -> Result<PrivacyMode, QueryError> {
        Ok(self
            .sql
            .get_tenant_privacy_mode(tenant_id)?
            .map(|r| r.privacy_mode)
            .unwrap_or(PrivacyMode::StandardVpc))
    }

    /// Return the persisted [`TenantPrivacyRecord`] for `tenant_id`, if explicitly configured.
    pub fn get_tenant_privacy_record(
        &self,
        tenant_id: &str,
    ) -> Result<Option<TenantPrivacyRecord>, QueryError> {
        Ok(self.sql.get_tenant_privacy_mode(tenant_id)?)
    }

    /// Resolve the active 64-char lowercase hex `sealed_attestation_digest` for `tenant_id`
    /// from per-tenant evidence, persisted SQL privacy record, or global server enclave evidence.
    pub fn get_sealed_attestation_digest(&self, tenant_id: &str) -> Option<String> {
        if let Some(ev) = self.sealed_evidence_by_tenant.read().get(tenant_id) {
            if ev.validate().is_ok() {
                return Some(ev.binding_digest());
            }
        }
        if let Ok(Some(rec)) = self.sql.get_tenant_privacy_mode(tenant_id) {
            if rec.privacy_mode == PrivacyMode::TrustSealed {
                if let Some(digest) = rec.sealed_attestation_digest {
                    if digest.len() == 64
                        && digest
                            .bytes()
                            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                    {
                        return Some(digest);
                    }
                }
            }
        }
        if let Some(ref ev) = *self.server_sealed_evidence.read() {
            if ev.validate().is_ok() {
                return Some(ev.binding_digest());
            }
        }
        None
    }

    // -----------------------------------------------------------------------
    // 1. Taxonomy Compilation & Effective Rule Folding
    // -----------------------------------------------------------------------

    /// Compile and persist a new deterministic [`TaxonomySkeleton`] for the principal's tenant.
    /// Enforces `Operation::ManageTaxonomy` ACL.
    pub fn compile_taxonomy(
        &self,
        principal: &PrincipalContext,
        nodes_input: Vec<TaxonomyNodeInput>,
        now: i64,
    ) -> Result<TaxonomySkeleton, QueryError> {
        let tenant_id = &principal.effective.tenant_id;
        let dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.clone(),
                branch_prefix: Some(PrefixCode::root()),
                sensitivity: Sensitivity::Internal,
                plane: EpistemicPlane::World,
                subject_id: None,
                operation: Operation::ManageTaxonomy,
            },
        );
        if !dec.allowed {
            return Err(QueryError::AclDenied {
                reason_code: dec.reason_code,
                explanation: dec.explanation,
            });
        }

        let skeleton = TaxonomySkeleton::compile(nodes_input)?;
        let skeleton_json = serde_json::to_string(&skeleton)?;
        self.sql.save_taxonomy(&StoredTaxonomy {
            tenant_id: tenant_id.clone(),
            taxonomy_snapshot_id: skeleton.taxonomy_snapshot_id.clone(),
            skeleton_json,
            node_count: skeleton.nodes().len(),
            created_at: now,
        })?;
        Ok(skeleton)
    }

    /// Load the latest compiled [`TaxonomySkeleton`] for `tenant_id`.
    pub fn get_taxonomy(&self, tenant_id: &str) -> Result<Option<TaxonomySkeleton>, QueryError> {
        let Some(stored) = self.sql.get_latest_taxonomy(tenant_id)? else {
            return Ok(None);
        };
        let skel: TaxonomySkeleton = serde_json::from_str(&stored.skeleton_json)?;
        Ok(Some(skel))
    }

    /// Resolve effective root-to-leaf folded taxonomy rules for `node_uuid`.
    pub fn resolve_effective_rules(
        &self,
        tenant_id: &str,
        node_uuid: &str,
    ) -> Result<Option<BTreeMap<String, Value>>, QueryError> {
        let Some(skel) = self.get_taxonomy(tenant_id)? else {
            return Ok(None);
        };
        Ok(skel.resolve_effective_rules(node_uuid))
    }

    /// Resolve effective taxonomy rules applying strictest-minimum semantics to `strictest_min_keys`.
    pub fn resolve_effective_rules_with_strict_min(
        &self,
        tenant_id: &str,
        node_uuid: &str,
        strictest_min_keys: &[&str],
    ) -> Result<Option<BTreeMap<String, Value>>, QueryError> {
        let Some(skel) = self.get_taxonomy(tenant_id)? else {
            return Ok(None);
        };
        Ok(skel.resolve_effective_rules_with_strict_min(node_uuid, strictest_min_keys))
    }

    // -----------------------------------------------------------------------
    // 2. ACL Grants & PrincipalContext Builder
    // -----------------------------------------------------------------------

    /// Bootstrap an initial ACL grant directly during tenant setup (before any admin grant exists).
    pub fn bootstrap_acl_grant(&self, grant: StoredAclGrant) -> Result<(), QueryError> {
        self.sql.upsert_acl_grant(&grant)?;
        Ok(())
    }

    /// Insert or update an ACL grant (enforces `Operation::ManageAcl`).
    pub fn upsert_acl_grant(
        &self,
        principal: &PrincipalContext,
        grant: StoredAclGrant,
    ) -> Result<(), QueryError> {
        let target_prefix = PrefixCode(hex::decode(&grant.branch_prefix_hex)?);
        let dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: grant.tenant_id.clone(),
                branch_prefix: Some(target_prefix),
                sensitivity: Sensitivity::Internal,
                plane: EpistemicPlane::World,
                subject_id: None,
                operation: Operation::ManageAcl,
            },
        );
        if !dec.allowed {
            return Err(QueryError::AclDenied {
                reason_code: dec.reason_code,
                explanation: dec.explanation,
            });
        }
        self.sql.upsert_acl_grant(&grant)?;
        Ok(())
    }

    /// Revoke an ACL grant by `rule_id` (enforces `Operation::ManageAcl`).
    pub fn revoke_acl_grant(
        &self,
        principal: &PrincipalContext,
        rule_id: &str,
        revoked_at: i64,
    ) -> Result<bool, QueryError> {
        let tenant_id = &principal.effective.tenant_id;
        let dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.clone(),
                branch_prefix: Some(PrefixCode::root()),
                sensitivity: Sensitivity::Internal,
                plane: EpistemicPlane::World,
                subject_id: None,
                operation: Operation::ManageAcl,
            },
        );
        if !dec.allowed {
            return Err(QueryError::AclDenied {
                reason_code: dec.reason_code,
                explanation: dec.explanation,
            });
        }
        Ok(self.sql.revoke_acl_grant(tenant_id, rule_id, revoked_at)?)
    }

    /// List ACL grants stored for `tenant_id` (optionally filtered to one `principal_id`).
    pub fn list_acl_grants(
        &self,
        tenant_id: &str,
        principal_id: Option<&str>,
        include_revoked: bool,
    ) -> Result<Vec<StoredAclGrant>, QueryError> {
        Ok(self
            .sql
            .list_acl_grants(tenant_id, principal_id, include_revoked)?)
    }

    /// Build a [`PrincipalContext`] from SQL-persisted ACL grants, supporting both direct calls
    /// and mandatory `agent ∩ user` delegation intersection (ADR 0006).
    pub fn build_principal_context(
        &self,
        tenant_id: &str,
        principal_id: &str,
        roles: Vec<Role>,
        delegated_user_id: Option<&str>,
        delegated_subject_scope: Option<String>,
    ) -> Result<PrincipalContext, QueryError> {
        let actor_rows = self
            .sql
            .list_acl_grants(tenant_id, Some(principal_id), false)?;
        let actor = principal_grant_from_rows(tenant_id, principal_id, roles, &actor_rows, None)?;

        if delegated_user_id.is_none() && delegated_subject_scope.is_none() {
            return Ok(PrincipalContext::single(actor));
        }

        let user_id = delegated_user_id
            .map(str::to_string)
            .or_else(|| delegated_subject_scope.clone())
            .unwrap_or_else(|| "delegated_user".to_string());
        let user_rows = self.sql.list_acl_grants(tenant_id, Some(&user_id), false)?;

        let user = if !user_rows.is_empty() {
            principal_grant_from_rows(
                tenant_id,
                &user_id,
                vec![Role::Viewer],
                &user_rows,
                delegated_subject_scope,
            )?
        } else {
            // Least-privilege end-customer delegation when no explicit SQL rows exist for user_id:
            // inherits actor branch grants for intersection, locks to Role::Viewer, caps sensitivity
            // at CustomerVisible, and binds subject_scope strictly.
            PrincipalGrant {
                principal_id: user_id.clone(),
                tenant_id: tenant_id.to_string(),
                roles: vec![Role::Viewer],
                branch_grants: actor.branch_grants.clone(),
                allowed_planes: actor.allowed_planes.clone(),
                allowed_blocks: actor.allowed_blocks.clone(),
                max_sensitivity: Sensitivity::CustomerVisible,
                subject_scope: delegated_subject_scope.or(Some(user_id)),
            }
        };

        Ok(PrincipalContext::delegated(actor, user))
    }

    /// Deterministic `acl explain` returning exact decision, matched rule, and audit trace.
    pub fn explain_acl(&self, principal: &PrincipalContext, target: &AclTarget) -> AclDecision {
        acl_explain(principal, target)
    }

    // -----------------------------------------------------------------------
    // 3. Entity Registry
    // -----------------------------------------------------------------------

    /// Upsert a canonical entity record (enforces `Operation::WriteFact` or `Operation::ProposeMemory`).
    pub fn upsert_entity(
        &self,
        principal: &PrincipalContext,
        entity: StoredEntity,
    ) -> Result<(), QueryError> {
        let branch_prefix = entity
            .branch_prefix_hex
            .as_deref()
            .map(hex::decode)
            .transpose()?
            .map(PrefixCode);
        let write_dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: entity.tenant_id.clone(),
                branch_prefix: branch_prefix.clone(),
                sensitivity: Sensitivity::Internal,
                plane: EpistemicPlane::World,
                subject_id: None,
                operation: Operation::WriteFact,
            },
        );
        if !write_dec.allowed {
            let propose_dec = evaluate_acl(
                principal,
                &AclTarget {
                    tenant_id: entity.tenant_id.clone(),
                    branch_prefix,
                    sensitivity: Sensitivity::Internal,
                    plane: EpistemicPlane::Opinion,
                    subject_id: None,
                    operation: Operation::ProposeMemory,
                },
            );
            if !propose_dec.allowed {
                return Err(QueryError::AclDenied {
                    reason_code: write_dec.reason_code,
                    explanation: write_dec.explanation,
                });
            }
        }
        self.sql.upsert_entity(&entity)?;
        Ok(())
    }

    /// Retrieve an entity by `(tenant_id, entity_id)`.
    pub fn get_entity(
        &self,
        tenant_id: &str,
        entity_id: &str,
    ) -> Result<Option<StoredEntity>, QueryError> {
        Ok(self.sql.get_entity(tenant_id, entity_id)?)
    }

    // -----------------------------------------------------------------------
    // 4. Guarded Writes (Facts, Episodes, Experience, Memory Blocks)
    // -----------------------------------------------------------------------

    /// Evaluate and ingest a single candidate fact through the deterministic Write Guard.
    ///
    /// - `Allow`: seals subject-scoped payloads with `K_subject` (`AES-256-GCM`), writes SQL
    ///   `facts_eavt` + optional `associative_edges`, indexes in BM25 & Lorentz hot vector buffer,
    ///   and appends to the tenant's isolated WAL.
    /// - `Quarantine`: inserts a pending `QuarantineItem` without mutating `world`.
    /// - `Refuse`: returns typed [`GuardCode`] with zero side effects.
    pub fn ingest_fact(
        &self,
        principal: &PrincipalContext,
        input: IngestFactInput,
        now: i64,
    ) -> Result<IngestFactOutcome, QueryError> {
        let tenant_id = principal.effective.tenant_id.clone();
        let privacy_mode = self.get_tenant_privacy_mode(&tenant_id)?;
        let sealed_verified = input.sealed_transport_verified
            || self.get_sealed_attestation_digest(&tenant_id).is_some();

        if let Err(code) = check_write_privacy(
            privacy_mode,
            &input.value,
            &input.blind_tokens,
            sealed_verified,
        ) {
            let reason = match code {
                GuardCode::VaultCiphertextRequired => {
                    "trust-vault mode requires a valid 'gtv1.' ciphertext envelope and valid 'gts1.'/'gtt1.' blind-index tokens".to_string()
                }
                GuardCode::SealedAttestationFailed => {
                    "trust-sealed mode requires verified TEE attestation or EHBP sealed transport".to_string()
                }
                other => format!("write refused by privacy mode guard: {other:?}"),
            };
            return Ok(IngestFactOutcome::Refused { code, reason });
        }

        let is_trust_vault = privacy_mode == PrivacyMode::TrustVault;
        // In TrustVault mode, normalize to the canonical bare `gtv1.` ciphertext string so zero
        // wrapper objects or plaintext ever reach SQLite.
        let effective_value = if is_trust_vault {
            let gtv1 = extract_gtv1_ciphertext(&input.value).ok_or_else(|| {
                QueryError::InvalidArgument(
                    "trust-vault value must be a gtv1 ciphertext string".to_string(),
                )
            })?;
            Value::String(gtv1)
        } else {
            input.value.clone()
        };

        let branch_prefix = self.resolve_input_branch_prefix(
            &tenant_id,
            input.branch_id.as_deref(),
            input.branch_prefix_hex.as_deref(),
        )?;
        let branch_prefix_hex = branch_prefix.as_ref().map(PrefixCode::to_hex);

        // Look up any active world fact for contradiction screening.
        let existing_world = self
            .sql
            .get_active_world_fact(&tenant_id, &input.entity_id, &input.predicate, now)?;
        let tenant_master = self.tenant_master_key(&tenant_id);
        let existing_active_world_value = existing_world.as_ref().and_then(|f| {
            decrypt_stored_fact(&self.sql, &tenant_master, f).map(|v| (v, f.authority_tier))
        });

        // In TrustVault mode, skip server-side `poison.rs` plaintext inspection on the `gtv1.`
        // ciphertext (client screens on-device per ADR 0007), while still enforcing ACL,
        // authority, bitemporal window, protected namespaces, provenance, taxonomy edge, and
        // contradiction rules deterministically.
        let (guard_value, guard_existing_world) = if is_trust_vault {
            let existing_cmp = existing_active_world_value
                .as_ref()
                .map(|(existing_val, tier)| (Value::Bool(*existing_val == effective_value), *tier));
            (Value::Bool(true), existing_cmp)
        } else {
            (effective_value.clone(), existing_active_world_value.clone())
        };

        let write_req = WriteRequest {
            principal: principal.clone(),
            plane: input.plane,
            authority: input.authority,
            entity_id: input.entity_id.clone(),
            predicate: input.predicate.clone(),
            value: guard_value,
            branch_prefix: branch_prefix.clone(),
            sensitivity: input.sensitivity,
            subject_id: input.subject_id.clone(),
            episode_sha256: input.episode_sha256.clone(),
            span: input.span,
            extractor_id: input.extractor_id.clone(),
            is_taxonomy_edge: input.is_taxonomy_edge,
            target_block: None,
            existing_active_world_value: guard_existing_world,
        };

        let specs: Vec<MemoryBlockSpec> = self.block_specs.read().values().cloned().collect();
        match evaluate_write(&write_req, &self.protected_namespaces, &specs) {
            WriteDecision::Refuse { code, reason } => {
                Ok(IngestFactOutcome::Refused { code, reason })
            }
            WriteDecision::Quarantine { code, reason } => {
                let quarantine_id = format!("q_{}", Uuid::new_v4().simple());
                let kind = if input.is_taxonomy_edge {
                    QuarantineKind::TaxonomyEdge
                } else if code == GuardCode::ContradictionQuarantined {
                    QuarantineKind::Contradiction
                } else {
                    QuarantineKind::Proposal
                };
                let proposed_fact_json = json!({
                    "fact_id": input.fact_id,
                    "entity_id": input.entity_id,
                    "predicate": input.predicate,
                    "value": effective_value,
                    "sensitivity": input.sensitivity,
                    "subject_id": input.subject_id,
                    "branch_prefix_hex": branch_prefix_hex,
                    "episode_id": input.episode_id,
                    "confidence": input.confidence,
                    "valid_from": input.valid_from,
                    "valid_to": input.valid_to,
                });
                let item = QuarantineItem {
                    tenant_id,
                    quarantine_id: quarantine_id.clone(),
                    kind,
                    status: QuarantineStatus::Pending,
                    guard_code: guard_code_as_str(code).to_string(),
                    proposed_fact_json,
                    existing_fact_id: existing_world.as_ref().map(|f| f.fact_id.clone()),
                    existing_value_json: existing_active_world_value.map(|(v, _)| v),
                    proposed_parent_uuid: input.proposed_parent_uuid,
                    proposed_child_uuid: input.proposed_child_uuid,
                    proposed_relation: input.proposed_relation,
                    solely_semantic: input.solely_semantic,
                    episode_sha256: input.episode_sha256,
                    span_start: input.span.map(|(s, _)| s),
                    span_end: input.span.map(|(_, e)| e),
                    extractor_id: input.extractor_id,
                    branch_prefix_hex,
                    created_at: now,
                    decided_at: None,
                    decided_by: None,
                    decision_note: None,
                    subject_id: input.subject_id,
                    erased: false,
                };
                self.sql.insert_quarantine(&item)?;
                Ok(IngestFactOutcome::Quarantined {
                    quarantine_id,
                    code,
                    reason,
                })
            }
            WriteDecision::Allow => {
                // If updating an active World fact with equal/higher authority, supersede old fact.
                let mut superseded_fact_id = None;
                if input.plane == EpistemicPlane::World {
                    if let Some(ref existing) = existing_world {
                        if self.sql.supersede_fact(&tenant_id, &existing.fact_id, now)? {
                            superseded_fact_id = Some(existing.fact_id.clone());
                        }
                    }
                }

                let fact_id = input
                    .fact_id
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| format!("fact_{}", Uuid::new_v4().simple()));
                let valid_from = input.valid_from.unwrap_or(now);
                let valid_to = input.valid_to.unwrap_or(INFINITY_TS);
                let canonical_val = to_jcs_bytes(&effective_value)
                    .map_err(|e| QueryError::InvalidArgument(format!("JCS error: {e}")))?;

                let (value_json, value_cipher, digest_bytes, storage_payload) = if is_trust_vault {
                    // Store ONLY the client-encrypted `gtv1.` ciphertext string in `facts_eavt.value_json`.
                    (
                        Some(effective_value.clone()),
                        None,
                        canonical_val.clone(),
                        canonical_val,
                    )
                } else if let Some(ref sub_id) = input.subject_id {
                    let sk = self.get_or_create_subject_key(&tenant_id, sub_id, now)?;
                    let aad = EnvelopeAad {
                        tenant_id: tenant_id.clone(),
                        subject_id: sub_id.clone(),
                        record_id: fact_id.clone(),
                        plane: input.plane.as_str().to_string(),
                    };
                    let sealed = seal_payload(&sk, &aad, &canonical_val)?;
                    let cipher_bytes = sealed.to_bytes();
                    (
                        None,
                        Some(cipher_bytes.clone()),
                        cipher_bytes.clone(),
                        cipher_bytes,
                    )
                } else {
                    (
                        Some(effective_value.clone()),
                        None,
                        canonical_val.clone(),
                        canonical_val,
                    )
                };

                let hmac_salt = self.tenant_hmac_salt(&tenant_id);
                let episode_shas: Vec<String> = input.episode_sha256.iter().cloned().collect();
                let fact_digest = compute_fact_digest(
                    &hmac_salt,
                    &fact_id,
                    input.plane,
                    &input.predicate,
                    input.authority,
                    input.subject_id.as_deref(),
                    &digest_bytes,
                    valid_from,
                    valid_to,
                    &episode_shas,
                );

                let stored = StoredFact {
                    tenant_id: tenant_id.clone(),
                    fact_id: fact_id.clone(),
                    plane: input.plane,
                    entity_id: input.entity_id.clone(),
                    predicate: input.predicate.clone(),
                    value_json,
                    value_cipher,
                    authority_tier: input.authority,
                    sensitivity: input.sensitivity,
                    subject_id: input.subject_id.clone(),
                    branch_prefix_hex: branch_prefix_hex.clone(),
                    episode_id: input.episode_id,
                    episode_sha256: input.episode_sha256,
                    span_start: input.span.map(|(s, _)| s),
                    span_end: input.span.map(|(_, e)| e),
                    extractor_id: input.extractor_id,
                    confidence: input.confidence,
                    valid_from,
                    valid_to,
                    recorded_at: now,
                    superseded_at: INFINITY_TS,
                    fact_digest: fact_digest.clone(),
                    erased: false,
                    search_text: if is_trust_vault || input.subject_id.is_some() {
                        None
                    } else {
                        input.search_text.clone()
                    },
                };
                self.sql.insert_fact(&stored)?;

                // Insert associated graph edges into SQL for Stage-3 PPR.
                for edge_in in input.edges {
                    let edge_id = edge_in
                        .edge_id
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| format!("edge_{}", Uuid::new_v4().simple()));
                    let stored_edge = StoredEdge {
                        tenant_id: tenant_id.clone(),
                        edge_id,
                        src_entity_id: edge_in.src_entity_id,
                        dst_entity_id: edge_in.dst_entity_id,
                        relation: edge_in.relation,
                        weight: edge_in.weight,
                        fact_id: Some(fact_id.clone()),
                        plane: input.plane,
                        authority_tier: input.authority,
                        sensitivity: edge_in.sensitivity.unwrap_or(input.sensitivity),
                        subject_id: edge_in.subject_id.or_else(|| input.subject_id.clone()),
                        branch_prefix_hex: edge_in
                            .branch_prefix_hex
                            .or_else(|| branch_prefix_hex.clone()),
                        valid_from: edge_in.valid_from.unwrap_or(valid_from),
                        valid_to: edge_in.valid_to.unwrap_or(valid_to),
                        recorded_at: now,
                        superseded_at: INFINITY_TS,
                        erased: false,
                    };
                    self.sql.insert_edge(&stored_edge)?;
                }

                if is_trust_vault {
                    // Persist blind-index tokens ONLY; NEVER index `gtv1.` ciphertext into BM25 or
                    // vector search (ADR 0007).
                    self.sql.insert_vault_blind_tokens(
                        &tenant_id,
                        &fact_id,
                        input.subject_id.as_deref(),
                        &input.blind_tokens,
                        now,
                    )?;
                } else {
                    // Index in BM25 + Lorentz vector hot buffer + per-tenant physical WAL.
                    let lexical_text = build_fact_lexical_text(
                        &input.entity_id,
                        &input.predicate,
                        &effective_value,
                        input.search_text.as_deref(),
                    );
                    let lorentz = self.normalize_or_synthesize_lorentz(
                        input.lorentz,
                        &lexical_text,
                        branch_prefix.as_ref(),
                    )?;
                    let euclid = input.euclid.unwrap_or_default();
                    let prefix_bytes = branch_prefix
                        .as_ref()
                        .map(|p| p.as_bytes().to_vec())
                        .unwrap_or_default();

                    self.index_fact_in_memory_and_storage(
                        &tenant_id,
                        &fact_id,
                        &input.entity_id,
                        input.subject_id.clone(),
                        input.plane,
                        input.authority,
                        prefix_bytes,
                        lexical_text,
                        lorentz,
                        euclid,
                        storage_payload,
                    )?;
                }

                Ok(IngestFactOutcome::Allowed {
                    fact_id,
                    fact_digest,
                    superseded_fact_id,
                })
            }
        }
    }

    /// Insert an associative edge directly (enforces `Operation::WriteFact` / `ProposeMemory`).
    pub fn insert_edge(
        &self,
        principal: &PrincipalContext,
        edge: StoredEdge,
    ) -> Result<(), QueryError> {
        let branch_prefix = edge
            .branch_prefix_hex
            .as_deref()
            .map(hex::decode)
            .transpose()?
            .map(PrefixCode);
        let op = if edge.authority_tier <= AuthorityTier::ExtractedProposed {
            Operation::ProposeMemory
        } else {
            Operation::WriteFact
        };
        let dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: edge.tenant_id.clone(),
                branch_prefix,
                sensitivity: edge.sensitivity,
                plane: edge.plane,
                subject_id: edge.subject_id.clone(),
                operation: op,
            },
        );
        if !dec.allowed {
            return Err(QueryError::AclDenied {
                reason_code: dec.reason_code,
                explanation: dec.explanation,
            });
        }
        self.sql.insert_edge(&edge)?;
        Ok(())
    }

    /// Store a source episode (encrypting subject-scoped content under `K_subject`) and evaluate
    /// every extracted candidate triple through [`Self::ingest_fact`].
    pub fn ingest_episode(
        &self,
        principal: &PrincipalContext,
        input: IngestEpisodeInput,
        now: i64,
    ) -> Result<IngestEpisodeOutcome, QueryError> {
        let tenant_id = principal.effective.tenant_id.clone();
        let branch_prefix = self.resolve_input_branch_prefix(
            &tenant_id,
            input.branch_id.as_deref(),
            input.branch_prefix_hex.as_deref(),
        )?;
        let branch_prefix_hex = branch_prefix.as_ref().map(PrefixCode::to_hex);

        // Enforce ACL for episode ingestion (ProposeMemory or WriteFact).
        let primary_subject = input.subject_ids.first().cloned();
        let acl_propose = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.clone(),
                branch_prefix: branch_prefix.clone(),
                sensitivity: input.sensitivity,
                plane: EpistemicPlane::Observation,
                subject_id: primary_subject.clone(),
                operation: Operation::ProposeMemory,
            },
        );
        let acl_write = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.clone(),
                branch_prefix: branch_prefix.clone(),
                sensitivity: input.sensitivity,
                plane: EpistemicPlane::World,
                subject_id: primary_subject.clone(),
                operation: Operation::WriteFact,
            },
        );
        if !acl_propose.allowed && !acl_write.allowed {
            return Err(QueryError::AclDenied {
                reason_code: acl_propose.reason_code,
                explanation: acl_propose.explanation,
            });
        }

        let episode_id = input
            .episode_id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("ep_{}", Uuid::new_v4().simple()));
        let episode_sha256 = hex::encode(Sha256::digest(input.content_text.as_bytes()).as_slice());

        let (content_text, content_cipher) = if let Some(ref sub_id) = primary_subject {
            let sk = self.get_or_create_subject_key(&tenant_id, sub_id, now)?;
            let aad = EnvelopeAad {
                tenant_id: tenant_id.clone(),
                subject_id: sub_id.clone(),
                record_id: episode_id.clone(),
                plane: "episode".to_string(),
            };
            let sealed = seal_payload(&sk, &aad, input.content_text.as_bytes())?;
            (None, Some(sealed.to_bytes()))
        } else {
            (Some(input.content_text), None)
        };

        self.sql.insert_episode(&StoredEpisode {
            tenant_id: tenant_id.clone(),
            episode_id: episode_id.clone(),
            episode_sha256: episode_sha256.clone(),
            source_uri: input.source_uri,
            content_type: input.content_type,
            content_text,
            content_cipher,
            subject_ids: input.subject_ids,
            branch_prefix_hex: branch_prefix_hex.clone(),
            sensitivity: input.sensitivity,
            recorded_at: now,
            erased: false,
        })?;

        let mut triple_outcomes = Vec::with_capacity(input.extracted_triples.len());
        for mut triple in input.extracted_triples {
            if triple.episode_id.is_none() {
                triple.episode_id = Some(episode_id.clone());
            }
            if triple.episode_sha256.is_none() {
                triple.episode_sha256 = Some(episode_sha256.clone());
            }
            if triple.branch_prefix_hex.is_none() && triple.branch_id.is_none() {
                triple.branch_prefix_hex = branch_prefix_hex.clone();
            }
            let outcome = self.ingest_fact(principal, triple, now)?;
            triple_outcomes.push(outcome);
        }

        Ok(IngestEpisodeOutcome {
            episode_id,
            episode_sha256,
            triple_outcomes,
        })
    }

    /// Record an append-only operational experience entry (never mutates `world`!).
    pub fn record_experience(
        &self,
        principal: &PrincipalContext,
        input: RecordExperienceInput,
        now: i64,
    ) -> Result<StoredExperience, QueryError> {
        let tenant_id = principal.effective.tenant_id.clone();
        let branch_prefix = self.resolve_input_branch_prefix(
            &tenant_id,
            input.branch_id.as_deref(),
            input.branch_prefix_hex.as_deref(),
        )?;
        let branch_prefix_hex = branch_prefix.as_ref().map(PrefixCode::to_hex);

        let dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.clone(),
                branch_prefix: branch_prefix.clone(),
                sensitivity: input.sensitivity,
                plane: EpistemicPlane::Experience,
                subject_id: input.subject_id.clone(),
                operation: Operation::RecordExperience,
            },
        );
        if !dec.allowed {
            return Err(QueryError::AclDenied {
                reason_code: dec.reason_code,
                explanation: dec.explanation,
            });
        }

        // Screen operational log fields deterministically for secrets/injections.
        for field in [&input.action, &input.outcome] {
            if let PoisonVerdict::Refused {
                code,
                rule,
                matched_excerpt,
            } = scan_text(field)
            {
                return Err(QueryError::InvalidArgument(format!(
                    "experience refused ({:?}, rule='{}'): {}",
                    code, rule, matched_excerpt
                )));
            }
        }
        if let Some(ref details) = input.details_json {
            if let PoisonVerdict::Refused {
                code,
                rule,
                matched_excerpt,
            } = scan_json_value(details)
            {
                return Err(QueryError::InvalidArgument(format!(
                    "experience details refused ({:?}, rule='{}'): {}",
                    code, rule, matched_excerpt
                )));
            }
        }

        let experience_id = input
            .experience_id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("exp_{}", Uuid::new_v4().simple()));

        let exp = StoredExperience {
            tenant_id: tenant_id.clone(),
            experience_id: experience_id.clone(),
            agent_id: input.agent_id,
            session_id: input.session_id,
            action: input.action,
            outcome: input.outcome,
            guard_code: input.guard_code,
            receipt_digest: input.receipt_digest,
            subject_id: input.subject_id.clone(),
            branch_prefix_hex,
            sensitivity: input.sensitivity,
            details_json: input.details_json,
            recorded_at: now,
            erased: false,
        };
        self.sql.append_experience(&exp)?;

        // Index in BM25 under `experience` plane.
        let mut text = format!("{} {} {}", exp.agent_id, exp.action, exp.outcome);
        if let Some(ref d) = exp.details_json {
            text.push(' ');
            text.push_str(&d.to_string());
        }
        self.index.write().upsert_bm25_doc(Bm25Doc {
            doc_id: experience_id,
            tenant_id,
            entity_id: exp.agent_id.clone(),
            subject_id: exp.subject_id.clone(),
            plane: EpistemicPlane::Experience.as_str().to_string(),
            authority_tier: AuthorityTier::DeterministicRule.rank(),
            branch_prefix: branch_prefix
                .as_ref()
                .map(|p| p.as_bytes().to_vec())
                .unwrap_or_default(),
            text,
        });

        Ok(exp)
    }

    /// Update a named Guarded Memory Block: refuses `ReadOnly` blocks with `BlockReadOnly` and
    /// screens `AgentOpinionOnly` (`working_notes`) writes through `poison.rs` before persisting
    /// on the `opinion` plane (tier 0) with TTL.
    pub fn update_memory_block(
        &self,
        principal: &PrincipalContext,
        block_name: &str,
        content: String,
        ttl_seconds: Option<i64>,
        subject_id: Option<String>,
        now: i64,
    ) -> Result<IngestFactOutcome, QueryError> {
        let tenant_id = principal.effective.tenant_id.clone();
        let specs: Vec<MemoryBlockSpec> = self.block_specs.read().values().cloned().collect();
        let block_spec = specs.iter().find(|s| s.name == block_name).cloned();

        let write_req = WriteRequest {
            principal: principal.clone(),
            plane: EpistemicPlane::Opinion,
            authority: AuthorityTier::UserClaim,
            entity_id: format!("block:{block_name}"),
            predicate: format!("block.{block_name}"),
            value: Value::String(content.clone()),
            branch_prefix: Some(PrefixCode::root()),
            sensitivity: Sensitivity::Internal,
            subject_id: subject_id.clone(),
            episode_sha256: None,
            span: None,
            extractor_id: None,
            is_taxonomy_edge: false,
            target_block: Some(block_name.to_string()),
            existing_active_world_value: None,
        };

        match evaluate_write(&write_req, &self.protected_namespaces, &specs) {
            WriteDecision::Refuse { code, reason } => {
                Ok(IngestFactOutcome::Refused { code, reason })
            }
            WriteDecision::Quarantine { code, reason } => Ok(IngestFactOutcome::Quarantined {
                quarantine_id: format!("q_{}", Uuid::new_v4().simple()),
                code,
                reason,
            }),
            WriteDecision::Allow => {
                let effective_ttl = ttl_seconds
                    .or_else(|| block_spec.as_ref().and_then(|s| s.ttl_seconds))
                    .unwrap_or(86_400)
                    .max(1);
                let fact_id = format!("note_{}", Uuid::new_v4().simple());
                let valid_to = now.saturating_add(effective_ttl);
                let value = Value::String(content.clone());
                let canonical_val = to_jcs_bytes(&value)
                    .map_err(|e| QueryError::InvalidArgument(format!("JCS error: {e}")))?;

                let (value_json, value_cipher, digest_bytes, storage_payload) =
                    if let Some(ref sub_id) = subject_id {
                        let sk = self.get_or_create_subject_key(&tenant_id, sub_id, now)?;
                        let aad = EnvelopeAad {
                            tenant_id: tenant_id.clone(),
                            subject_id: sub_id.clone(),
                            record_id: fact_id.clone(),
                            plane: EpistemicPlane::Opinion.as_str().to_string(),
                        };
                        let sealed = seal_payload(&sk, &aad, &canonical_val)?;
                        let bytes = sealed.to_bytes();
                        (None, Some(bytes.clone()), bytes.clone(), bytes)
                    } else {
                        (Some(value.clone()), None, canonical_val.clone(), canonical_val)
                    };

                let hmac_salt = self.tenant_hmac_salt(&tenant_id);
                let fact_digest = compute_fact_digest(
                    &hmac_salt,
                    &fact_id,
                    EpistemicPlane::Opinion,
                    &format!("block.{block_name}"),
                    AuthorityTier::UserClaim,
                    subject_id.as_deref(),
                    &digest_bytes,
                    now,
                    valid_to,
                    &[],
                );

                let stored = StoredFact {
                    tenant_id: tenant_id.clone(),
                    fact_id: fact_id.clone(),
                    plane: EpistemicPlane::Opinion,
                    entity_id: format!("block:{block_name}"),
                    predicate: format!("block.{block_name}"),
                    value_json,
                    value_cipher,
                    authority_tier: AuthorityTier::UserClaim,
                    sensitivity: Sensitivity::Internal,
                    subject_id: subject_id.clone(),
                    branch_prefix_hex: Some(PrefixCode::root().to_hex()),
                    episode_id: None,
                    episode_sha256: None,
                    span_start: None,
                    span_end: None,
                    extractor_id: Some(principal.agent_or_actor.principal_id.clone()),
                    confidence: 1.0,
                    valid_from: now,
                    valid_to,
                    recorded_at: now,
                    superseded_at: INFINITY_TS,
                    fact_digest: fact_digest.clone(),
                    erased: false,
                    search_text: None,
                };
                self.sql.insert_fact(&stored)?;

                let lorentz = self.normalize_or_synthesize_lorentz(
                    None,
                    &content,
                    Some(&PrefixCode::root()),
                )?;
                self.index_fact_in_memory_and_storage(
                    &tenant_id,
                    &fact_id,
                    &format!("block:{block_name}"),
                    subject_id,
                    EpistemicPlane::Opinion,
                    AuthorityTier::UserClaim,
                    Vec::new(),
                    content,
                    lorentz,
                    Vec::new(),
                    storage_payload,
                )?;

                Ok(IngestFactOutcome::Allowed {
                    fact_id,
                    fact_digest,
                    superseded_fact_id: None,
                })
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5. 4-Stage Recall & Guarded Memory Block Rendering
    // -----------------------------------------------------------------------

    /// Execute the unified 4-stage retrieval pipeline returning verified hits, segregated
    /// `unverified_proposals`, PPR lineage, and an Ed25519-signed [`ContextReceipt`].
    pub fn recall(
        &self,
        principal: &PrincipalContext,
        req: RecallRequest,
    ) -> Result<RecallResponse, QueryError> {
        let tenant_id = &principal.effective.tenant_id;
        let privacy_mode = self.get_tenant_privacy_mode(tenant_id)?;
        let sealed_attestation_digest = if privacy_mode == PrivacyMode::TrustSealed {
            self.get_sealed_attestation_digest(tenant_id)
        } else {
            None
        };
        let tenant_master_key = self.tenant_master_key(tenant_id);
        let index_guard = self.index.read();
        let vec_to_fact = self.vector_id_to_fact.read();
        let fact_to_vec = self.fact_to_vector_id.read();
        let fact_lor = self.fact_lorentz.read();
        let specs: Vec<MemoryBlockSpec> = self.ordered_block_specs();

        let ctx = RecallContext {
            sql: &self.sql,
            index: &index_guard,
            signing_key: &self.signing_key,
            audit_lock: &self.audit_lock,
            tenant_master_key,
            vector_id_to_fact: &vec_to_fact,
            fact_to_vector_id: &fact_to_vec,
            fact_lorentz: &fact_lor,
            block_specs: &specs,
            aperture_k: self.aperture_k,
            privacy_mode,
            sealed_attestation_digest,
        };
        execute_recall(&ctx, principal, &req)
    }

    /// Execute blind-index retrieval over client-encrypted `gtv1.` records for a `trust-vault`
    /// tenant (ADR 0007).
    ///
    /// Validates every requested blind-index token via [`validate_blind_index`], matches candidate
    /// `fact_id`s from `vault_blind_indexes` (or all authorized vault facts if `blind_tokens` is
    /// empty), enforces ReadGuard (`acl`, bitemporal, `ErasedSubjects`, `min_authority`, `planes`),
    /// and signs & persists an honest `ContextReceipt` stamped with `privacy_mode = "trust-vault"`
    /// and the exact ADR 0007 `privacy_note`.
    #[allow(clippy::too_many_arguments)]
    pub fn query_vault_records(
        &self,
        principal: &PrincipalContext,
        blind_tokens: &[String],
        as_of: i64,
        recorded_as_of: Option<i64>,
        planes: Vec<EpistemicPlane>,
        min_authority: AuthorityTier,
        top_k: usize,
    ) -> Result<RecallResponse, QueryError> {
        let tenant_id = principal.effective.tenant_id.clone();
        let privacy_mode = self.get_tenant_privacy_mode(&tenant_id)?;
        if privacy_mode != PrivacyMode::TrustVault {
            return Err(QueryError::InvalidArgument(format!(
                "query_vault_records requires tenant '{}' to be in 'trust-vault' mode (active mode is '{}')",
                tenant_id,
                privacy_mode.as_str()
            )));
        }

        for token in blind_tokens {
            validate_blind_index(token)?;
        }

        let requested_planes = if planes.is_empty() {
            vec![
                EpistemicPlane::World,
                EpistemicPlane::Experience,
                EpistemicPlane::Observation,
            ]
        } else {
            planes
        };

        let index_guard = self.index.read();
        let erased_subjects = collect_erased_subjects(&self.sql, &index_guard, &tenant_id)?;
        let skeleton = load_taxonomy_skeleton(&self.sql, &tenant_id)?;
        let taxonomy_snapshot_id = skeleton
            .as_ref()
            .map(|s| s.taxonomy_snapshot_id.clone())
            .unwrap_or_else(|| "0".repeat(64));

        let mut fail_closed = false;
        let scoped_subject = match resolve_effective_subject_scope(principal, None) {
            Ok(s) => s,
            Err(()) => {
                fail_closed = true;
                None
            }
        };
        let branch_scope = if fail_closed {
            None
        } else {
            compute_scoped_branch_ranges(principal, None)
        };

        let all_visible_facts =
            if let Some((branch_prefix_ranges, include_unbranched)) = branch_scope {
                self.sql.query_facts_scoped(
                    &tenant_id,
                    &ScopedFactQuery {
                        as_of,
                        recorded_as_of,
                        subject_id: scoped_subject,
                        include_global_policies: true,
                        branch_prefix_ranges,
                        include_unbranched,
                        entity_ids: None,
                        include_erased: false,
                    },
                )?
            } else {
                Vec::new()
            };

        let memory_snapshot_id = match recorded_as_of {
            None => match self.sql.get_current_snapshot(&tenant_id)? {
                Some(snap) => snap.incremental_root,
                None => compute_memory_snapshot_id(&taxonomy_snapshot_id, &[]),
            },
            Some(rec_at) => match self.sql.get_snapshot_as_of(&tenant_id, rec_at)? {
                Some(snap) => snap.incremental_root,
                None => {
                    let active_snapshot_digests: Vec<String> = all_visible_facts
                        .iter()
                        .filter(|f| {
                            !f.erased
                                && !f
                                    .subject_id
                                    .as_deref()
                                    .is_some_and(|s| erased_subjects.contains(s))
                        })
                        .map(|f| f.fact_digest.clone())
                        .collect();
                    compute_memory_snapshot_id(&taxonomy_snapshot_id, &active_snapshot_digests)
                }
            },
        };

        let matched_fact_ids: Option<HashSet<String>> = if blind_tokens.is_empty() {
            None
        } else {
            let ids = self
                .sql
                .find_fact_ids_by_blind_tokens(&tenant_id, blind_tokens)?;
            Some(ids.into_iter().collect())
        };

        let include_unverified = requested_planes.contains(&EpistemicPlane::Opinion);
        let read_guard_req = ReadGuardRequest {
            principal: principal.clone(),
            query_time: TemporalQuery {
                as_of,
                recorded_as_of,
            },
            allowed_planes: requested_planes.clone(),
            min_authority,
            include_unverified_proposals: include_unverified,
            erased_subjects,
        };

        let mut verified_hits: Vec<RecallHit> = Vec::new();
        let mut unverified_hits: Vec<RecallHit> = Vec::new();

        for fact in &all_visible_facts {
            if let Some(ref allowed_ids) = matched_fact_ids {
                if !allowed_ids.contains(&fact.fact_id) {
                    continue;
                }
            }
            if fact.erased {
                continue;
            }
            let Some(value) = fact.value_json.clone() else {
                continue;
            };
            let cand_prefix = decode_prefix_opt(fact.branch_prefix_hex.as_deref());
            let cand = ReadCandidateRef {
                fact_id: &fact.fact_id,
                tenant_id: &fact.tenant_id,
                plane: fact.plane,
                authority: fact.authority_tier,
                branch_prefix: cand_prefix.as_ref(),
                sensitivity: fact.sensitivity,
                subject_id: fact.subject_id.as_deref(),
                window: fact.bitemporal_window(),
            };
            let disposition = filter_read_candidate_ref(&read_guard_req, &cand);
            if matches!(disposition, ReadDisposition::Exclude { .. }) {
                continue;
            }
            let hit = RecallHit {
                fact_id: fact.fact_id.clone(),
                entity_id: fact.entity_id.clone(),
                predicate: fact.predicate.clone(),
                value,
                plane: fact.plane,
                authority_tier: fact.authority_tier,
                sensitivity: fact.sensitivity,
                subject_id: fact.subject_id.clone(),
                branch_prefix_hex: fact.branch_prefix_hex.clone(),
                valid_from: fact.valid_from,
                valid_to: fact.valid_to,
                recorded_at: fact.recorded_at,
                superseded_at: fact.superseded_at,
                fact_digest: fact.fact_digest.clone(),
                episode_sha256: fact.episode_sha256.clone(),
                score: 1.0,
                bm25_score: 0.0,
                vector_score: 0.0,
                ppr_score: 0.0,
                ppr_hop_path: Vec::new(),
                explanation: None,
            };
            match disposition {
                ReadDisposition::AllowVerified => verified_hits.push(hit),
                ReadDisposition::AllowUnverifiedProposal => unverified_hits.push(hit),
                ReadDisposition::Exclude { .. } => {}
            }
        }

        let sort_and_cap = |hits: &mut Vec<RecallHit>| {
            hits.sort_by(|a, b| {
                b.authority_tier
                    .cmp(&a.authority_tier)
                    .then_with(|| b.recorded_at.cmp(&a.recorded_at))
                    .then_with(|| a.fact_id.cmp(&b.fact_id))
            });
            hits.truncate(top_k);
        };
        sort_and_cap(&mut verified_hits);
        sort_and_cap(&mut unverified_hits);

        let mut sorted_tokens: Vec<&str> = blind_tokens.iter().map(String::as_str).collect();
        sorted_tokens.sort_unstable();
        let query_digest = compute_query_digest(&json!({
            "kind": "vault_blind_index",
            "blind_tokens_sha256": hex::encode(Sha256::digest(sorted_tokens.join("\0").as_bytes()).as_slice()),
            "blind_token_count": blind_tokens.len(),
            "as_of": as_of,
            "recorded_as_of": recorded_as_of,
            "min_authority": min_authority.rank(),
            "planes": requested_planes.iter().map(|p| p.as_str()).collect::<Vec<_>>(),
            "top_k": top_k,
        }));

        let receipt = sign_and_persist_context_receipt(
            &self.sql,
            &self.signing_key,
            &self.audit_lock,
            &tenant_id,
            principal,
            as_of,
            recorded_as_of.unwrap_or(as_of),
            taxonomy_snapshot_id,
            memory_snapshot_id,
            min_authority.rank(),
            requested_planes
                .iter()
                .map(|p| p.as_str().to_string())
                .collect(),
            verified_hits.iter().map(to_receipt_entry).collect(),
            unverified_hits.iter().map(to_receipt_entry).collect(),
            query_digest,
            PrivacyMode::TrustVault,
            None,
        )?;

        Ok(RecallResponse {
            facts: verified_hits,
            unverified_proposals: unverified_hits,
            ppr_iterations: 0,
            ppr_converged: true,
            query_plan: "VaultBlindIndex".to_string(),
            receipt,
        })
    }

    // -----------------------------------------------------------------------
    // GeometerDB Phase 2 & Phase 3 Delegation: Pre-Action Checks, ActionReceipt,
    // and Task-Scoped Proposed Writes with Re-Validated Merge
    // -----------------------------------------------------------------------

    fn map_gdb_err(err: geometerdb_query::QueryError) -> QueryError {
        match err {
            geometerdb_query::QueryError::Sql(e) => QueryError::Sql(e),
            geometerdb_query::QueryError::Storage(e) => QueryError::Storage(e.into()),
            geometerdb_query::QueryError::Crypto(e) => QueryError::Crypto(e),
            geometerdb_query::QueryError::Taxonomy(e) => QueryError::Taxonomy(e),
            geometerdb_query::QueryError::Receipt(e) => QueryError::Receipt(e),
            geometerdb_query::QueryError::AclDenied {
                reason_code,
                explanation,
            } => QueryError::AclDenied {
                reason_code,
                explanation,
            },
            geometerdb_query::QueryError::NotFound(m) => QueryError::Sql(StoreError::NotFound(m)),
            geometerdb_query::QueryError::MissingRequiredEvidence(m) => {
                QueryError::MissingRequiredEvidence(m)
            }
            geometerdb_query::QueryError::Forbidden(m) => QueryError::Forbidden(m),
            geometerdb_query::QueryError::Conflict(m) => QueryError::Conflict(m),
            geometerdb_query::QueryError::ErasureIncomplete(m) => {
                QueryError::ErasureIncomplete(m)
            }
            geometerdb_query::QueryError::InvalidArgument(m) => QueryError::InvalidArgument(m),
            geometerdb_query::QueryError::Serialization(e) => QueryError::Serialization(e),
            geometerdb_query::QueryError::Io(e) => QueryError::Io(e),
            geometerdb_query::QueryError::Hex(e) => QueryError::Hex(e),
        }
    }

    /// Return current monotonic ACL revision for `tenant_id`.
    pub fn get_acl_revision(&self, tenant_id: &str) -> Result<u64, QueryError> {
        Ok(self.sql.get_acl_revision(tenant_id)?)
    }

    /// Return the highest applied SQL schema migration version (`schema_migrations`).
    pub fn schema_version(&self) -> Result<i32, QueryError> {
        Ok(self.sql.current_schema_version()?)
    }

    /// Phase 2: Prepare an agent action by returning authorized facts, signed `ContextReceipt`,
    /// `acl_revision`, TTL, and explicit commit-time preconditions (`GeometerDB` ADR 0003).
    pub fn prepare_action(
        &self,
        principal: &PrincipalContext,
        req: &geometerdb_query::ActionPrepRequest,
    ) -> Result<geometerdb_query::ActionPrepResponse, QueryError> {
        let tenant_id = &principal.effective.tenant_id;
        let privacy_mode = self.get_tenant_privacy_mode(tenant_id)?;
        let privacy_note = if privacy_mode == PrivacyMode::TrustVault {
            Some(TRUST_VAULT_RECEIPT_NOTE.to_string())
        } else {
            None
        };
        let sealed_attestation_digest = if privacy_mode == PrivacyMode::TrustSealed {
            self.get_sealed_attestation_digest(tenant_id)
        } else {
            None
        };
        let tenant_master_key = self.tenant_master_key(tenant_id);
        let index_guard = self.index.read();

        let ctx = geometerdb_query::QueryContext {
            sql: self.sql.inner(),
            index: index_guard.core_index(),
            signing_key: &self.signing_key,
            audit_lock: &self.audit_lock,
            tenant_master_key,
            privacy_mode: privacy_mode.as_str().to_string(),
            privacy_note,
            sealed_attestation_digest,
        };
        geometerdb_query::prepare_action(&ctx, principal, req).map_err(Self::map_gdb_err)
    }

    /// Phase 2: Re-check preconditions, TTL, and ACL revision at commit time and sign an offline-verifiable `ActionReceipt`.
    pub fn commit_action_outcome(
        &self,
        req: &geometerdb_query::ActionCommitRequest,
    ) -> Result<geometerdb_query::ActionCommitResponse, QueryError> {
        let tenant_id = &req.tenant_id;
        let privacy_mode = self.get_tenant_privacy_mode(tenant_id)?;
        let privacy_note = if privacy_mode == PrivacyMode::TrustVault {
            Some(TRUST_VAULT_RECEIPT_NOTE.to_string())
        } else {
            None
        };
        let sealed_attestation_digest = if privacy_mode == PrivacyMode::TrustSealed {
            self.get_sealed_attestation_digest(tenant_id)
        } else {
            None
        };
        let tenant_master_key = self.tenant_master_key(tenant_id);
        let index_guard = self.index.read();

        let ctx = geometerdb_query::QueryContext {
            sql: self.sql.inner(),
            index: index_guard.core_index(),
            signing_key: &self.signing_key,
            audit_lock: &self.audit_lock,
            tenant_master_key,
            privacy_mode: privacy_mode.as_str().to_string(),
            privacy_note,
            sealed_attestation_digest,
        };
        geometerdb_query::commit_action_outcome(&ctx, req).map_err(Self::map_gdb_err)
    }

    /// Phase 2: Settle a `reconciling` prepared action with a confirmed downstream outcome and
    /// sign an atomic superseding `ActionReceipt`.
    pub fn reconcile_action(
        &self,
        req: &geometerdb_query::ActionReconcileRequest,
    ) -> Result<geometerdb_query::ActionCommitResponse, QueryError> {
        let tenant_id = &req.tenant_id;
        let privacy_mode = self.get_tenant_privacy_mode(tenant_id)?;
        let privacy_note = if privacy_mode == PrivacyMode::TrustVault {
            Some(TRUST_VAULT_RECEIPT_NOTE.to_string())
        } else {
            None
        };
        let sealed_attestation_digest = if privacy_mode == PrivacyMode::TrustSealed {
            self.get_sealed_attestation_digest(tenant_id)
        } else {
            None
        };
        let tenant_master_key = self.tenant_master_key(tenant_id);
        let index_guard = self.index.read();

        let ctx = geometerdb_query::QueryContext {
            sql: self.sql.inner(),
            index: index_guard.core_index(),
            signing_key: &self.signing_key,
            audit_lock: &self.audit_lock,
            tenant_master_key,
            privacy_mode: privacy_mode.as_str().to_string(),
            privacy_note,
            sealed_attestation_digest,
        };
        geometerdb_query::reconcile_action(&ctx, req).map_err(Self::map_gdb_err)
    }

    /// Phase 2: Sub-second incident reconstruction timeline for any recorded `ActionReceipt`.
    pub fn explain_action(
        &self,
        tenant_id: &str,
        action_receipt_id: &str,
    ) -> Result<geometerdb_query::ActionExplanation, QueryError> {
        let privacy_mode = self.get_tenant_privacy_mode(tenant_id)?;
        let privacy_note = if privacy_mode == PrivacyMode::TrustVault {
            Some(TRUST_VAULT_RECEIPT_NOTE.to_string())
        } else {
            None
        };
        let sealed_attestation_digest = if privacy_mode == PrivacyMode::TrustSealed {
            self.get_sealed_attestation_digest(tenant_id)
        } else {
            None
        };
        let tenant_master_key = self.tenant_master_key(tenant_id);
        let index_guard = self.index.read();

        let ctx = geometerdb_query::QueryContext {
            sql: self.sql.inner(),
            index: index_guard.core_index(),
            signing_key: &self.signing_key,
            audit_lock: &self.audit_lock,
            tenant_master_key,
            privacy_mode: privacy_mode.as_str().to_string(),
            privacy_note,
            sealed_attestation_digest,
        };
        geometerdb_query::explain_action(&ctx, tenant_id, action_receipt_id)
            .map_err(Self::map_gdb_err)
    }

    /// List recent action commits in `tenant_id` (newest first) for Console & audit views.
    pub fn list_action_commits(
        &self,
        tenant_id: &str,
        limit: usize,
    ) -> Result<Vec<memory_store_sql::StoredActionCommit>, QueryError> {
        Ok(self.sql.list_action_commits(tenant_id, limit)?)
    }

    /// Phase 3: Open a task-scoped agent write session pinned to current snapshot root & ACL revision.
    pub fn open_task(
        &self,
        principal: &PrincipalContext,
        tenant_id: &str,
        delegated_subject_id: Option<String>,
        now_ms: i64,
    ) -> Result<memory_store_sql::StoredAgentTask, QueryError> {
        if principal.effective.tenant_mismatch || principal.effective.tenant_id != tenant_id {
            return Err(QueryError::AclDenied {
                reason_code: "tenant_mismatch".to_string(),
                explanation: format!(
                    "principal tenant '{}' does not match task tenant '{}'",
                    principal.effective.tenant_id, tenant_id
                ),
            });
        }
        let mut effective_principal = principal.clone();
        if let Some(sub) = delegated_subject_id.filter(|s| !s.trim().is_empty()) {
            if let Some(ref existing) = effective_principal.effective.subject_scope {
                if existing != &sub {
                    return Err(QueryError::AclDenied {
                        reason_code: "subject_scope_conflict".to_string(),
                        explanation: format!(
                            "delegated_subject_id '{sub}' conflicts with caller subject_scope '{existing}'"
                        ),
                    });
                }
            } else {
                effective_principal.effective.subject_scope = Some(sub);
            }
        }
        let now_ts = if now_ms > 10_000_000_000 {
            now_ms / 1000
        } else {
            now_ms
        };
        geometerdb_query::open_task(self.sql.inner(), &effective_principal, now_ts)
            .map_err(Self::map_gdb_err)
    }

    /// Phase 3: Attach a sourced proposed write to an open task (never mutates `world` directly).
    pub fn propose_write(
        &self,
        principal: &PrincipalContext,
        tenant_id: &str,
        task_id: &str,
        proposal: geometerdb_query::ProposalInput,
        now_ms: i64,
    ) -> Result<memory_store_sql::StoredTaskProposal, QueryError> {
        if principal.effective.tenant_mismatch || principal.effective.tenant_id != tenant_id {
            return Err(QueryError::AclDenied {
                reason_code: "tenant_mismatch".to_string(),
                explanation: format!(
                    "principal tenant '{}' does not match task tenant '{}'",
                    principal.effective.tenant_id, tenant_id
                ),
            });
        }
        let now_ts = if now_ms > 10_000_000_000 {
            now_ms / 1000
        } else {
            now_ms
        };
        geometerdb_query::propose_write(self.sql.inner(), principal, task_id, proposal, now_ts)
            .map_err(Self::map_gdb_err)
    }

    /// Phase 3: Re-validate live permissions, delegations, and source versions and merge/quarantine/reject task proposals.
    pub fn merge_task(
        &self,
        principal: &PrincipalContext,
        tenant_id: &str,
        task_id: &str,
        now_ms: i64,
    ) -> Result<geometerdb_query::TaskMergeReport, QueryError> {
        if principal.effective.tenant_mismatch || principal.effective.tenant_id != tenant_id {
            return Err(QueryError::AclDenied {
                reason_code: "tenant_mismatch".to_string(),
                explanation: format!(
                    "principal tenant '{}' does not match task tenant '{}'",
                    principal.effective.tenant_id, tenant_id
                ),
            });
        }
        let salt = self.tenant_hmac_salt(tenant_id);
        let now_ts = if now_ms > 10_000_000_000 {
            now_ms / 1000
        } else {
            now_ms
        };
        let mut index_guard = self.index.write();
        geometerdb_query::merge_task(
            self.sql.inner(),
            index_guard.core_index_mut(),
            &salt,
            principal,
            task_id,
            now_ts,
            now_ts,
        )
        .map_err(Self::map_gdb_err)
    }

    /// Fetch a task and all its proposals for inspection.
    pub fn get_task_with_proposals(
        &self,
        tenant_id: &str,
        task_id: &str,
    ) -> Result<
        Option<(
            memory_store_sql::StoredAgentTask,
            Vec<memory_store_sql::StoredTaskProposal>,
        )>,
        QueryError,
    > {
        let Some(task) = self.sql.get_task(tenant_id, task_id)? else {
            return Ok(None);
        };
        let proposals = self.sql.list_task_proposals(tenant_id, task_id)?;
        Ok(Some((task, proposals)))
    }

    /// Render token-budgeted Guarded Memory Blocks (`active_policy`, `account_limits`,
    /// `customer_record`, `past_outcomes`, `working_notes`) with an Ed25519-signed [`ContextReceipt`].
    pub fn get_memory_blocks(
        &self,
        principal: &PrincipalContext,
        req: BlocksRequest,
    ) -> Result<BlocksResponse, QueryError> {
        let tenant_id = &principal.effective.tenant_id;
        let privacy_mode = self.get_tenant_privacy_mode(tenant_id)?;
        let sealed_attestation_digest = if privacy_mode == PrivacyMode::TrustSealed {
            self.get_sealed_attestation_digest(tenant_id)
        } else {
            None
        };
        let tenant_master_key = self.tenant_master_key(tenant_id);
        let index_guard = self.index.read();
        let vec_to_fact = self.vector_id_to_fact.read();
        let fact_to_vec = self.fact_to_vector_id.read();
        let fact_lor = self.fact_lorentz.read();
        let specs: Vec<MemoryBlockSpec> = self.ordered_block_specs();

        let ctx = RecallContext {
            sql: &self.sql,
            index: &index_guard,
            signing_key: &self.signing_key,
            audit_lock: &self.audit_lock,
            tenant_master_key,
            vector_id_to_fact: &vec_to_fact,
            fact_to_vector_id: &fact_to_vec,
            fact_lorentz: &fact_lor,
            block_specs: &specs,
            aperture_k: self.aperture_k,
            privacy_mode,
            sealed_attestation_digest,
        };
        execute_get_memory_blocks(&ctx, principal, &req)
    }

    // -----------------------------------------------------------------------
    // 6. Quarantine Adjudication
    // -----------------------------------------------------------------------

    /// List quarantine items for the principal's tenant, pre-filtered by the principal's branch ACLs.
    pub fn list_quarantine(
        &self,
        principal: &PrincipalContext,
        status: Option<QuarantineStatus>,
    ) -> Result<Vec<QuarantineItem>, QueryError> {
        let tenant_id = &principal.effective.tenant_id;
        if principal.effective.tenant_mismatch
            || !principal
                .effective
                .allowed_operations
                .contains(&Operation::ReadFact)
        {
            return Err(QueryError::AclDenied {
                reason_code: "role_operation_denied".to_string(),
                explanation: "principal is not permitted to inspect quarantine".to_string(),
            });
        }
        let items = self.sql.list_quarantine(tenant_id, status)?;
        let filtered = items
            .into_iter()
            .filter(|item| {
                let prefix = item
                    .branch_prefix_hex
                    .as_deref()
                    .and_then(|h| hex::decode(h).ok())
                    .map(PrefixCode);
                evaluate_acl(
                    principal,
                    &AclTarget {
                        tenant_id: tenant_id.clone(),
                        branch_prefix: prefix,
                        sensitivity: Sensitivity::Internal,
                        plane: EpistemicPlane::World,
                        subject_id: None,
                        operation: Operation::ReadFact,
                    },
                )
                .allowed
            })
            .collect();
        Ok(filtered)
    }

    /// Promote a pending quarantine item into `world` at `AuthorityTier::HumanApproved` (tier 3).
    /// Enforces `Operation::PromoteQuarantine` ACL plus `no_self_loops`, `no_cycles`, and
    /// `check_parent_not_solely_semantic`.
    pub fn promote_quarantine(
        &self,
        principal: &PrincipalContext,
        quarantine_id: &str,
        now: i64,
    ) -> Result<PromotionOutcome, QueryError> {
        let tenant_id = principal.effective.tenant_id.clone();
        let item = self.sql.get_quarantine(&tenant_id, quarantine_id)?.ok_or_else(|| {
            QueryError::Sql(memory_store_sql::StoreError::NotFound(format!(
                "quarantine item '{quarantine_id}' not found"
            )))
        })?;
        let branch_prefix = item
            .branch_prefix_hex
            .as_deref()
            .map(hex::decode)
            .transpose()?
            .map(PrefixCode);

        let dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.clone(),
                branch_prefix,
                sensitivity: Sensitivity::Internal,
                plane: EpistemicPlane::World,
                subject_id: None,
                operation: Operation::PromoteQuarantine,
            },
        );
        if !dec.allowed {
            return Err(QueryError::AclDenied {
                reason_code: dec.reason_code,
                explanation: dec.explanation,
            });
        }

        let skeleton = self.get_taxonomy(&tenant_id)?;
        let outcome = promote_quarantine_item(
            &self.sql,
            &tenant_id,
            quarantine_id,
            &principal.agent_or_actor.principal_id,
            now,
            skeleton.as_ref(),
        )?;

        // Index the newly promoted World fact immediately in BM25 & Lorentz hot vector buffer.
        let pf = &outcome.promoted_fact;
        let val = pf.value_json.clone().unwrap_or(Value::Null);
        let lexical = build_fact_lexical_text(&pf.entity_id, &pf.predicate, &val, None);
        let prefix_bytes = pf
            .branch_prefix_hex
            .as_deref()
            .and_then(|h| hex::decode(h).ok())
            .unwrap_or_default();
        let prefix_code = PrefixCode(prefix_bytes.clone());
        let lorentz = self.normalize_or_synthesize_lorentz(None, &lexical, Some(&prefix_code))?;
        let payload_bytes = to_jcs_bytes(&val).unwrap_or_default();

        self.index_fact_in_memory_and_storage(
            &tenant_id,
            &pf.fact_id,
            &pf.entity_id,
            pf.subject_id.clone(),
            pf.plane,
            pf.authority_tier,
            prefix_bytes,
            lexical,
            lorentz,
            Vec::new(),
            payload_bytes,
        )?;

        Ok(outcome)
    }

    /// Reject a pending quarantine item (enforces `Operation::PromoteQuarantine` ACL).
    pub fn reject_quarantine(
        &self,
        principal: &PrincipalContext,
        quarantine_id: &str,
        decision_note: Option<&str>,
        now: i64,
    ) -> Result<QuarantineItem, QueryError> {
        let tenant_id = principal.effective.tenant_id.clone();
        let dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.clone(),
                branch_prefix: Some(PrefixCode::root()),
                sensitivity: Sensitivity::Internal,
                plane: EpistemicPlane::World,
                subject_id: None,
                operation: Operation::PromoteQuarantine,
            },
        );
        if !dec.allowed {
            return Err(QueryError::AclDenied {
                reason_code: dec.reason_code,
                explanation: dec.explanation,
            });
        }
        Ok(reject_quarantine_item(
            &self.sql,
            &tenant_id,
            quarantine_id,
            &principal.agent_or_actor.principal_id,
            now,
            decision_note,
        )?)
    }

    // -----------------------------------------------------------------------
    // 7. Cryptographic Erasure + Compaction + 4-Path Zero-Recall Probe
    // -----------------------------------------------------------------------

    /// Flush buffered records from a tenant's WAL into an immutable on-disk `GMSG` segment and
    /// register its RLNG [`IndexedSegment`] in [`MultiTenantIndex`].
    pub fn flush_tenant_segments(&self, tenant_id: &str) -> Result<Option<PathBuf>, QueryError> {
        let compaction_lock = self.tenant_compaction_lock(tenant_id);
        let _compaction_guard = compaction_lock.lock();
        let storage = TenantStorage::open(&self.storage_root, tenant_id)?;
        let wal_path = storage.wal_path();
        if !wal_path.exists() {
            return Ok(None);
        }
        let wal = storage.open_wal(self.hyp_dim, self.euclid_dim)?;
        let entries: Vec<WalEntry> = wal.replay()?.collect();
        drop(wal);
        if entries.is_empty() {
            return Ok(None);
        }

        let mut erased = self.index.read().erased().erased_for_tenant(tenant_id);
        let mut deleted_ids: HashSet<u64> = HashSet::new();
        let mut inserted: Vec<StorageRecord> = Vec::new();
        for entry in entries {
            match entry {
                WalEntry::Insert(rec) => inserted.push(rec),
                WalEntry::Delete(id) => {
                    deleted_ids.insert(id);
                }
                WalEntry::PurgeSubject(s) => {
                    erased.insert(s);
                }
            }
        }
        let live_records: Vec<StorageRecord> = inserted
            .into_iter()
            .filter(|r| {
                !r.tombstone
                    && !deleted_ids.contains(&r.id)
                    && !r
                        .subject_id
                        .as_deref()
                        .is_some_and(|s| erased.contains(s))
            })
            .collect();

        if live_records.is_empty() {
            let _ = fs::remove_file(&wal_path);
            return Ok(None);
        }

        let (seg_path, _) = storage.write_segment(&live_records, self.hyp_dim, self.euclid_dim)?;
        let _ = fs::remove_file(&wal_path);

        let reader = Arc::new(SegmentReader::open(&seg_path)?);
        let indexed = IndexedSegment::new(reader, &BuildParams::default());
        {
            let mut idx = self.index.write();
            let ti = idx.tenant_mut(tenant_id);
            ti.add_segment(indexed);
            for rec in &live_records {
                ti.remove_hot_vector(rec.id);
            }
        }
        Ok(Some(seg_path))
    }

    /// Execute two-stage DPDP §12 / GDPR Art. 17 right-to-be-forgotten erasure for `subject_id`:
    ///
    /// - **Stage 1 (< 10 ms synchronous):** Destroys `K_subject` in `subject_keys` and marks
    ///   `subject_id` erased in [`memory_index::ErasedSubjects`].
    /// - **Stage 2:** Purges SQL records, purges BM25 & hot vector buffers, compacts on-disk
    ///   per-tenant `GMSG` segments and WAL leaving zero recoverable bytes on disk, runs the
    ///   4-path zero-recall probe (`SQL`, `BM25`, `vector`, `PPR`), and emits a chained,
    ///   Ed25519-signed zero-PII [`ErasureReceipt`].
    pub fn forget_subject(
        &self,
        principal: &PrincipalContext,
        subject_id: &str,
        request_ref: &str,
        now: i64,
    ) -> Result<ErasureReceipt, QueryError> {
        let tenant_id = principal.effective.tenant_id.clone();
        let dec = evaluate_acl(
            principal,
            &AclTarget {
                tenant_id: tenant_id.clone(),
                branch_prefix: Some(PrefixCode::root()),
                sensitivity: Sensitivity::RestrictedPii,
                plane: EpistemicPlane::World,
                subject_id: Some(subject_id.to_string()),
                operation: Operation::ForgetSubject,
            },
        );
        if !dec.allowed {
            return Err(QueryError::AclDenied {
                reason_code: dec.reason_code,
                explanation: dec.explanation,
            });
        }

        // ---- Stage 1 (< 10 ms synchronous barrier): key destruction + atomic RAM tombstone ----
        let key_epoch_destroyed = self
            .sql
            .destroy_subject_key(&tenant_id, subject_id, now)?
            .unwrap_or(0);
        self.index.read().erased().mark_erased(&tenant_id, subject_id);

        // Snapshot subject-owned entity IDs BEFORE Stage-2 SQL purge so the post-purge PPR probe
        // verifies zero graph reachability for all erased-subject entities.
        let subject_entity_ids =
            snapshot_subject_entity_ids(self.sql.as_ref(), &tenant_id, subject_id, now)?;

        // ---- Stage 2: SQL purge, in-memory index purge, physical on-disk compaction ----
        let _purged_sql = self.sql.purge_subject_records(&tenant_id, subject_id)?;
        let _purge_stats = self
            .index
            .write()
            .purge_subject_from_memory_index(&tenant_id, subject_id);

        // Compact per-tenant on-disk segments AND scrub WAL so zero bytes of `subject_id` remain.
        // Guarded by per-tenant compaction lock; WAL is deleted ONLY AFTER atomic segment install.
        let compaction_lock = self.tenant_compaction_lock(&tenant_id);
        let _compaction_guard = compaction_lock.lock();

        let mut erased_set: HashSet<String> = self
            .index
            .read()
            .erased()
            .erased_for_tenant(&tenant_id);
        for s in self.sql.list_destroyed_subjects(&tenant_id)? {
            erased_set.insert(s);
        }
        erased_set.insert(subject_id.to_string());

        let storage = TenantStorage::open(&self.storage_root, &tenant_id)?;
        let seg_paths = storage.list_segments()?;
        let mut all_disk_records: Vec<StorageRecord> = Vec::new();
        for path in &seg_paths {
            let reader = SegmentReader::open(path)?;
            all_disk_records.extend(reader.all_records()?);
        }
        let wal_path = storage.wal_path();
        let wal_existed = wal_path.exists();
        let mut deleted_ids: HashSet<u64> = HashSet::new();
        if wal_existed {
            let wal = storage.open_wal(self.hyp_dim, self.euclid_dim)?;
            for entry in wal.replay()? {
                match entry {
                    WalEntry::Insert(rec) => all_disk_records.push(rec),
                    WalEntry::Delete(id) => {
                        deleted_ids.insert(id);
                    }
                    WalEntry::PurgeSubject(s) => {
                        erased_set.insert(s);
                    }
                }
            }
            drop(wal);
        }

        // Prevent resurrecting WAL-deleted records or tombstones during compaction.
        all_disk_records.retain(|r| {
            !r.tombstone
                && !deleted_ids.contains(&r.id)
                && !r
                    .subject_id
                    .as_deref()
                    .is_some_and(|s| erased_set.contains(s))
        });

        let compaction_completed = if !all_disk_records.is_empty() || !seg_paths.is_empty() {
            let outcome = compact_segments(
                storage.segments_dir(),
                &seg_paths,
                &all_disk_records,
                &erased_set,
                self.hyp_dim,
                self.euclid_dim,
            )?;
            let reader = Arc::new(SegmentReader::open(&outcome.new_segment_path)?);
            let indexed = IndexedSegment::new(reader, &BuildParams::default());
            let mut idx = self.index.write();
            let ti = idx.tenant_mut(&tenant_id);
            ti.replace_segments(vec![indexed]);
            ti.clear_hot_vectors();
            true
        } else {
            true
        };

        // Delete pre-erasure WAL ONLY AFTER `compact_segments` has atomically written, fsynced,
        // and installed the new segment (crash-safe: no surviving WAL records lost on crash).
        if wal_existed && wal_path.exists() {
            fs::remove_file(&wal_path)?;
        }
        drop(_compaction_guard);

        // ---- Explicit fail-closed 7-table residual payload audit probe ----
        let residuals = self.sql.count_subject_residual_payloads(&tenant_id, subject_id)?;
        let blind_residuals = self
            .sql
            .count_vault_blind_tokens_for_subject(&tenant_id, subject_id)?;
        if residuals.total() > 0 || blind_residuals > 0 {
            return Err(QueryError::ErasureIncomplete(format!(
                "erasure probe '{}' failed for tenant '{}': {} residual payload(s) remain \
                 (facts={}, edges={}, experience={}, episodes={}, task_proposals={}, quarantine={}, prepared_actions={}, vault_blind_tokens={})",
                geometerdb_query::ERASURE_PROBE_RESIDUAL_PAYLOAD_COUNT_ZERO,
                tenant_id,
                residuals.total().saturating_add(blind_residuals),
                residuals.facts,
                residuals.edges,
                residuals.experience,
                residuals.episodes,
                residuals.task_proposals,
                residuals.quarantine,
                residuals.prepared_actions,
                blind_residuals,
            )));
        }

        // ---- 4-path zero-recall probe (SQL, BM25, Lorentz Vector, PPR) ----
        let probe_sql_hits = probe_sql_subject_hits(self.sql.as_ref(), &tenant_id, subject_id)?
            .saturating_add(blind_residuals);
        let probe_bm25_hits = {
            let idx = self.index.read();
            probe_bm25_subject_hits(idx.core_index(), &tenant_id, subject_id)
        };
        let probe_vector_hits = self.probe_vector_subject_hits(&tenant_id, subject_id);
        let probe_ppr_hits = {
            let idx = self.index.read();
            probe_ppr_subject_hits(
                self.sql.as_ref(),
                idx.core_index(),
                &tenant_id,
                &subject_entity_ids,
                now,
            )?
        };

        // ---- Build & sign zero-PII ErasureReceipt chained in audit_chain ----
        let privacy_mode = self.get_tenant_privacy_mode(&tenant_id)?;
        let sealed_attestation_digest = if privacy_mode == PrivacyMode::TrustSealed {
            self.get_sealed_attestation_digest(&tenant_id)
        } else {
            None
        };
        let (privacy_mode_str, privacy_note, sealed_digest) =
            receipt_privacy_fields(privacy_mode, sealed_attestation_digest)?;

        let hmac_salt = self.tenant_hmac_salt(&tenant_id);
        let subject_digest_hmac = hmac_subject_digest(&hmac_salt, subject_id);

        let _audit_guard = self.audit_lock.lock();
        let prev_receipt_hash = self.sql.latest_audit_hash(&tenant_id)?;
        let receipt_id = format!("erase_{}", Uuid::new_v4().simple());

        let payload = ErasureReceiptPayload {
            schema_version: ATTEST_SCHEMA_VERSION.to_string(),
            kind: KIND_ERASURE_RECEIPT.to_string(),
            receipt_id: receipt_id.clone(),
            tenant_id: tenant_id.clone(),
            subject_digest_hmac,
            request_ref: request_ref.to_string(),
            key_epoch_destroyed,
            erased_at: now,
            probe_sql_hits,
            probe_bm25_hits,
            probe_vector_hits,
            probe_ppr_hits,
            compaction_completed,
            prev_receipt_hash,
            privacy_mode: privacy_mode_str,
            privacy_note,
            sealed_attestation_digest: sealed_digest,
        };

        let receipt = sign_erasure_receipt(payload, &self.signing_key)?;
        let envelope_json = serde_json::to_value(&receipt)?;
        self.sql.append_audit_receipt(
            &tenant_id,
            &receipt_id,
            KIND_ERASURE_RECEIPT,
            &envelope_json,
            now,
        )?;

        Ok(receipt)
    }

    fn probe_vector_subject_hits(&self, tenant_id: &str, subject_id: &str) -> u64 {
        let idx = self.index.read();
        let Some(ti) = idx.tenant(tenant_id) else {
            return 0;
        };
        let mut probe_poincare = vec![0.0f32; self.hyp_dim];
        probe_poincare[0] = 0.25;
        let q_lor = math::poincare_to_lorentz_f32(&probe_poincare);

        // Check both filtered vector search AND direct segment/hot inspection.
        let mut subject_ids_in_segs: HashSet<u64> = HashSet::new();
        for seg in ti.segments() {
            for id in seg.record_ids_for_subject(tenant_id, subject_id) {
                subject_ids_in_segs.insert(id);
            }
        }
        let search_hits = ti.query_vector_filtered(
            &q_lor,
            256,
            1024,
            &Restriction::default(),
            &all_eligible,
        );
        let leaked_from_search = search_hits
            .iter()
            .filter(|h| subject_ids_in_segs.contains(&h.id))
            .count() as u64;
        // After physical compaction, `subject_ids_in_segs` itself must also be 0.
        leaked_from_search.max(subject_ids_in_segs.len() as u64)
    }

    // -----------------------------------------------------------------------
    // 8. Signed SnapshotManifest & Audit Chain Inspection
    // -----------------------------------------------------------------------

    /// Build and Ed25519-sign a [`SnapshotManifest`] committing to the tenant's active facts,
    /// taxonomy snapshot, and on-disk segment digests.
    pub fn build_snapshot_manifest(
        &self,
        tenant_id: &str,
        as_of: i64,
    ) -> Result<SnapshotManifest, QueryError> {
        let erased = self.index.read().erased().erased_for_tenant(tenant_id);
        let taxonomy_snapshot_id = self
            .get_taxonomy(tenant_id)?
            .map(|s| s.taxonomy_snapshot_id)
            .unwrap_or_else(|| "0".repeat(64));

        let active_facts = self
            .sql
            .query_facts(tenant_id, &FactQueryFilter::live(as_of))?;
        let mut active_fact_digests: Vec<String> = active_facts
            .into_iter()
            .filter(|f| {
                !f.erased
                    && !f
                        .subject_id
                        .as_deref()
                        .is_some_and(|s| erased.contains(s))
            })
            .map(|f| f.fact_digest)
            .collect();
        active_fact_digests.sort();
        active_fact_digests.dedup();

        let memory_snapshot_id =
            compute_memory_snapshot_id(&taxonomy_snapshot_id, &active_fact_digests);

        let storage = TenantStorage::open(&self.storage_root, tenant_id)?;
        let mut seg_hasher = Sha256::new();
        seg_hasher.update(b"geometer-memory-segments/1\0");
        for path in storage.list_segments()? {
            let reader = SegmentReader::open(&path)?;
            seg_hasher.update(reader.file_digest());
        }
        let segment_manifest_digest = hex::encode(seg_hasher.finalize().as_slice());

        let payload = SnapshotManifestPayload {
            schema_version: ATTEST_SCHEMA_VERSION.to_string(),
            kind: KIND_SNAPSHOT_MANIFEST.to_string(),
            tenant_id: tenant_id.to_string(),
            taxonomy_snapshot_id,
            fact_count: active_fact_digests.len() as u64,
            active_fact_digests,
            memory_snapshot_id,
            segment_manifest_digest,
        };
        Ok(sign_snapshot_manifest(payload, &self.signing_key)?)
    }

    /// Fetch a single receipt entry from `audit_chain` by `(tenant_id, receipt_id)`.
    pub fn get_receipt(
        &self,
        tenant_id: &str,
        receipt_id: &str,
    ) -> Result<Option<AuditChainEntry>, QueryError> {
        Ok(self.sql.get_receipt_by_id(tenant_id, receipt_id)?)
    }

    /// List the complete ordered `audit_chain` for `tenant_id`.
    pub fn list_audit_chain(&self, tenant_id: &str) -> Result<Vec<AuditChainEntry>, QueryError> {
        Ok(self.sql.list_audit_chain(tenant_id)?)
    }

    /// Record a signed legal terms acceptance entry into the append-only hash-chained `audit_chain`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_terms_acceptance(
        &self,
        tenant_id: &str,
        workspace: &str,
        terms_version: &str,
        terms_sha256: &str,
        accepted_by: &str,
        accepted_at_rfc3339: &str,
        now: i64,
    ) -> Result<TermsAcceptanceReceipt, QueryError> {
        let accepted_by = accepted_by.trim();
        if accepted_by.is_empty() {
            return Err(QueryError::InvalidArgument(
                "accepted_by must not be empty".to_string(),
            ));
        }

        let _audit_guard = self.audit_lock.lock();
        let prev_receipt_hash = self.sql.latest_audit_hash(tenant_id)?;
        let receipt_id = format!("terms_{}", Uuid::new_v4().simple());

        let payload = TermsAcceptancePayload {
            schema_version: ATTEST_SCHEMA_VERSION.to_string(),
            kind: KIND_TERMS_ACCEPTANCE.to_string(),
            receipt_id: receipt_id.clone(),
            tenant_id: tenant_id.to_string(),
            workspace: workspace.to_string(),
            terms_version: terms_version.to_string(),
            terms_sha256: terms_sha256.to_string(),
            accepted: true,
            accepted_by: accepted_by.to_string(),
            accepted_at: accepted_at_rfc3339.to_string(),
            recorded_at_unix: now,
            prev_receipt_hash,
        };

        let receipt = sign_terms_acceptance_receipt(payload, &self.signing_key)?;
        let envelope_json = serde_json::to_value(&receipt)?;
        self.sql.append_audit_receipt(
            tenant_id,
            &receipt_id,
            KIND_TERMS_ACCEPTANCE,
            &envelope_json,
            now,
        )?;
        Ok(receipt)
    }

    /// Return the most recent signed [`TermsAcceptanceReceipt`] recorded in `audit_chain` for `tenant_id`.
    pub fn latest_terms_acceptance(
        &self,
        tenant_id: &str,
    ) -> Result<Option<TermsAcceptanceReceipt>, QueryError> {
        let entries = self.sql.list_audit_chain(tenant_id)?;
        for entry in entries.into_iter().rev() {
            if entry.kind == KIND_TERMS_ACCEPTANCE {
                let parsed: TermsAcceptanceReceipt = serde_json::from_value(entry.envelope_json)?;
                return Ok(Some(parsed));
            }
        }
        Ok(None)
    }

    // -----------------------------------------------------------------------
    // 9. Server-Side ACL-Pre-Pruned Visualiser Neighborhood (ADR 0006 T8)
    // -----------------------------------------------------------------------

    /// Compute an ACL-pre-pruned neighborhood subgraph around `req.center_id`.
    ///
    /// ## ADR 0006 T8 Zero Side-Channel Invariant
    /// - Denied subtrees, nodes, and edges are omitted COMPLETELY before traversal: **zero**
    ///   `"redacted"` stubs and **zero** leaked degree counts (`visible_degree` counts ONLY
    ///   authorized edges!).
    /// - When the authorized neighborhood exceeds [`VISUALISER_CLUSTER_THRESHOLD`] (`500`) nodes
    ///   or `req.limit`, overflow authorized nodes are deterministically grouped into supernodes.
    pub fn visualiser_neighborhood(
        &self,
        principal: &PrincipalContext,
        req: VisualiserNeighborhoodRequest,
    ) -> Result<VisualiserNeighborhoodResponse, QueryError> {
        let tenant_id = principal.effective.tenant_id.clone();
        if principal.effective.tenant_mismatch
            || principal.effective.subject_scope_conflict
            || !principal
                .effective
                .allowed_operations
                .contains(&Operation::ViewVisualiser)
        {
            return Err(QueryError::AclDenied {
                reason_code: "role_operation_denied".to_string(),
                explanation: "effective principal does not permit Operation::ViewVisualiser"
                    .to_string(),
            });
        }

        let privacy_mode = self.get_tenant_privacy_mode(&tenant_id)?;
        let is_trust_vault = privacy_mode == PrivacyMode::TrustVault;

        let query_time = TemporalQuery {
            as_of: req.as_of,
            recorded_as_of: req.recorded_as_of,
        };
        let allowed_planes: HashSet<EpistemicPlane> = if req.planes.is_empty() {
            [
                EpistemicPlane::World,
                EpistemicPlane::Experience,
                EpistemicPlane::Observation,
                EpistemicPlane::Opinion,
            ]
            .into_iter()
            .collect()
        } else {
            req.planes.iter().copied().collect()
        };
        let probe_plane = allowed_planes
            .iter()
            .copied()
            .find(|p| principal.effective.allowed_planes.contains(p))
            .unwrap_or(EpistemicPlane::World);

        let mut erased = self.index.read().erased().erased_for_tenant(&tenant_id);
        for s in self.sql.list_destroyed_subjects(&tenant_id)? {
            erased.insert(s);
        }

        let entities: HashMap<String, StoredEntity> = self
            .sql
            .list_entities(&tenant_id)?
            .into_iter()
            .map(|e| (e.entity_id.clone(), e))
            .collect();

        // Pre-prune entities strictly by ACL (never include denied branches).
        let facts = self.sql.query_facts(
            &tenant_id,
            &FactQueryFilter {
                as_of: req.as_of,
                recorded_as_of: req.recorded_as_of,
                ..FactQueryFilter::live(req.as_of)
            },
        )?;
        let mut eligible_fact_entities: HashSet<String> = HashSet::new();
        let mut denied_only_entities: HashSet<String> = HashSet::new();
        let mut authorized_facts: Vec<&StoredFact> = Vec::new();
        for f in &facts {
            if f.erased
                || f.subject_id
                    .as_deref()
                    .is_some_and(|s| erased.contains(s))
                || !allowed_planes.contains(&f.plane)
            {
                denied_only_entities.insert(f.entity_id.clone());
                continue;
            }
            let prefix = f
                .branch_prefix_hex
                .as_deref()
                .and_then(|h| hex::decode(h).ok())
                .map(PrefixCode);
            let dec = evaluate_acl(
                principal,
                &AclTarget {
                    tenant_id: tenant_id.clone(),
                    branch_prefix: prefix,
                    sensitivity: f.sensitivity,
                    plane: f.plane,
                    subject_id: f.subject_id.clone(),
                    operation: Operation::ReadFact,
                },
            );
            if dec.allowed {
                eligible_fact_entities.insert(f.entity_id.clone());
                authorized_facts.push(f);
            } else {
                denied_only_entities.insert(f.entity_id.clone());
            }
        }

        let scoped_erased_count = if let Some(ref sub_scope) = principal.effective.subject_scope {
            usize::from(erased.contains(sub_scope))
        } else {
            erased.len()
        };

        let is_node_authorized = |node_id: &str| -> bool {
            if let Some(ent) = entities.get(node_id) {
                let prefix = ent
                    .branch_prefix_hex
                    .as_deref()
                    .and_then(|h| hex::decode(h).ok())
                    .map(PrefixCode);
                let dec = evaluate_acl(
                    principal,
                    &AclTarget {
                        tenant_id: tenant_id.clone(),
                        branch_prefix: prefix,
                        sensitivity: Sensitivity::Public,
                        plane: probe_plane,
                        subject_id: None,
                        operation: Operation::ReadFact,
                    },
                );
                if !dec.allowed {
                    return false;
                }
            }
            if eligible_fact_entities.contains(node_id) {
                return true;
            }
            if denied_only_entities.contains(node_id) {
                return false;
            }
            entities.contains_key(node_id)
        };

        // If center itself is unauthorized or absent, return empty neighborhood (zero existence leak!).
        if !is_node_authorized(&req.center_id) {
            let vault_metadata = if is_trust_vault {
                Some(VaultVisualiserMetadata {
                    blind_index_count: 0,
                    earliest_recorded_at: None,
                    latest_recorded_at: None,
                    plane_counts: BTreeMap::new(),
                    erased_subject_count: scoped_erased_count,
                    has_erased_records: scoped_erased_count > 0,
                })
            } else {
                None
            };
            return Ok(VisualiserNeighborhoodResponse {
                center_id: req.center_id,
                nodes: Vec::new(),
                edges: Vec::new(),
                clustered: false,
                total_authorized_nodes: 0,
                privacy_mode: privacy_mode.as_str().to_string(),
                vault_metadata,
            });
        }

        // Pre-prune edges strictly by ACL + bitemporal + erasure + authorized endpoints.
        let raw_edges = self
            .sql
            .list_edges(&tenant_id, req.as_of, req.recorded_as_of)?;
        let mut adj: HashMap<String, Vec<VisualiserEdge>> = HashMap::new();
        let mut authorized_edges: Vec<VisualiserEdge> = Vec::new();
        for e in raw_edges {
            if e.erased
                || !allowed_planes.contains(&e.plane)
                || !is_visible(&e.bitemporal_window(), &query_time)
                || e.subject_id
                    .as_deref()
                    .is_some_and(|s| erased.contains(s))
            {
                continue;
            }
            let prefix = e
                .branch_prefix_hex
                .as_deref()
                .and_then(|h| hex::decode(h).ok())
                .map(PrefixCode);
            let dec = evaluate_acl(
                principal,
                &AclTarget {
                    tenant_id: tenant_id.clone(),
                    branch_prefix: prefix,
                    sensitivity: e.sensitivity,
                    plane: e.plane,
                    subject_id: e.subject_id.clone(),
                    operation: Operation::ReadFact,
                },
            );
            if !dec.allowed {
                continue;
            }
            if !is_node_authorized(&e.src_entity_id) || !is_node_authorized(&e.dst_entity_id) {
                continue;
            }
            let ve = VisualiserEdge {
                edge_id: e.edge_id,
                src: e.src_entity_id.clone(),
                dst: e.dst_entity_id.clone(),
                relation: if is_trust_vault {
                    "vault_link".to_string()
                } else {
                    e.relation
                },
                weight: e.weight,
                plane: e.plane,
                authority_tier: e.authority_tier,
            };
            adj.entry(e.src_entity_id).or_default().push(ve.clone());
            adj.entry(e.dst_entity_id).or_default().push(ve.clone());
            authorized_edges.push(ve);
        }

        // Bounded BFS strictly over pre-pruned authorized adjacency.
        let mut visited: BTreeSet<String> = BTreeSet::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();
        visited.insert(req.center_id.clone());
        queue.push_back((req.center_id.clone(), 0));

        while let Some((curr, depth)) = queue.pop_front() {
            if depth >= req.hops {
                continue;
            }
            if let Some(edges) = adj.get(&curr) {
                for e in edges {
                    let nb = if e.src == curr { &e.dst } else { &e.src };
                    if visited.insert(nb.clone()) {
                        queue.push_back((nb.clone(), depth + 1));
                    }
                }
            }
        }

        let visible_edges: Vec<VisualiserEdge> = authorized_edges
            .into_iter()
            .filter(|e| visited.contains(&e.src) && visited.contains(&e.dst))
            .collect();

        let mut visible_degrees: HashMap<String, usize> = HashMap::new();
        for e in &visible_edges {
            *visible_degrees.entry(e.src.clone()).or_insert(0) += 1;
            *visible_degrees.entry(e.dst.clone()).or_insert(0) += 1;
        }

        // In TrustVault mode, compute strictly structural metadata (blind-index counts, timestamps,
        // plane counts, erasure status) with zero plaintext payloads or entity canonical names.
        let vault_metadata = if is_trust_vault {
            let mut visible_fact_ids: Vec<String> = Vec::new();
            let mut plane_counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut earliest_recorded_at: Option<i64> = None;
            let mut latest_recorded_at: Option<i64> = None;
            for f in &authorized_facts {
                if !visited.contains(&f.entity_id) {
                    continue;
                }
                visible_fact_ids.push(f.fact_id.clone());
                *plane_counts.entry(f.plane.as_str().to_string()).or_insert(0) += 1;
                earliest_recorded_at = Some(
                    earliest_recorded_at
                        .map_or(f.recorded_at, |cur| cur.min(f.recorded_at)),
                );
                latest_recorded_at = Some(
                    latest_recorded_at.map_or(f.recorded_at, |cur| cur.max(f.recorded_at)),
                );
            }
            let blind_index_count = self
                .sql
                .count_vault_blind_tokens_for_facts(&tenant_id, &visible_fact_ids)?;
            Some(VaultVisualiserMetadata {
                blind_index_count,
                earliest_recorded_at,
                latest_recorded_at,
                plane_counts,
                erased_subject_count: scoped_erased_count,
                has_erased_records: scoped_erased_count > 0,
            })
        } else {
            None
        };

        let total_authorized_nodes = visited.len();
        let cap = req.limit.min(VISUALISER_CLUSTER_THRESHOLD).max(1);

        if total_authorized_nodes <= cap {
            let nodes: Vec<VisualiserNode> = visited
                .into_iter()
                .map(|id| {
                    let ent = entities.get(&id);
                    let label = if is_trust_vault {
                        format!("vault_entity:{id}")
                    } else {
                        ent.map(|e| e.canonical_name.clone())
                            .unwrap_or_else(|| id.clone())
                    };
                    VisualiserNode {
                        label,
                        entity_kind: if is_trust_vault {
                            "vault_encrypted".to_string()
                        } else {
                            ent.map(|e| e.entity_kind.clone())
                                .unwrap_or_else(|| "entity".to_string())
                        },
                        branch_prefix_hex: ent.and_then(|e| e.branch_prefix_hex.clone()),
                        visible_degree: visible_degrees.get(&id).copied().unwrap_or(0),
                        is_cluster: false,
                        cluster_member_count: None,
                        id,
                    }
                })
                .collect();

            return Ok(VisualiserNeighborhoodResponse {
                center_id: req.center_id,
                nodes,
                edges: visible_edges,
                clustered: false,
                total_authorized_nodes,
                privacy_mode: privacy_mode.as_str().to_string(),
                vault_metadata,
            });
        }

        // Supernode clustering above `cap` (default 500): keep center + highest-degree nodes,
        // cluster remaining authorized nodes by `(branch_prefix_hex, entity_kind)`.
        let mut ranked_ids: Vec<String> = visited.into_iter().collect();
        ranked_ids.sort_by(|a, b| {
            let a_center = a == &req.center_id;
            let b_center = b == &req.center_id;
            b_center
                .cmp(&a_center)
                .then_with(|| {
                    visible_degrees
                        .get(b)
                        .copied()
                        .unwrap_or(0)
                        .cmp(&visible_degrees.get(a).copied().unwrap_or(0))
                })
                .then_with(|| a.cmp(b))
        });

        let keep_count = cap.saturating_sub(1).max(1);
        let kept_set: HashSet<String> = ranked_ids.iter().take(keep_count).cloned().collect();

        let mut node_to_cluster: HashMap<String, String> = HashMap::new();
        let mut cluster_members: BTreeMap<(Option<String>, String), Vec<String>> = BTreeMap::new();
        for id in ranked_ids.iter().skip(keep_count) {
            let ent = entities.get(id);
            let branch = ent.and_then(|e| e.branch_prefix_hex.clone());
            let kind = if is_trust_vault {
                "vault_encrypted".to_string()
            } else {
                ent.map(|e| e.entity_kind.clone())
                    .unwrap_or_else(|| "entity".to_string())
            };
            cluster_members.entry((branch, kind)).or_default().push(id.clone());
        }

        let mut nodes: Vec<VisualiserNode> = Vec::with_capacity(keep_count + cluster_members.len());
        for id in ranked_ids.iter().take(keep_count) {
            let ent = entities.get(id);
            let label = if is_trust_vault {
                format!("vault_entity:{id}")
            } else {
                ent.map(|e| e.canonical_name.clone())
                    .unwrap_or_else(|| id.clone())
            };
            nodes.push(VisualiserNode {
                id: id.clone(),
                label,
                entity_kind: if is_trust_vault {
                    "vault_encrypted".to_string()
                } else {
                    ent.map(|e| e.entity_kind.clone())
                        .unwrap_or_else(|| "entity".to_string())
                },
                branch_prefix_hex: ent.and_then(|e| e.branch_prefix_hex.clone()),
                visible_degree: visible_degrees.get(id).copied().unwrap_or(0),
                is_cluster: false,
                cluster_member_count: None,
            });
        }

        for ((branch, kind), members) in cluster_members {
            let cid = format!(
                "cluster:{}:{}",
                branch.as_deref().unwrap_or("root"),
                kind
            );
            for m in &members {
                node_to_cluster.insert(m.clone(), cid.clone());
            }
            nodes.push(VisualiserNode {
                id: cid,
                label: format!("{} ({} nodes)", kind, members.len()),
                entity_kind: kind,
                branch_prefix_hex: branch,
                visible_degree: 0,
                is_cluster: true,
                cluster_member_count: Some(members.len()),
            });
        }

        // Redirect edges touching clustered nodes to their supernode IDs and recount degrees.
        let mut remapped_edges: Vec<VisualiserEdge> = Vec::new();
        let mut seen_edge_keys: HashSet<(String, String, String)> = HashSet::new();
        for e in visible_edges {
            let src = if kept_set.contains(&e.src) {
                e.src
            } else {
                node_to_cluster
                    .get(&e.src)
                    .cloned()
                    .unwrap_or(e.src)
            };
            let dst = if kept_set.contains(&e.dst) {
                e.dst
            } else {
                node_to_cluster
                    .get(&e.dst)
                    .cloned()
                    .unwrap_or(e.dst)
            };
            if src == dst {
                continue;
            }
            if seen_edge_keys.insert((src.clone(), dst.clone(), e.relation.clone())) {
                remapped_edges.push(VisualiserEdge {
                    src,
                    dst,
                    ..e
                });
            }
        }

        let mut final_degrees: HashMap<String, usize> = HashMap::new();
        for e in &remapped_edges {
            *final_degrees.entry(e.src.clone()).or_insert(0) += 1;
            *final_degrees.entry(e.dst.clone()).or_insert(0) += 1;
        }
        for n in &mut nodes {
            n.visible_degree = final_degrees.get(&n.id).copied().unwrap_or(0);
        }

        Ok(VisualiserNeighborhoodResponse {
            center_id: req.center_id,
            nodes,
            edges: remapped_edges,
            clustered: true,
            total_authorized_nodes,
            privacy_mode: privacy_mode.as_str().to_string(),
            vault_metadata,
        })
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    fn ordered_block_specs(&self) -> Vec<MemoryBlockSpec> {
        let map = self.block_specs.read();
        let preferred = [
            "active_policy",
            "account_limits",
            "customer_record",
            "past_outcomes",
            "working_notes",
        ];
        let mut out = Vec::with_capacity(map.len());
        let mut seen = HashSet::new();
        for name in preferred {
            if let Some(spec) = map.get(name) {
                out.push(spec.clone());
                seen.insert(name.to_string());
            }
        }
        let mut rest: Vec<&MemoryBlockSpec> =
            map.values().filter(|s| !seen.contains(&s.name)).collect();
        rest.sort_by(|a, b| a.name.cmp(&b.name));
        out.extend(rest.into_iter().cloned());
        out
    }

    fn resolve_input_branch_prefix(
        &self,
        tenant_id: &str,
        branch_id: Option<&str>,
        branch_prefix_hex: Option<&str>,
    ) -> Result<Option<PrefixCode>, QueryError> {
        if let Some(hex_str) = branch_prefix_hex {
            return Ok(Some(PrefixCode(hex::decode(hex_str)?)));
        }
        if let Some(bid) = branch_id {
            if let Some(skel) = self.get_taxonomy(tenant_id)? {
                if let Some(node) = skel.get(bid) {
                    return Ok(Some(node.prefix.clone()));
                }
            }
            return Err(QueryError::InvalidArgument(format!(
                "unknown taxonomy branch_id '{bid}' for tenant '{tenant_id}'"
            )));
        }
        Ok(None)
    }

    fn get_or_create_subject_key(
        &self,
        tenant_id: &str,
        subject_id: &str,
        now: i64,
    ) -> Result<SubjectKey, QueryError> {
        let master = self.tenant_master_key(tenant_id);
        if let Some(rec) = self.sql.get_active_subject_key(tenant_id, subject_id)? {
            if let Some(wrapped_bytes) = rec.wrapped_key {
                let wrapped: WrappedSubjectKey = serde_json::from_slice(&wrapped_bytes)?;
                return Ok(unwrap_subject_key(&master, subject_id, &wrapped)?);
            }
        }
        let epoch = 1u64;
        let sk = SubjectKey::generate(epoch)?;
        let wrapped = wrap_subject_key(&master, subject_id, &sk)?;
        let wrapped_bytes = serde_json::to_vec(&wrapped)?;
        self.sql.upsert_subject_key(&SubjectKeyRecord {
            tenant_id: tenant_id.to_string(),
            subject_id: subject_id.to_string(),
            key_epoch: epoch,
            wrapped_key: Some(wrapped_bytes),
            status: SubjectKeyStatus::Active,
            created_at: now,
            destroyed_at: None,
        })?;
        Ok(sk)
    }

    fn normalize_or_synthesize_lorentz(
        &self,
        explicit: Option<Vec<f32>>,
        text: &str,
        branch_prefix: Option<&PrefixCode>,
    ) -> Result<Vec<f32>, QueryError> {
        let expected_len = self.hyp_dim + 1;
        if let Some(vec) = explicit {
            if vec.len() == expected_len {
                return Ok(vec);
            }
            if vec.len() == self.hyp_dim {
                return Ok(math::poincare_to_lorentz_f32(&vec));
            }
            return Err(QueryError::InvalidArgument(format!(
                "vector length {} does not match configured hyp_dim={} (expected {} or {})",
                vec.len(),
                self.hyp_dim,
                self.hyp_dim,
                expected_len
            )));
        }

        // Deterministic unit-curvature `c = 1.0` Poincaré embedding derived from text + branch depth.
        let mut hasher = Sha256::new();
        hasher.update(b"geometer-memory-vec/1\0");
        if let Some(p) = branch_prefix {
            hasher.update(p.as_bytes());
        }
        hasher.update(b"\0");
        hasher.update(text.as_bytes());
        let digest = hasher.finalize();
        let digest_bytes = digest.as_slice();

        let depth = branch_prefix.map(PrefixCode::depth).unwrap_or(0);
        // Map taxonomy depth monotonically to Poincaré radius in `[0.20, 0.85]`.
        let target_r = (0.20 + 0.12 * (depth as f32)).min(0.85);
        let mut dir = vec![0.0f32; self.hyp_dim];
        for (i, slot) in dir.iter_mut().enumerate() {
            let b0 = digest_bytes[(i * 2) % digest_bytes.len()] as f32;
            let b1 = digest_bytes[(i * 2 + 1) % digest_bytes.len()] as f32;
            let u = ((b0 * 256.0 + b1) / 65535.0) * 2.0 - 1.0;
            *slot = u;
        }
        let norm = dir.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
        let poincare: Vec<f32> = dir.into_iter().map(|v| v / norm * target_r).collect();
        Ok(math::poincare_to_lorentz_f32(&poincare))
    }

    #[allow(clippy::too_many_arguments)]
    fn index_fact_in_memory_and_storage(
        &self,
        tenant_id: &str,
        fact_id: &str,
        entity_id: &str,
        subject_id: Option<String>,
        plane: EpistemicPlane,
        authority: AuthorityTier,
        branch_prefix_bytes: Vec<u8>,
        lexical_text: String,
        lorentz: Vec<f32>,
        euclid: Vec<f32>,
        payload_encrypted: Vec<u8>,
    ) -> Result<(), QueryError> {
        let num_id = self.next_vector_id.fetch_add(1, Ordering::Relaxed);
        let poincare = math::lorentz_to_poincare_f32(&lorentz);
        let depth = depth_from_poincare(&poincare);

        self.vector_id_to_fact
            .write()
            .insert((tenant_id.to_string(), num_id), fact_id.to_string());
        self.fact_to_vector_id
            .write()
            .insert((tenant_id.to_string(), fact_id.to_string()), num_id);
        self.fact_lorentz
            .write()
            .insert((tenant_id.to_string(), fact_id.to_string()), lorentz.clone());

        {
            let mut idx = self.index.write();
            idx.upsert_bm25_doc(Bm25Doc {
                doc_id: fact_id.to_string(),
                tenant_id: tenant_id.to_string(),
                entity_id: entity_id.to_string(),
                subject_id: subject_id.clone(),
                plane: plane.as_str().to_string(),
                authority_tier: authority.rank(),
                branch_prefix: branch_prefix_bytes.clone(),
                text: lexical_text,
            });
            idx.upsert_hot_vector(HotVectorRecord {
                id: num_id,
                external_id: fact_id.to_string(),
                tenant_id: tenant_id.to_string(),
                subject_id: subject_id.clone(),
                plane: plane.as_str().to_string(),
                branch_prefix: branch_prefix_bytes,
                lorentz: lorentz.clone(),
                euclid: euclid.clone(),
                depth,
                tombstone: false,
            });
        }

        // Persist encrypted payload + vector in tenant's isolated physical WAL (T4 isolation).
        let storage = TenantStorage::open(&self.storage_root, tenant_id)?;
        let mut wal = storage.open_wal(self.hyp_dim, self.euclid_dim)?;
        wal.append_insert(&StorageRecord {
            id: num_id,
            external_id: fact_id.to_string(),
            tenant_id: tenant_id.to_string(),
            subject_id,
            plane: plane.as_str().to_string(),
            lorentz,
            euclid,
            payload_encrypted,
            tombstone: false,
        })?;
        Ok(())
    }
}

fn extract_gtv1_ciphertext(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Object(map) if map.len() == 1 => match map.get("ciphertext") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        },
        _ => None,
    }
}

fn build_fact_lexical_text(
    entity_id: &str,
    predicate: &str,
    value: &Value,
    extra: Option<&str>,
) -> String {
    let mut parts = vec![entity_id.to_string(), predicate.to_string()];
    match value {
        Value::String(s) => parts.push(s.clone()),
        other => parts.push(other.to_string()),
    }
    if let Some(e) = extra {
        parts.push(e.to_string());
    }
    parts.join(" ")
}

fn guard_code_as_str(code: GuardCode) -> &'static str {
    match code {
        GuardCode::Allowed => "allowed",
        GuardCode::AuthorityInsufficient => "authority_insufficient",
        GuardCode::NamespaceWriteForbidden => "namespace_write_forbidden",
        GuardCode::TaxonomyMutationQuarantined => "taxonomy_mutation_quarantined",
        GuardCode::ContradictionQuarantined => "contradiction_quarantined",
        GuardCode::InjectionPatternRefused => "injection_pattern_refused",
        GuardCode::SecretRefused => "secret_refused",
        GuardCode::ProvenanceIncomplete => "provenance_incomplete",
        GuardCode::BlockReadOnly => "block_read_only",
        GuardCode::BranchAccessDenied => "branch_access_denied",
        GuardCode::SubjectScopeDenied => "subject_scope_denied",
        GuardCode::SensitivityDenied => "sensitivity_denied",
        GuardCode::ExpiredOrSuperseded => "expired_or_superseded",
        GuardCode::ErasedSubject => "erased_subject",
        GuardCode::VaultCiphertextRequired => "vault_ciphertext_required",
        GuardCode::PrivacyModeImmutable => "privacy_mode_immutable",
        GuardCode::SealedAttestationFailed => "sealed_attestation_failed",
    }
}

fn principal_grant_from_rows(
    tenant_id: &str,
    principal_id: &str,
    initial_roles: Vec<Role>,
    rows: &[StoredAclGrant],
    explicit_subject_scope: Option<String>,
) -> Result<PrincipalGrant, QueryError> {
    let mut role_set: BTreeSet<Role> = initial_roles.into_iter().collect();
    let mut branch_grants: Vec<BranchGrant> = Vec::with_capacity(rows.len());
    let mut plane_set: BTreeSet<EpistemicPlane> = BTreeSet::new();
    let mut block_set: BTreeSet<String> = BTreeSet::new();
    let mut max_sensitivity = Sensitivity::Public;
    let mut stored_scope: Option<String> = None;

    for row in rows {
        branch_grants.push(row.to_branch_grant()?);
        for &r in &row.roles {
            role_set.insert(r);
        }
        if row.effect == GrantEffect::Allow {
            for &p in &row.allowed_planes {
                plane_set.insert(p);
            }
            for b in &row.allowed_blocks {
                block_set.insert(b.clone());
            }
            if row.max_sensitivity > max_sensitivity {
                max_sensitivity = row.max_sensitivity;
            }
        }
        if stored_scope.is_none() && row.subject_scope.is_some() {
            stored_scope = row.subject_scope.clone();
        }
    }

    Ok(PrincipalGrant {
        principal_id: principal_id.to_string(),
        tenant_id: tenant_id.to_string(),
        roles: role_set.into_iter().collect(),
        branch_grants,
        allowed_planes: plane_set.into_iter().collect(),
        allowed_blocks: block_set.into_iter().collect(),
        max_sensitivity,
        subject_scope: explicit_subject_scope.or(stored_scope),
    })
}
