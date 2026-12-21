// Purpose: Unified 4-Stage Retrieval Planner (ADR 0005 & ADR 0006) combining ported geometric
//          tier/adaptive-ef planning with Stage 1 pre-restriction (Tenant/ACL/ETC/Bitemporal/
//          ErasedSubjects), Stage 2 hybrid BM25 + Lorentz vector seed recognition, Stage 3
//          subgraph-fenced Rust PPR, and Stage 4 ReadGuard + MemoryBlocks + signed ContextReceipt.
// Architectural layer: crates/memory-query (unified query planning and 4-stage retrieval pipeline).
// Provenance: Ported from `semantic/query/crates/geometer-query/src/planner.rs` and upgraded for
//             ADR 0003, ADR 0004, ADR 0005, and ADR 0006 on 2026-12-07.
// Modifications: Preserved `Tier`, `BandSource`, `RadiusCalibrator`, `AdaptiveEf`, `QueryPlan`,
//                and `Planner`; added unified 4-stage `execute_recall` and `execute_get_memory_blocks`
//                with strict T2 zero-bridge-leakage CSR fencing and Ed25519 `ContextReceipt` signing.

//! Unified 4-stage retrieval planner and Guarded Memory Block renderer.
//!
//! ## 4-Stage Pipeline (ADR 0005 & ADR 0006)
//! 1. **Stage 1 — Pre-restriction:** Tenant isolation + `evaluate_acl` + ETC `within_branch` /
//!    `max_depth_delta` + bitemporal `is_visible(as_of, recorded_as_of)` + `ErasedSubjects`
//!    tombstone mask + epistemic `planes` & `min_authority`.
//! 2. **Stage 2 — Seed recognition:** Hybrid Okapi BM25 (`memory-index::bm25`) + Lorentz/product
//!    vector similarity (`memory-index::serve`) + hub-damped `recognition_filter_seeds`.
//! 3. **Stage 3 — Subgraph-fenced Rust PPR:** Builds `CsrGraph::from_fenced_edges` strictly over
//!    active eligible nodes and edges (zero unauthorized, expired, or erased edges enter the CSR
//!    matrix — T2 zero bridge leakage!) and runs deterministic `memory_core::ppr::run_ppr`.
//! 4. **Stage 4 — ReadGuard + Decryption + Signed `ContextReceipt`:** Partitions verified hits vs.
//!    `unverified_proposals`, decrypts subject-encrypted values only for authorized live facts,
//!    computes `memory_snapshot_id`, chains to `audit_chain`, signs `ContextReceipt` (`Ed25519`),
//!    and persists the receipt to `audit_chain`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use ed25519_dalek::SigningKey;
use geometerdb_query::planner::{compute_scoped_branch_ranges, resolve_effective_subject_scope};
pub use geometerdb_query::planner::{
    build_active_entity_alias_fst, link_query_entities_via_alias_fst,
};
use memory_core::acl::{evaluate_acl_ref, AclTargetRef, Operation, PrincipalContext, Sensitivity};
use memory_core::authority::AuthorityTier;
use memory_core::bitemporal::{is_visible, TemporalQuery, INFINITY_TS};
use memory_core::epistemic::{
    estimate_tokens, EpistemicPlane, MemoryBlockEntry, MemoryBlockSpec, RenderedMemoryBlock,
};
use memory_core::guard::{
    filter_read_candidate_ref, ReadCandidateRef, ReadDisposition, ReadGuardRequest,
};
use memory_core::jcs::to_jcs_bytes;
use memory_core::ppr::{recognition_filter_seeds, run_ppr, CsrGraph, PprConfig, PprResult};
use memory_core::privacy::{PrivacyError, PrivacyMode, TRUST_VAULT_RECEIPT_NOTE};
use memory_core::receipt::{
    sign_context_receipt, ContextReceipt, ContextReceiptPayload, ReceiptError, ReceiptFactEntry,
    ATTEST_SCHEMA_VERSION, KIND_CONTEXT_RECEIPT,
};
use memory_core::snapshot::compute_memory_snapshot_id;
use memory_core::taxonomy::{PrefixCode, TaxonomyError, TaxonomySkeleton};
use memory_index::{tokenize, MultiTenantIndex};
use memory_storage::crypto::{
    open_payload, unwrap_subject_key, CryptoError, EnvelopeAad, SubjectCiphertext,
    WrappedSubjectKey,
};
use memory_storage::error::StorageError;
use memory_storage::lorentz::depth_from_poincare;
use memory_storage::math;
use memory_storage::operators::radius_from_depth;
use memory_store_sql::{
    MemorySqlStore, ScopedFactQuery, SqliteStore, StoreError, StoredEntity, StoredFact,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

use crate::explain::{explain_pair, GeometricExplanation};
use crate::restrict::{build_restriction, query_sector};

// ---------------------------------------------------------------------------
// Unified query / engine error type
// ---------------------------------------------------------------------------

/// Typed error returned by `memory-query` planner and engine operations.
#[derive(Debug, Error)]
pub enum QueryError {
    #[error("SQL store error: {0}")]
    Sql(#[from] StoreError),
    #[error("storage error: {0}")]
    Storage(#[from] StorageError),
    #[error("crypto error: {0}")]
    Crypto(#[from] CryptoError),
    #[error("taxonomy error: {0}")]
    Taxonomy(#[from] TaxonomyError),
    #[error("receipt error: {0}")]
    Receipt(#[from] ReceiptError),
    #[error("access denied ({reason_code}): {explanation}")]
    AclDenied {
        reason_code: String,
        explanation: String,
    },
    #[error("missing required evidence: {0}")]
    MissingRequiredEvidence(String),
    #[error("forbidden: {0}")]
    Forbidden(String),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("erasure incomplete: {0}")]
    ErasureIncomplete(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("privacy mode is immutable: {0}")]
    PrivacyModeImmutable(String),
    #[error("privacy error: {0}")]
    Privacy(#[from] PrivacyError),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("hex decode error: {0}")]
    Hex(#[from] hex::FromHexError),
}

// ---------------------------------------------------------------------------
// Ported geometric query planner (`semantic/query/.../planner.rs`)
// ---------------------------------------------------------------------------

/// Specificity tier of a query, by (calibrated) Poincaré radius.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    /// Broad/general query — center-side, upper RLNG layers.
    Broad,
    /// Mid-specificity — standard kNN.
    Mid,
    /// Specific/leaf query — boundary-side, lower RLNG layers.
    Precise,
}

/// Source of the tier radius thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BandSource {
    /// Default priors: `broad < 0.35 < mid < 0.70 < precise`.
    Spec,
    /// Percentile-derived thresholds from a corpus radial distribution.
    Histogram { broad_hi: f32, precise_lo: f32 },
}

impl BandSource {
    fn thresholds(&self) -> (f32, f32) {
        match *self {
            BandSource::Spec => (0.35, 0.70),
            BandSource::Histogram {
                broad_hi,
                precise_lo,
            } => (broad_hi, precise_lo),
        }
    }

    /// Classify a (calibrated) Poincaré radius into a specificity [`Tier`].
    pub fn classify(&self, radius: f32) -> Tier {
        let (broad_hi, precise_lo) = self.thresholds();
        if radius < broad_hi {
            Tier::Broad
        } else if radius < precise_lo {
            Tier::Mid
        } else {
            Tier::Precise
        }
    }
}

/// Corrects a raw query radius toward calibrated semantic depth.
pub trait RadiusCalibrator: Send + Sync {
    fn correct(&self, raw_radius: f32) -> f32;
}

/// Default no-op radius calibrator.
pub struct IdentityCalibrator;

impl RadiusCalibrator for IdentityCalibrator {
    fn correct(&self, raw_radius: f32) -> f32 {
        raw_radius
    }
}

/// Density-scaled traversal breadth: hyperbolic volume expands exponentially toward the boundary,
/// so high-radius queries receive a capped multiplier on `ef`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveEf {
    pub base: usize,
    pub cap: f32,
}

impl Default for AdaptiveEf {
    fn default() -> Self {
        Self {
            base: 100,
            cap: 4.0,
        }
    }
}

impl AdaptiveEf {
    pub fn ef(&self, radius: f32) -> usize {
        let r = radius.clamp(0.0, 0.999);
        let density = (1.0 / (1.0 - r * r)).min(self.cap);
        (self.base as f32 * density) as usize
    }
}

/// Selected geometric plan for standard or specificity-biased vector queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QueryPlan {
    Standard {
        ef: usize,
    },
    /// Specificity-biased plan targeting a Poincaré radial band and RLNG layer range.
    RadialBiased {
        ef: usize,
        tier: Tier,
        radius_target: (f32, f32),
        layer_range: (u8, u8),
    },
}

impl QueryPlan {
    pub fn ef(&self) -> usize {
        match self {
            QueryPlan::Standard { ef } => *ef,
            QueryPlan::RadialBiased { ef, .. } => *ef,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            QueryPlan::Standard { .. } => "Standard",
            QueryPlan::RadialBiased { .. } => "RadialBiased",
        }
    }

    /// Optional Poincaré radial band associated with this plan.
    pub fn radial_band(&self) -> Option<(f32, f32)> {
        match self {
            QueryPlan::Standard { .. } => None,
            QueryPlan::RadialBiased { radius_target, .. } => Some(*radius_target),
        }
    }
}

/// Geometric query planner combining adaptive `ef`, radial tier bands, and a radius calibrator.
pub struct Planner {
    pub ef: AdaptiveEf,
    pub bands: BandSource,
    pub calibrator: Box<dyn RadiusCalibrator>,
}

impl Planner {
    /// Default planner using fixed spec priors (`0.35 / 0.70`) and [`IdentityCalibrator`].
    pub fn spec_default() -> Self {
        Self {
            ef: AdaptiveEf::default(),
            bands: BandSource::Spec,
            calibrator: Box::new(IdentityCalibrator),
        }
    }

    /// Planner with histogram-derived tier cutoffs.
    pub fn with_histogram_thresholds(broad_hi: f32, precise_lo: f32) -> Self {
        Self {
            ef: AdaptiveEf::default(),
            bands: BandSource::Histogram {
                broad_hi,
                precise_lo,
            },
            calibrator: Box::new(IdentityCalibrator),
        }
    }

    /// Select a [`QueryPlan`] from a raw Poincaré query radius.
    pub fn select_standard(&self, raw_radius: f32) -> QueryPlan {
        let radius = self.calibrator.correct(raw_radius);
        let ef = self.ef.ef(radius);
        match self.bands.classify(radius) {
            Tier::Broad => QueryPlan::RadialBiased {
                ef,
                tier: Tier::Broad,
                radius_target: (0.0, 0.70),
                layer_range: (2, 3),
            },
            Tier::Mid => QueryPlan::Standard { ef },
            Tier::Precise => QueryPlan::RadialBiased {
                ef,
                tier: Tier::Precise,
                radius_target: (0.65, 0.999),
                layer_range: (0, 1),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// 4-Stage Recall & Guarded Memory Blocks Request / Response Types
// ---------------------------------------------------------------------------

/// Unified 4-stage recall query parameters (ADR 0003, ADR 0004, ADR 0005, ADR 0006).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallRequest {
    #[serde(default)]
    pub query_text: String,
    #[serde(default)]
    pub query_vector: Option<Vec<f32>>,
    #[serde(default)]
    pub query_euclid: Option<Vec<f32>>,
    pub as_of: i64,
    #[serde(default)]
    pub recorded_as_of: Option<i64>,
    #[serde(default)]
    pub branch_id: Option<String>,
    #[serde(default)]
    pub branch_prefix_hex: Option<String>,
    #[serde(default)]
    pub max_depth_delta: Option<usize>,
    #[serde(default = "default_recall_planes")]
    pub planes: Vec<EpistemicPlane>,
    #[serde(default = "default_min_authority")]
    pub min_authority: AuthorityTier,
    #[serde(default)]
    pub include_unverified_proposals: bool,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub ppr_config: Option<PprConfig>,
    #[serde(default = "default_true")]
    pub enable_ppr: bool,
    #[serde(default)]
    pub radial_band: Option<(f32, f32)>,
    #[serde(default)]
    pub angular_max_angle: Option<f32>,
    #[serde(default)]
    pub subject_id: Option<String>,
    #[serde(default)]
    pub seed_entity_ids: Vec<String>,
}

fn default_recall_planes() -> Vec<EpistemicPlane> {
    vec![
        EpistemicPlane::World,
        EpistemicPlane::Experience,
        EpistemicPlane::Observation,
    ]
}

fn default_min_authority() -> AuthorityTier {
    AuthorityTier::HumanApproved
}

fn default_top_k() -> usize {
    20
}

fn default_true() -> bool {
    true
}

impl RecallRequest {
    /// Construct a standard action-grade recall request at `as_of` (`min_authority = HumanApproved`).
    pub fn action_grade(query_text: impl Into<String>, as_of: i64) -> Self {
        Self {
            query_text: query_text.into(),
            query_vector: None,
            query_euclid: None,
            as_of,
            recorded_as_of: None,
            branch_id: None,
            branch_prefix_hex: None,
            max_depth_delta: None,
            planes: default_recall_planes(),
            min_authority: AuthorityTier::HumanApproved,
            include_unverified_proposals: false,
            top_k: default_top_k(),
            ppr_config: None,
            enable_ppr: true,
            radial_band: None,
            angular_max_angle: None,
            subject_id: None,
            seed_entity_ids: Vec::new(),
        }
    }
}

/// Single retrieved and decrypted fact hit with hybrid scoring, PPR lineage, and optional
/// hyperbolic geometric explanation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallHit {
    pub fact_id: String,
    pub entity_id: String,
    pub predicate: String,
    pub value: Value,
    pub plane: EpistemicPlane,
    pub authority_tier: AuthorityTier,
    pub sensitivity: Sensitivity,
    pub subject_id: Option<String>,
    pub branch_prefix_hex: Option<String>,
    pub valid_from: i64,
    pub valid_to: i64,
    pub recorded_at: i64,
    pub superseded_at: i64,
    pub fact_digest: String,
    pub episode_sha256: Option<String>,
    pub score: f64,
    pub bm25_score: f64,
    pub vector_score: f64,
    pub ppr_score: f64,
    pub ppr_hop_path: Vec<String>,
    pub explanation: Option<GeometricExplanation>,
}

/// Complete output of the 4-stage recall pipeline, strictly segregating verified facts from
/// `unverified_proposals` and carrying an Ed25519-signed [`ContextReceipt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallResponse {
    pub facts: Vec<RecallHit>,
    pub unverified_proposals: Vec<RecallHit>,
    pub ppr_iterations: usize,
    pub ppr_converged: bool,
    pub query_plan: String,
    pub receipt: ContextReceipt,
}

/// Request to render token-budgeted Guarded Memory Blocks (`ReadOnly` + `AgentOpinionOnly`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlocksRequest {
    /// Names of blocks to render; empty means all blocks allowed for the caller.
    #[serde(default)]
    pub block_names: Vec<String>,
    #[serde(default)]
    pub query_text: Option<String>,
    pub as_of: i64,
    #[serde(default)]
    pub recorded_as_of: Option<i64>,
    #[serde(default)]
    pub branch_id: Option<String>,
    #[serde(default)]
    pub subject_id: Option<String>,
    #[serde(default)]
    pub entity_id: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
}

/// Rendered Guarded Memory Blocks paired with an Ed25519-signed [`ContextReceipt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlocksResponse {
    pub blocks: Vec<RenderedMemoryBlock>,
    pub receipt: ContextReceipt,
}

// ---------------------------------------------------------------------------
// Internal Pipeline Execution Context
// ---------------------------------------------------------------------------

pub(crate) struct RecallContext<'a> {
    pub sql: &'a SqliteStore,
    pub index: &'a MultiTenantIndex,
    pub signing_key: &'a SigningKey,
    pub audit_lock: &'a Mutex<()>,
    pub tenant_master_key: [u8; 32],
    pub vector_id_to_fact: &'a HashMap<(String, u64), String>,
    pub fact_to_vector_id: &'a HashMap<(String, String), u64>,
    pub fact_lorentz: &'a HashMap<(String, String), Vec<f32>>,
    pub block_specs: &'a [MemoryBlockSpec],
    pub aperture_k: f32,
    pub privacy_mode: PrivacyMode,
    pub sealed_attestation_digest: Option<String>,
}

/// Decrypt a `StoredFact`'s value using the tenant's active `SubjectKey` if encrypted, or return
/// its `value_json` directly if non-subject-scoped. Fails closed (`None`) if the key was shredded.
pub(crate) fn decrypt_stored_fact(
    sql: &SqliteStore,
    tenant_master_key: &[u8; 32],
    fact: &StoredFact,
) -> Option<Value> {
    if fact.erased {
        return None;
    }
    if let (Some(ref cipher_bytes), Some(ref subject_id)) = (&fact.value_cipher, &fact.subject_id) {
        let key_rec = sql
            .get_active_subject_key(&fact.tenant_id, subject_id)
            .ok()??;
        let wrapped_bytes = key_rec.wrapped_key?;
        let wrapped: WrappedSubjectKey = serde_json::from_slice(&wrapped_bytes).ok()?;
        let subject_key = unwrap_subject_key(tenant_master_key, subject_id, &wrapped).ok()?;
        let sealed = SubjectCiphertext::from_bytes(cipher_bytes).ok()?;
        let aad = EnvelopeAad {
            tenant_id: fact.tenant_id.clone(),
            subject_id: subject_id.clone(),
            record_id: fact.fact_id.clone(),
            plane: fact.plane.as_str().to_string(),
        };
        let plaintext = open_payload(&subject_key, &aad, &sealed).ok()?;
        serde_json::from_slice(&plaintext).ok()
    } else {
        fact.value_json.clone()
    }
}

pub(crate) fn decode_prefix_opt(hex_opt: Option<&str>) -> Option<PrefixCode> {
    hex_opt
        .and_then(|h| hex::decode(h).ok())
        .map(PrefixCode)
}

fn branch_matches(
    branch_filter: Option<&(PrefixCode, usize)>,
    max_depth_delta: Option<usize>,
    cand_prefix: Option<&PrefixCode>,
) -> bool {
    let Some((req_prefix, req_depth)) = branch_filter else {
        return true;
    };
    let root = PrefixCode::root();
    let cand = cand_prefix.unwrap_or(&root);
    if !req_prefix.is_ancestor_of(cand) {
        return false;
    }
    if let Some(delta) = max_depth_delta {
        if cand.depth().saturating_sub(*req_depth) > delta {
            return false;
        }
    }
    true
}

pub(crate) fn load_taxonomy_skeleton(sql: &SqliteStore, tenant_id: &str) -> Result<Option<TaxonomySkeleton>, QueryError> {
    let Some(stored) = sql.get_latest_taxonomy(tenant_id)? else {
        return Ok(None);
    };
    let skel: TaxonomySkeleton = serde_json::from_str(&stored.skeleton_json)?;
    Ok(Some(skel))
}

pub(crate) fn collect_erased_subjects(
    sql: &SqliteStore,
    index: &MultiTenantIndex,
    tenant_id: &str,
) -> Result<BTreeSet<String>, QueryError> {
    let mut set: BTreeSet<String> = index
        .erased()
        .erased_for_tenant(tenant_id)
        .into_iter()
        .collect();
    for s in sql.list_destroyed_subjects(tenant_id)? {
        set.insert(s);
    }
    Ok(set)
}

pub(crate) fn compute_query_digest(val: &Value) -> String {
    let jcs = to_jcs_bytes(val).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(b"geometer-memory-query/1\0");
    hasher.update(&jcs);
    hex::encode(hasher.finalize().as_slice())
}

pub(crate) fn to_receipt_entry(hit: &RecallHit) -> ReceiptFactEntry {
    ReceiptFactEntry {
        fact_id: hit.fact_id.clone(),
        fact_digest: hit.fact_digest.clone(),
        plane: hit.plane.as_str().to_string(),
        authority_tier: hit.authority_tier.rank(),
        valid_from: hit.valid_from,
        valid_to: hit.valid_to,
        episode_sha256s: hit.episode_sha256.iter().cloned().collect(),
        ppr_hop_path: hit.ppr_hop_path.clone(),
    }
}

/// Execute the unified 4-stage retrieval pipeline (Stage 1 Pre-restriction -> Stage 2 Seed
/// Recognition -> Stage 3 Subgraph-Fenced CSR PPR -> Stage 4 ReadGuard + Signed `ContextReceipt`).
pub(crate) fn execute_recall(
    ctx: &RecallContext<'_>,
    principal: &PrincipalContext,
    req: &RecallRequest,
) -> Result<RecallResponse, QueryError> {
    let tenant_id = principal.effective.tenant_id.clone();
    let query_time = TemporalQuery {
        as_of: req.as_of,
        recorded_as_of: req.recorded_as_of,
    };
    let requested_planes = if req.planes.is_empty() {
        default_recall_planes()
    } else {
        req.planes.clone()
    };

    // -----------------------------------------------------------------------
    // Stage 1: Pre-restriction (Tenant, ErasedSubjects, Taxonomy ETC branch,
    //          Bitemporal window, ACL, Epistemic planes & min_authority)
    // -----------------------------------------------------------------------
    let erased_subjects = collect_erased_subjects(ctx.sql, ctx.index, &tenant_id)?;
    let skeleton = load_taxonomy_skeleton(ctx.sql, &tenant_id)?;
    let taxonomy_snapshot_id = skeleton
        .as_ref()
        .map(|s| s.taxonomy_snapshot_id.clone())
        .unwrap_or_else(|| "0".repeat(64));

    let mut fail_closed = false;
    let branch_filter: Option<(PrefixCode, usize)> = if let Some(ref bid) = req.branch_id {
        match skeleton.as_ref().and_then(|s| s.get(bid)) {
            Some(node) => Some((node.prefix.clone(), node.depth)),
            None => {
                fail_closed = true;
                None
            }
        }
    } else if let Some(ref hex_str) = req.branch_prefix_hex {
        let bytes = hex::decode(hex_str)?;
        let code = PrefixCode(bytes);
        let depth = code.depth();
        Some((code, depth))
    } else {
        None
    };

    // Phase 1 Scoped-Read Storage (GeometerDB ADR 0002):
    // Delegate subject-scope intersection and ReadFact branch-range scoping directly to
    // `geometerdb-query::planner` so conflict/role/branch security invariants never drift.
    let scoped_subject = match resolve_effective_subject_scope(principal, req.subject_id.as_deref())
    {
        Ok(s) => s,
        Err(()) => {
            fail_closed = true;
            None
        }
    };
    let include_global_policies = req.subject_id.is_none();

    let branch_scope = if fail_closed {
        None
    } else {
        compute_scoped_branch_ranges(principal, branch_filter.as_ref())
    };

    let all_tenant_visible_facts =
        if let Some((branch_prefix_ranges, include_unbranched)) = branch_scope {
            ctx.sql.query_facts_scoped(
                &tenant_id,
                &ScopedFactQuery {
                    as_of: req.as_of,
                    recorded_as_of: req.recorded_as_of,
                    subject_id: scoped_subject,
                    include_global_policies,
                    branch_prefix_ranges,
                    include_unbranched,
                    entity_ids: None,
                    include_erased: false,
                },
            )?
        } else {
            fail_closed = true;
            Vec::new()
        };

    let memory_snapshot_id = match req.recorded_as_of {
        None => match ctx.sql.get_current_snapshot(&tenant_id)? {
            Some(snap) => snap.incremental_root,
            None => compute_memory_snapshot_id(&taxonomy_snapshot_id, &[]),
        },
        Some(rec_at) => match ctx.sql.get_snapshot_as_of(&tenant_id, rec_at)? {
            Some(snap) => snap.incremental_root,
            None => {
                let active_snapshot_digests: Vec<String> = all_tenant_visible_facts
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

    let read_guard_req = ReadGuardRequest {
        principal: principal.clone(),
        query_time,
        allowed_planes: requested_planes.clone(),
        min_authority: req.min_authority,
        include_unverified_proposals: req.include_unverified_proposals,
        erased_subjects: erased_subjects.clone(),
    };

    let mut verified_facts: BTreeMap<String, StoredFact> = BTreeMap::new();
    let mut unverified_facts: BTreeMap<String, StoredFact> = BTreeMap::new();
    // Track entities that have facts which were EXCLUDED by ACL/branch/erasure so an
    // unregistered entity residing exclusively in an unauthorized branch is strictly masked out!
    let mut entities_with_excluded_facts: HashSet<String> = HashSet::new();
    let mut entities_with_eligible_facts: HashSet<String> = HashSet::new();

    if !fail_closed {
        for fact in &all_tenant_visible_facts {
            if let Some(ref filter_sub) = req.subject_id {
                if fact.subject_id.as_deref() != Some(filter_sub.as_str()) {
                    continue;
                }
            }

            let cand_prefix = decode_prefix_opt(fact.branch_prefix_hex.as_deref());
            if !branch_matches(branch_filter.as_ref(), req.max_depth_delta, cand_prefix.as_ref()) {
                entities_with_excluded_facts.insert(fact.entity_id.clone());
                continue;
            }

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

            match filter_read_candidate_ref(&read_guard_req, &cand) {
                ReadDisposition::AllowVerified => {
                    entities_with_eligible_facts.insert(fact.entity_id.clone());
                    verified_facts.insert(fact.fact_id.clone(), fact.clone());
                }
                ReadDisposition::AllowUnverifiedProposal => {
                    entities_with_eligible_facts.insert(fact.entity_id.clone());
                    unverified_facts.insert(fact.fact_id.clone(), fact.clone());
                }
                ReadDisposition::Exclude { .. } => {
                    entities_with_excluded_facts.insert(fact.entity_id.clone());
                }
            }
        }
    }

    let mut eligible_fact_ids: HashSet<String> =
        HashSet::with_capacity(verified_facts.len() + unverified_facts.len());
    for fid in verified_facts.keys().chain(unverified_facts.keys()) {
        eligible_fact_ids.insert(fid.clone());
    }

    let mut eligible_numeric_ids: HashSet<u64> = HashSet::with_capacity(eligible_fact_ids.len());
    for fid in &eligible_fact_ids {
        if let Some(&num_id) = ctx.fact_to_vector_id.get(&(tenant_id.clone(), fid.clone())) {
            eligible_numeric_ids.insert(num_id);
        }
    }

    // Bounded seed-to-k-hop entity & edge expansion (GeometerDB ADR 0002 — zero full-tenant scans!).
    let mut seed_entities: BTreeSet<String> = BTreeSet::new();
    for eid in &entities_with_eligible_facts {
        seed_entities.insert(eid.clone());
    }
    for eid in &req.seed_entity_ids {
        seed_entities.insert(eid.clone());
    }
    let mut raw_edges = Vec::new();
    let mut seen_edge_ids: HashSet<String> = HashSet::new();
    let mut frontier: Vec<String> = seed_entities.iter().cloned().collect();
    let mut expanded: HashSet<String> = seed_entities.iter().cloned().collect();
    if !fail_closed && !frontier.is_empty() {
        for _hop in 0..2usize {
            let hop_edges = ctx.sql.list_edges_for_entities(
                &tenant_id,
                &frontier,
                req.as_of,
                req.recorded_as_of,
            )?;
            let mut next_frontier = Vec::new();
            for edge in hop_edges {
                if seen_edge_ids.insert(edge.edge_id.clone()) {
                    if expanded.insert(edge.src_entity_id.clone()) {
                        next_frontier.push(edge.src_entity_id.clone());
                    }
                    if expanded.insert(edge.dst_entity_id.clone()) {
                        next_frontier.push(edge.dst_entity_id.clone());
                    }
                    raw_edges.push(edge);
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }
    }

    let needed_entity_ids: Vec<String> = expanded.into_iter().collect();
    let entities_list = if fail_closed || needed_entity_ids.is_empty() {
        Vec::new()
    } else {
        ctx.sql.get_entities_by_ids(&tenant_id, &needed_entity_ids)?
    };
    let entities_by_id: HashMap<String, StoredEntity> = entities_list
        .into_iter()
        .map(|e| (e.entity_id.clone(), e))
        .collect();

    let probe_plane = requested_planes
        .iter()
        .copied()
        .find(|p| principal.effective.allowed_planes.contains(p))
        .unwrap_or(EpistemicPlane::World);

    let is_entity_active = |entity_id: &str| -> bool {
        if fail_closed {
            return false;
        }
        if let Some(ent) = entities_by_id.get(entity_id) {
            let ent_prefix = decode_prefix_opt(ent.branch_prefix_hex.as_deref());
            if !branch_matches(branch_filter.as_ref(), req.max_depth_delta, ent_prefix.as_ref()) {
                return false;
            }
            let dec = evaluate_acl_ref(
                principal,
                &AclTargetRef {
                    tenant_id: &tenant_id,
                    branch_prefix: ent_prefix.as_ref(),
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
        if entities_with_eligible_facts.contains(entity_id) {
            return true;
        }
        if entities_with_excluded_facts.contains(entity_id) {
            return false;
        }
        true
    };

    let mut fenced_edge_triples: Vec<(String, String, f64)> = Vec::new();
    let mut active_entity_set: BTreeSet<String> = BTreeSet::new();

    for eid in &entities_with_eligible_facts {
        if is_entity_active(eid) {
            active_entity_set.insert(eid.clone());
        }
    }
    for eid in &req.seed_entity_ids {
        if is_entity_active(eid) {
            active_entity_set.insert(eid.clone());
        }
    }

    for edge in &raw_edges {
        if edge.erased {
            continue;
        }
        if edge
            .subject_id
            .as_deref()
            .is_some_and(|s| erased_subjects.contains(s))
        {
            continue;
        }
        if !is_visible(&edge.bitemporal_window(), &query_time) {
            continue;
        }
        let edge_prefix = decode_prefix_opt(edge.branch_prefix_hex.as_deref());
        if !branch_matches(branch_filter.as_ref(), req.max_depth_delta, edge_prefix.as_ref()) {
            continue;
        }
        let edge_cand = ReadCandidateRef {
            fact_id: &edge.edge_id,
            tenant_id: &edge.tenant_id,
            plane: edge.plane,
            authority: edge.authority_tier,
            branch_prefix: edge_prefix.as_ref(),
            sensitivity: edge.sensitivity,
            subject_id: edge.subject_id.as_deref(),
            window: edge.bitemporal_window(),
        };
        if matches!(
            filter_read_candidate_ref(&read_guard_req, &edge_cand),
            ReadDisposition::Exclude { .. }
        ) {
            continue;
        }
        if !is_entity_active(&edge.src_entity_id) || !is_entity_active(&edge.dst_entity_id) {
            continue;
        }
        active_entity_set.insert(edge.src_entity_id.clone());
        active_entity_set.insert(edge.dst_entity_id.clone());
        fenced_edge_triples.push((
            edge.src_entity_id.clone(),
            edge.dst_entity_id.clone(),
            edge.weight.max(1e-6),
        ));
    }

    // Build CSR graph STRICTLY over active authorized nodes and edges (T2 zero bridge leakage).
    let node_ids: Vec<String> = active_entity_set.into_iter().collect();
    let entity_to_idx: HashMap<String, usize> = node_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.clone(), i))
        .collect();
    let active_mask = vec![true; node_ids.len()];
    let mut csr_edges: Vec<(usize, usize, f64)> = Vec::with_capacity(fenced_edge_triples.len() * 2);
    for (src, dst, w) in &fenced_edge_triples {
        if let (Some(&u), Some(&v)) = (entity_to_idx.get(src), entity_to_idx.get(dst)) {
            csr_edges.push((u, v, *w));
            // Damped reverse associative transition keeps multi-hop discovery bidirectional
            // while preferring forward causal/lineage order.
            csr_edges.push((v, u, *w * 0.5));
        }
    }
    // Build Stage-1-fenced entity AliasFst strictly over active authorized entities (T2).
    let fst_entity_boosts: Vec<(String, f64)> =
        if !req.query_text.trim().is_empty() && !node_ids.is_empty() {
            let alias_fst = build_active_entity_alias_fst(&node_ids, &entities_by_id);
            link_query_entities_via_alias_fst(&alias_fst, &req.query_text)
                .into_iter()
                .filter_map(|(idx, boost)| node_ids.get(idx).map(|eid| (eid.clone(), boost)))
                .collect()
        } else {
            Vec::new()
        };

    let csr_graph = CsrGraph::from_fenced_edges(node_ids, &csr_edges, &active_mask);

    // -----------------------------------------------------------------------
    // Stage 2: Seed recognition (Hybrid BM25 + AliasFst Entity Linking + Vector + Hub Damping)
    // -----------------------------------------------------------------------
    let seed_k = (req.top_k * 4).max(32);
    let mut bm25_scores: HashMap<String, f64> = HashMap::new();
    let mut vector_scores: HashMap<String, f64> = HashMap::new();
    let mut explanations: HashMap<String, GeometricExplanation> = HashMap::new();
    let mut raw_entity_seeds: BTreeMap<String, f64> = BTreeMap::new();

    if !req.query_text.trim().is_empty() && !eligible_fact_ids.is_empty() {
        let bm25_hits = ctx.index.query_bm25_filtered(
            &tenant_id,
            &req.query_text,
            seed_k,
            |meta| eligible_fact_ids.contains(&meta.doc_id),
        );
        for hit in bm25_hits {
            bm25_scores.insert(hit.doc_id, hit.score);
            *raw_entity_seeds.entry(hit.entity_id).or_insert(0.0) += hit.score;
        }
    }

    // Direct entity ID / canonical name / alias recognition for Stage-1-active entities:
    // 1. Stage-1-fenced AliasFst exact (1.5) and unambiguous edit-distance-1 (1.25) linking.
    // 2. Exact substring fallback for long multi-word names or shared exact aliases.
    if !req.query_text.trim().is_empty() && !entity_to_idx.is_empty() {
        let mut lexical_entity_boosts: BTreeMap<String, f64> = BTreeMap::new();
        for (eid, boost) in &fst_entity_boosts {
            lexical_entity_boosts
                .entry(eid.clone())
                .and_modify(|s| *s = s.max(*boost))
                .or_insert(*boost);
        }

        let q_tokens: HashSet<String> = tokenize(&req.query_text).into_iter().collect();
        let q_lower = req.query_text.to_ascii_lowercase();
        for eid in entity_to_idx.keys() {
            if lexical_entity_boosts.get(eid).copied().unwrap_or(0.0) >= 1.5 {
                continue;
            }
            let eid_lower = eid.to_ascii_lowercase();
            let mut matched = q_lower.contains(&eid_lower) || q_tokens.contains(&eid_lower);
            if !matched {
                if let Some(ent) = entities_by_id.get(eid) {
                    if q_lower.contains(&ent.canonical_name.to_ascii_lowercase())
                        || ent
                            .aliases
                            .iter()
                            .any(|a| q_lower.contains(&a.to_ascii_lowercase()))
                    {
                        matched = true;
                    }
                }
            }
            if matched {
                lexical_entity_boosts
                    .entry(eid.clone())
                    .and_modify(|s| *s = s.max(1.5))
                    .or_insert(1.5);
            }
        }

        for (eid, boost) in lexical_entity_boosts {
            *raw_entity_seeds.entry(eid).or_insert(0.0) += boost;
        }
    }

    let mut query_plan_label = "LexicalPpr".to_string();
    if let Some(ref q_vec) = req.query_vector {
        if q_vec.len() >= 2 && !eligible_numeric_ids.is_empty() {
            let q_poincare = math::lorentz_to_poincare_f32(q_vec);
            let q_radius = radius_from_depth(depth_from_poincare(&q_poincare));
            let planner = Planner::spec_default();
            let plan = planner.select_standard(q_radius);
            query_plan_label = plan.name().to_string();
            let ef = plan.ef().max(seed_k);
            let angular = req
                .angular_max_angle
                .map(|max_a| query_sector(q_vec, max_a));
            let restriction = build_restriction(req.radial_band, angular);
            let q_euclid = req.query_euclid.as_deref().unwrap_or(&[]);

            let vec_hits = ctx.index.query_vector_filtered_product(
                &tenant_id,
                q_vec,
                q_euclid,
                ef,
                seed_k,
                &restriction,
                &|num_id| eligible_numeric_ids.contains(&num_id),
            );
            for hit in vec_hits {
                if let Some(fact_id) = ctx
                    .vector_id_to_fact
                    .get(&(tenant_id.clone(), hit.id))
                    .cloned()
                {
                    let sim = 1.0 / (1.0 + (hit.score.max(0.0) as f64));
                    vector_scores.insert(fact_id.clone(), sim);
                    if let Some(cand_lor) =
                        ctx.fact_lorentz.get(&(tenant_id.clone(), fact_id.clone()))
                    {
                        if cand_lor.len() == q_vec.len() {
                            explanations.insert(
                                fact_id.clone(),
                                explain_pair(q_vec, cand_lor, ctx.aperture_k),
                            );
                        }
                    }
                    if let Some(fact) = verified_facts
                        .get(&fact_id)
                        .or_else(|| unverified_facts.get(&fact_id))
                    {
                        *raw_entity_seeds.entry(fact.entity_id.clone()).or_insert(0.0) += sim;
                    }
                }
            }
        }
    }

    for eid in &req.seed_entity_ids {
        if entity_to_idx.contains_key(eid) {
            *raw_entity_seeds.entry(eid.clone()).or_insert(0.0) += 1.0;
        }
    }

    // Recognition filter with fenced-degree hub damping (T2: unauthorized edges cannot alter degree).
    let fenced_degrees: Vec<usize> = (0..csr_graph.num_nodes)
        .map(|i| csr_graph.in_degree[i] + csr_graph.out_degree[i])
        .collect();
    let raw_seed_pairs: Vec<(usize, f64)> = raw_entity_seeds
        .iter()
        .filter_map(|(eid, &score)| entity_to_idx.get(eid).map(|&idx| (idx, score)))
        .collect();
    let filtered_seeds = recognition_filter_seeds(&raw_seed_pairs, &fenced_degrees, 0.0, 0.35);

    // -----------------------------------------------------------------------
    // Stage 3: Subgraph-fenced Rust PPR (< 5 ms, deterministic, 0 LLM calls)
    // -----------------------------------------------------------------------
    let ppr_result: PprResult =
        if req.enable_ppr && !filtered_seeds.is_empty() && csr_graph.num_nodes > 0 {
            let ppr_cfg = req.ppr_config.clone().unwrap_or_else(|| PprConfig {
                top_k: (req.top_k * 4).max(64),
                ..PprConfig::default()
            });
            run_ppr(&csr_graph, &filtered_seeds, &ppr_cfg)
        } else {
            PprResult {
                scores: Vec::new(),
                iterations: 0,
                residual_l1: 0.0,
                converged: true,
            }
        };

    let mut ppr_scores_by_entity: HashMap<String, f64> = HashMap::new();
    let mut ppr_paths_by_entity: HashMap<String, Vec<String>> = HashMap::new();
    for s in &ppr_result.scores {
        ppr_scores_by_entity.insert(s.node_id.clone(), s.score);
        if let Some(ref hp) = s.hop_path {
            ppr_paths_by_entity.insert(s.node_id.clone(), hp.node_ids.clone());
        }
    }

    // -----------------------------------------------------------------------
    // Stage 4: ReadGuard Segregation + Decryption + Signed ContextReceipt
    // -----------------------------------------------------------------------
    let has_query = !req.query_text.trim().is_empty()
        || req.query_vector.is_some()
        || !req.seed_entity_ids.is_empty();

    let build_hits = |bucket: &BTreeMap<String, StoredFact>| -> Vec<RecallHit> {
        let mut hits = Vec::new();
        for fact in bucket.values() {
            let bm25 = bm25_scores.get(&fact.fact_id).copied().unwrap_or(0.0);
            let vec_s = vector_scores.get(&fact.fact_id).copied().unwrap_or(0.0);
            let ppr_s = ppr_scores_by_entity
                .get(&fact.entity_id)
                .copied()
                .unwrap_or(0.0);
            if has_query && bm25 == 0.0 && vec_s == 0.0 && ppr_s == 0.0 {
                continue;
            }
            let Some(value) = decrypt_stored_fact(ctx.sql, &ctx.tenant_master_key, fact) else {
                continue;
            };
            let score = if has_query {
                bm25 + vec_s + ppr_s * 5.0
            } else {
                1.0
            };
            let hop_path = ppr_paths_by_entity
                .get(&fact.entity_id)
                .cloned()
                .unwrap_or_default();
            hits.push(RecallHit {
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
                score,
                bm25_score: bm25,
                vector_score: vec_s,
                ppr_score: ppr_s,
                ppr_hop_path: hop_path,
                explanation: explanations.get(&fact.fact_id).cloned(),
            });
        }
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.authority_tier.cmp(&a.authority_tier))
                .then_with(|| b.recorded_at.cmp(&a.recorded_at))
                .then_with(|| a.fact_id.cmp(&b.fact_id))
        });
        hits.truncate(req.top_k);
        hits
    };

    let facts = build_hits(&verified_facts);
    let unverified_proposals = if req.include_unverified_proposals {
        build_hits(&unverified_facts)
    } else {
        Vec::new()
    };

    let query_digest = compute_query_digest(&json!({
        "query_text_sha256": hex::encode(Sha256::digest(req.query_text.as_bytes()).as_slice()),
        "has_vector": req.query_vector.is_some(),
        "as_of": req.as_of,
        "recorded_as_of": req.recorded_as_of,
        "branch_id": req.branch_id,
        "min_authority": req.min_authority.rank(),
        "planes": requested_planes.iter().map(|p| p.as_str()).collect::<Vec<_>>(),
        "top_k": req.top_k,
    }));

    let receipt = sign_and_persist_context_receipt(
        ctx.sql,
        ctx.signing_key,
        ctx.audit_lock,
        &tenant_id,
        principal,
        req.as_of,
        req.recorded_as_of.unwrap_or(req.as_of),
        taxonomy_snapshot_id,
        memory_snapshot_id,
        req.min_authority.rank(),
        requested_planes
            .iter()
            .map(|p| p.as_str().to_string())
            .collect(),
        facts.iter().map(to_receipt_entry).collect(),
        unverified_proposals.iter().map(to_receipt_entry).collect(),
        query_digest,
        ctx.privacy_mode,
        ctx.sealed_attestation_digest.clone(),
    )?;

    Ok(RecallResponse {
        facts,
        unverified_proposals,
        ppr_iterations: ppr_result.iterations,
        ppr_converged: ppr_result.converged,
        query_plan: query_plan_label,
        receipt,
    })
}

// ---------------------------------------------------------------------------
// Deterministic MMR (Maximal Marginal Relevance) Submodular Packing
// ---------------------------------------------------------------------------

/// Default relevance-vs-diversity trade-off parameter for MMR Guarded Memory Block packing.
pub const DEFAULT_MMR_LAMBDA: f64 = 0.75;

/// Candidate fact/experience item evaluated by deterministic MMR packing.
#[derive(Debug, Clone, PartialEq)]
pub struct MmrCandidate {
    pub fact_id: String,
    pub fact_digest: String,
    pub text: String,
    pub relevance: f64,
    pub authority_tier: u8,
    pub valid_from: i64,
    pub token_cost: usize,
}

/// Canonicalize fact text for trigram similarity: trim, lowercase, collapse whitespace runs.
pub fn canonicalize_fact_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_ws = false;
    for ch in text.trim().chars() {
        if ch.is_whitespace() {
            if !in_ws && !out.is_empty() {
                out.push(' ');
                in_ws = true;
            }
        } else {
            in_ws = false;
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

/// Extract the deterministic set of character trigrams over canonicalized text.
pub fn char_trigrams(text: &str) -> BTreeSet<[char; 3]> {
    let canonical = canonicalize_fact_text(text);
    let chars: Vec<char> = canonical.chars().collect();
    let mut set = BTreeSet::new();
    match chars.len() {
        0 => {}
        1 => {
            set.insert([chars[0], '\0', '\0']);
        }
        2 => {
            set.insert([chars[0], chars[1], '\0']);
        }
        _ => {
            for win in chars.windows(3) {
                set.insert([win[0], win[1], win[2]]);
            }
        }
    }
    set
}

fn trigram_jaccard_sets(a: &BTreeSet<[char; 3]>, b: &BTreeSet<[char; 3]>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    let union = a.len() + b.len() - inter;
    inter as f64 / union as f64
}

/// Character trigram Jaccard similarity in `[0.0, 1.0]` over canonicalized fact text.
pub fn trigram_jaccard(a: &str, b: &str) -> f64 {
    trigram_jaccard_sets(&char_trigrams(a), &char_trigrams(b))
}

#[inline]
fn sanitize_relevance(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

/// Deterministic greedy submodular Maximal Marginal Relevance (MMR) selection under a token budget.
///
/// At each step, selects the unselected candidate fitting in `max_tokens - used_tokens` that
/// maximizes:
/// `MMR(i) = lambda * norm_rel(i) - (1 - lambda) * max_{j in S} trigram_jaccard(text_i, text_j)`
///
/// Ties are broken strictly and deterministically by:
/// `(authority_tier DESC, valid_from DESC, fact_digest ASC, fact_id ASC)`.
pub fn mmr_select(candidates: &[MmrCandidate], max_tokens: usize, lambda: f64) -> Vec<usize> {
    if candidates.is_empty() || max_tokens == 0 {
        return Vec::new();
    }

    let lam = if lambda.is_finite() {
        lambda.clamp(0.0, 1.0)
    } else {
        DEFAULT_MMR_LAMBDA
    };
    let div_weight = 1.0 - lam;

    let n = candidates.len();
    let trigrams: Vec<BTreeSet<[char; 3]>> =
        candidates.iter().map(|c| char_trigrams(&c.text)).collect();

    let max_rel = candidates
        .iter()
        .map(|c| sanitize_relevance(c.relevance))
        .fold(0.0_f64, f64::max);
    let norm_rel: Vec<f64> = candidates
        .iter()
        .map(|c| {
            if max_rel > 0.0 {
                sanitize_relevance(c.relevance) / max_rel
            } else {
                0.0
            }
        })
        .collect();

    let mut selected: Vec<usize> = Vec::new();
    let mut is_selected = vec![false; n];
    let mut max_sim_to_selected = vec![0.0_f64; n];
    let mut used_tokens: usize = 0;

    loop {
        let mut best_choice: Option<(usize, f64)> = None;

        for i in 0..n {
            if is_selected[i] {
                continue;
            }
            let cost = candidates[i].token_cost.max(1);
            if used_tokens.saturating_add(cost) > max_tokens {
                continue;
            }

            let mmr_score = if selected.is_empty() {
                lam * norm_rel[i]
            } else {
                lam * norm_rel[i] - div_weight * max_sim_to_selected[i]
            };

            let replace = match best_choice {
                None => true,
                Some((best_idx, best_score)) => {
                    let a = &candidates[i];
                    let b = &candidates[best_idx];
                    mmr_score
                        .total_cmp(&best_score)
                        .then_with(|| a.authority_tier.cmp(&b.authority_tier))
                        .then_with(|| a.valid_from.cmp(&b.valid_from))
                        .then_with(|| b.fact_digest.cmp(&a.fact_digest))
                        .then_with(|| b.fact_id.cmp(&a.fact_id))
                        .is_gt()
                }
            };

            if replace {
                best_choice = Some((i, mmr_score));
            }
        }

        let Some((chosen, _)) = best_choice else {
            break;
        };

        is_selected[chosen] = true;
        used_tokens = used_tokens.saturating_add(candidates[chosen].token_cost.max(1));
        selected.push(chosen);

        for j in 0..n {
            if !is_selected[j] {
                let sim = trigram_jaccard_sets(&trigrams[j], &trigrams[chosen]);
                if sim > max_sim_to_selected[j] {
                    max_sim_to_selected[j] = sim;
                }
            }
        }
    }

    selected
}

/// Deterministically pack eligible entries into a token-budgeted [`RenderedMemoryBlock`] using
/// MMR submodular selection so near-duplicate facts do not crowd out distinct relevant facts.
pub fn pack_memory_block_mmr(
    spec: &MemoryBlockSpec,
    entries: &[MemoryBlockEntry],
    candidates: &[MmrCandidate],
    lambda: f64,
) -> RenderedMemoryBlock {
    debug_assert_eq!(entries.len(), candidates.len());

    let mut eligible_entries: Vec<&MemoryBlockEntry> = Vec::new();
    let mut eligible_cands: Vec<MmrCandidate> = Vec::new();

    for (entry, cand) in entries.iter().zip(candidates.iter()) {
        if spec.planes.contains(&entry.plane) && entry.authority_tier >= spec.min_authority {
            eligible_entries.push(entry);
            eligible_cands.push(cand.clone());
        }
    }

    let selected_indices = mmr_select(&eligible_cands, spec.max_tokens, lambda);

    let mut lines: Vec<&str> = Vec::with_capacity(selected_indices.len());
    let mut included_fact_ids: Vec<String> = Vec::with_capacity(selected_indices.len());
    let mut used_tokens: usize = 0;

    for idx in selected_indices {
        let entry = eligible_entries[idx];
        let cost = estimate_tokens(&entry.content).max(1);
        if used_tokens + cost <= spec.max_tokens {
            used_tokens += cost;
            lines.push(entry.content.as_str());
            included_fact_ids.push(entry.fact_id.clone());
        }
    }

    let truncated_count = eligible_entries
        .len()
        .saturating_sub(included_fact_ids.len());

    RenderedMemoryBlock {
        name: spec.name.clone(),
        mutability: spec.mutability,
        rendered_text: lines.join("\n"),
        estimated_tokens: used_tokens,
        max_tokens: spec.max_tokens,
        included_fact_ids,
        truncated_count,
    }
}

/// Render token-budgeted Guarded Memory Blocks (`ReadOnly` + `AgentOpinionOnly`) using Stage-1
/// ACL/bitemporal/erasure gating, deterministic MMR submodular packing (`pack_memory_block_mmr`),
/// and a signed `ContextReceipt`.
pub(crate) fn execute_get_memory_blocks(
    ctx: &RecallContext<'_>,
    principal: &PrincipalContext,
    req: &BlocksRequest,
) -> Result<BlocksResponse, QueryError> {
    let tenant_id = principal.effective.tenant_id.clone();
    let query_time = TemporalQuery {
        as_of: req.as_of,
        recorded_as_of: req.recorded_as_of,
    };
    let erased_subjects = collect_erased_subjects(ctx.sql, ctx.index, &tenant_id)?;
    let skeleton = load_taxonomy_skeleton(ctx.sql, &tenant_id)?;
    let taxonomy_snapshot_id = skeleton
        .as_ref()
        .map(|s| s.taxonomy_snapshot_id.clone())
        .unwrap_or_else(|| "0".repeat(64));

    let branch_filter: Option<(PrefixCode, usize)> = req
        .branch_id
        .as_deref()
        .and_then(|bid| skeleton.as_ref().and_then(|s| s.get(bid)))
        .map(|n| (n.prefix.clone(), n.depth));
    let mut fail_closed = req.branch_id.is_some() && branch_filter.is_none();

    let scoped_subject = match resolve_effective_subject_scope(principal, req.subject_id.as_deref())
    {
        Ok(s) => s,
        Err(()) => {
            fail_closed = true;
            None
        }
    };
    let include_global_policies = req.subject_id.is_none();

    let branch_scope = if fail_closed {
        None
    } else {
        compute_scoped_branch_ranges(principal, branch_filter.as_ref())
    };

    let all_visible = if let Some((branch_prefix_ranges, include_unbranched)) = branch_scope {
        ctx.sql.query_facts_scoped(
            &tenant_id,
            &ScopedFactQuery {
                as_of: req.as_of,
                recorded_as_of: req.recorded_as_of,
                subject_id: scoped_subject,
                include_global_policies,
                branch_prefix_ranges,
                include_unbranched,
                entity_ids: req.entity_id.as_ref().map(|e| vec![e.clone()]),
                include_erased: false,
            },
        )?
    } else {
        fail_closed = true;
        Vec::new()
    };

    let memory_snapshot_id = match req.recorded_as_of {
        None => match ctx.sql.get_current_snapshot(&tenant_id)? {
            Some(snap) => snap.incremental_root,
            None => compute_memory_snapshot_id(&taxonomy_snapshot_id, &[]),
        },
        Some(rec_at) => match ctx.sql.get_snapshot_as_of(&tenant_id, rec_at)? {
            Some(snap) => snap.incremental_root,
            None => {
                let active_digests: Vec<String> = all_visible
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
                compute_memory_snapshot_id(&taxonomy_snapshot_id, &active_digests)
            }
        },
    };

    let selected_specs: Vec<&MemoryBlockSpec> = ctx
        .block_specs
        .iter()
        .filter(|spec| {
            let requested = req.block_names.is_empty() || req.block_names.contains(&spec.name);
            let allowed = principal.effective.allowed_blocks.is_empty()
                || principal.effective.allowed_blocks.contains(&spec.name);
            requested && allowed
        })
        .collect();

    let experiences = ctx
        .sql
        .list_experience(&tenant_id, req.session_id.as_deref(), 200)?;

    let mut block_bm25_scores: HashMap<String, f64> = HashMap::new();
    if let Some(ref q_text) = req.query_text {
        if !q_text.trim().is_empty() {
            for hit in ctx
                .index
                .query_bm25_filtered(&tenant_id, q_text, 256, |_| true)
            {
                block_bm25_scores.insert(hit.doc_id, hit.score);
            }
        }
    }

    let mut rendered_blocks = Vec::with_capacity(selected_specs.len());
    let mut receipt_fact_entries: BTreeMap<String, ReceiptFactEntry> = BTreeMap::new();
    let mut receipt_proposal_entries: BTreeMap<String, ReceiptFactEntry> = BTreeMap::new();
    let mut planes_used: BTreeSet<String> = BTreeSet::new();
    let mut min_auth_seen: u8 = 4;

    for spec in selected_specs {
        min_auth_seen = min_auth_seen.min(spec.min_authority);
        for p in &spec.planes {
            planes_used.insert(p.as_str().to_string());
        }

        let spec_min_tier =
            AuthorityTier::from_rank(spec.min_authority).unwrap_or(AuthorityTier::HumanApproved);
        let is_opinion_block = spec.planes.contains(&EpistemicPlane::Opinion);

        let read_guard_req = ReadGuardRequest {
            principal: principal.clone(),
            query_time,
            allowed_planes: spec.planes.clone(),
            min_authority: spec_min_tier,
            include_unverified_proposals: is_opinion_block,
            erased_subjects: erased_subjects.clone(),
        };

        let mut entries: Vec<MemoryBlockEntry> = Vec::new();
        let mut mmr_candidates: Vec<MmrCandidate> = Vec::new();
        let mut fact_meta_by_id: HashMap<String, ReceiptFactEntry> = HashMap::new();

        if !fail_closed {
            for fact in &all_visible {
                if !spec.planes.contains(&fact.plane) {
                    continue;
                }
                if let Some(ref eid) = req.entity_id {
                    if &fact.entity_id != eid {
                        continue;
                    }
                }
                if let Some(ref sub) = req.subject_id {
                    if fact.subject_id.as_deref() != Some(sub.as_str()) {
                        continue;
                    }
                }
                if !block_predicate_matches(&spec.name, &fact.predicate, fact.plane) {
                    continue;
                }

                let cand_prefix = decode_prefix_opt(fact.branch_prefix_hex.as_deref());
                if !branch_matches(branch_filter.as_ref(), None, cand_prefix.as_ref()) {
                    continue;
                }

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
                match filter_read_candidate_ref(&read_guard_req, &cand) {
                    ReadDisposition::Exclude { .. } => continue,
                    ReadDisposition::AllowVerified | ReadDisposition::AllowUnverifiedProposal => {}
                }

                let Some(val) = decrypt_stored_fact(ctx.sql, &ctx.tenant_master_key, fact) else {
                    continue;
                };
                let formatted = format!("{}.{} = {}", fact.entity_id, fact.predicate, val);
                let token_cost = estimate_tokens(&formatted).max(1);
                let bm25_boost = block_bm25_scores
                    .get(&fact.fact_id)
                    .copied()
                    .unwrap_or(0.0);
                let relevance = (fact.authority_tier.rank() as f64) + bm25_boost;
                entries.push(MemoryBlockEntry {
                    fact_id: fact.fact_id.clone(),
                    plane: fact.plane,
                    authority_tier: fact.authority_tier.rank(),
                    priority: (fact.authority_tier.rank() as i32) * 10,
                    recorded_at: fact.recorded_at,
                    content: formatted.clone(),
                });
                mmr_candidates.push(MmrCandidate {
                    fact_id: fact.fact_id.clone(),
                    fact_digest: fact.fact_digest.clone(),
                    text: formatted,
                    relevance,
                    authority_tier: fact.authority_tier.rank(),
                    valid_from: fact.valid_from,
                    token_cost,
                });
                fact_meta_by_id.insert(
                    fact.fact_id.clone(),
                    ReceiptFactEntry {
                        fact_id: fact.fact_id.clone(),
                        fact_digest: fact.fact_digest.clone(),
                        plane: fact.plane.as_str().to_string(),
                        authority_tier: fact.authority_tier.rank(),
                        valid_from: fact.valid_from,
                        valid_to: fact.valid_to,
                        episode_sha256s: fact.episode_sha256.iter().cloned().collect(),
                        ppr_hop_path: Vec::new(),
                    },
                );
            }

            // Include append-only experience_log entries inside `past_outcomes` (Experience plane).
            if spec.planes.contains(&EpistemicPlane::Experience) {
                for exp in &experiences {
                    if exp.erased {
                        continue;
                    }
                    if exp
                        .subject_id
                        .as_deref()
                        .is_some_and(|s| erased_subjects.contains(s))
                    {
                        continue;
                    }
                    if let Some(ref sub) = req.subject_id {
                        if exp.subject_id.as_deref() != Some(sub.as_str()) {
                            continue;
                        }
                    }
                    if exp.recorded_at > req.recorded_as_of.unwrap_or(req.as_of) {
                        continue;
                    }
                    let exp_prefix = decode_prefix_opt(exp.branch_prefix_hex.as_deref());
                    if !branch_matches(branch_filter.as_ref(), None, exp_prefix.as_ref()) {
                        continue;
                    }
                    let acl = evaluate_acl_ref(
                        principal,
                        &AclTargetRef {
                            tenant_id: &tenant_id,
                            branch_prefix: exp_prefix.as_ref(),
                            sensitivity: exp.sensitivity,
                            plane: EpistemicPlane::Experience,
                            subject_id: exp.subject_id.as_deref(),
                            operation: Operation::ReadFact,
                        },
                    );
                    if !acl.allowed {
                        continue;
                    }

                    let line = format!(
                        "[{}] action={} outcome={}{}",
                        exp.agent_id,
                        exp.action,
                        exp.outcome,
                        exp.guard_code
                            .as_deref()
                            .map(|g| format!(" guard={g}"))
                            .unwrap_or_default()
                    );
                    let exp_digest = hex::encode(Sha256::digest(line.as_bytes()).as_slice());
                    let token_cost = estimate_tokens(&line).max(1);
                    let exp_tier = AuthorityTier::DeterministicRule.rank();
                    entries.push(MemoryBlockEntry {
                        fact_id: exp.experience_id.clone(),
                        plane: EpistemicPlane::Experience,
                        authority_tier: exp_tier,
                        priority: 20,
                        recorded_at: exp.recorded_at,
                        content: line.clone(),
                    });
                    mmr_candidates.push(MmrCandidate {
                        fact_id: exp.experience_id.clone(),
                        fact_digest: exp_digest.clone(),
                        text: line,
                        relevance: exp_tier as f64,
                        authority_tier: exp_tier,
                        valid_from: exp.recorded_at,
                        token_cost,
                    });
                    fact_meta_by_id.insert(
                        exp.experience_id.clone(),
                        ReceiptFactEntry {
                            fact_id: exp.experience_id.clone(),
                            fact_digest: exp_digest,
                            plane: EpistemicPlane::Experience.as_str().to_string(),
                            authority_tier: AuthorityTier::DeterministicRule.rank(),
                            valid_from: exp.recorded_at,
                            valid_to: INFINITY_TS,
                            episode_sha256s: Vec::new(),
                            ppr_hop_path: Vec::new(),
                        },
                    );
                }
            }
        }

        let rendered = pack_memory_block_mmr(spec, &entries, &mmr_candidates, DEFAULT_MMR_LAMBDA);
        for fid in &rendered.included_fact_ids {
            if let Some(meta) = fact_meta_by_id.remove(fid) {
                if is_opinion_block {
                    receipt_proposal_entries.insert(fid.clone(), meta);
                } else {
                    receipt_fact_entries.insert(fid.clone(), meta);
                }
            }
        }
        rendered_blocks.push(rendered);
    }

    let query_digest = compute_query_digest(&json!({
        "kind": "memory_blocks",
        "block_names": req.block_names,
        "as_of": req.as_of,
        "recorded_as_of": req.recorded_as_of,
        "branch_id": req.branch_id,
    }));

    let receipt = sign_and_persist_context_receipt(
        ctx.sql,
        ctx.signing_key,
        ctx.audit_lock,
        &tenant_id,
        principal,
        req.as_of,
        req.recorded_as_of.unwrap_or(req.as_of),
        taxonomy_snapshot_id,
        memory_snapshot_id,
        min_auth_seen,
        planes_used.into_iter().collect(),
        receipt_fact_entries.into_values().collect(),
        receipt_proposal_entries.into_values().collect(),
        query_digest,
        ctx.privacy_mode,
        ctx.sealed_attestation_digest.clone(),
    )?;

    Ok(BlocksResponse {
        blocks: rendered_blocks,
        receipt,
    })
}

fn block_predicate_matches(block_name: &str, predicate: &str, plane: EpistemicPlane) -> bool {
    match block_name {
        "active_policy" => {
            predicate.starts_with("policy.")
                || predicate.starts_with("rule.")
                || predicate.starts_with("taxonomy.")
                || predicate.starts_with("bulletin.")
                || predicate.starts_with("addendum.")
        }
        "account_limits" => {
            predicate.starts_with("limit.")
                || predicate.starts_with("limits.")
                || predicate.starts_with("pricing.")
                || predicate.starts_with("billing.")
                || predicate.contains("limit")
                || predicate.contains("cap")
        }
        "customer_record" => {
            predicate.starts_with("customer.")
                || predicate.starts_with("account.")
                || predicate.starts_with("profile.")
                || predicate.starts_with("ticket.")
        }
        "past_outcomes" => plane == EpistemicPlane::Experience,
        "working_notes" => {
            plane == EpistemicPlane::Opinion
                && (predicate.starts_with("block.working_notes")
                    || predicate.starts_with("working_notes")
                    || predicate.starts_with("note."))
        }
        _ => true,
    }
}

/// Compute ADR 0007 honest receipt privacy fields (`privacy_mode`, `privacy_note`,
/// `sealed_attestation_digest`) failing closed if `TrustSealed` lacks a valid 64-hex digest.
pub(crate) fn receipt_privacy_fields(
    mode: PrivacyMode,
    sealed_attestation_digest: Option<String>,
) -> Result<(String, Option<String>, Option<String>), QueryError> {
    match mode {
        PrivacyMode::StandardVpc => Ok((mode.as_str().to_string(), None, None)),
        PrivacyMode::TrustVault => Ok((
            mode.as_str().to_string(),
            Some(TRUST_VAULT_RECEIPT_NOTE.to_string()),
            None,
        )),
        PrivacyMode::TrustSealed => match sealed_attestation_digest {
            Some(digest)
                if digest.len() == 64
                    && digest
                        .bytes()
                        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) =>
            {
                Ok((mode.as_str().to_string(), None, Some(digest)))
            }
            _ => Err(QueryError::InvalidArgument(
                "trust-sealed mode requires valid 64-char lowercase hex sealed attestation digest to sign receipts".to_string(),
            )),
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sign_and_persist_context_receipt(
    sql: &SqliteStore,
    signing_key: &SigningKey,
    audit_lock: &Mutex<()>,
    tenant_id: &str,
    principal: &PrincipalContext,
    as_of: i64,
    recorded_as_of: i64,
    taxonomy_snapshot_id: String,
    memory_snapshot_id: String,
    min_authority: u8,
    planes: Vec<String>,
    facts: Vec<ReceiptFactEntry>,
    unverified_proposals: Vec<ReceiptFactEntry>,
    query_digest: String,
    privacy_mode: PrivacyMode,
    sealed_attestation_digest: Option<String>,
) -> Result<ContextReceipt, QueryError> {
    let (privacy_mode_str, privacy_note, sealed_digest) =
        receipt_privacy_fields(privacy_mode, sealed_attestation_digest)?;

    let _guard = audit_lock.lock();
    let prev_receipt_hash = sql.latest_audit_hash(tenant_id)?;
    let receipt_id = format!("rcpt_{}", Uuid::new_v4().simple());

    let payload = ContextReceiptPayload {
        schema_version: ATTEST_SCHEMA_VERSION.to_string(),
        kind: KIND_CONTEXT_RECEIPT.to_string(),
        receipt_id: receipt_id.clone(),
        tenant_id: tenant_id.to_string(),
        principal_id: principal.agent_or_actor.principal_id.clone(),
        delegated_subject_id: principal.effective.subject_scope.clone(),
        as_of,
        recorded_as_of,
        taxonomy_snapshot_id,
        memory_snapshot_id,
        prev_receipt_hash,
        min_authority,
        planes,
        facts,
        unverified_proposals,
        query_digest,
        privacy_mode: privacy_mode_str,
        privacy_note,
        sealed_attestation_digest: sealed_digest,
    };

    let receipt = sign_context_receipt(payload, signing_key)?;
    let envelope_json = serde_json::to_value(&receipt)?;
    sql.append_audit_receipt(
        tenant_id,
        &receipt_id,
        KIND_CONTEXT_RECEIPT,
        &envelope_json,
        recorded_as_of,
    )?;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_ef_grows_toward_boundary_and_caps() {
        let ae = AdaptiveEf::default();
        assert!(ae.ef(0.9) > ae.ef(0.2));
        assert!(ae.ef(0.9999) <= (ae.base as f32 * ae.cap) as usize);
    }

    #[test]
    fn spec_bands_and_plan_selection_match_tiers() {
        let p = Planner::spec_default();
        assert_eq!(BandSource::Spec.classify(0.2), Tier::Broad);
        assert_eq!(BandSource::Spec.classify(0.5), Tier::Mid);
        assert_eq!(BandSource::Spec.classify(0.9), Tier::Precise);

        match p.select_standard(0.2) {
            QueryPlan::RadialBiased {
                tier: Tier::Broad,
                layer_range,
                ..
            } => assert_eq!(layer_range, (2, 3)),
            other => panic!("expected Broad RadialBiased, got {other:?}"),
        }
        assert!(matches!(p.select_standard(0.5), QueryPlan::Standard { .. }));
        match p.select_standard(0.9) {
            QueryPlan::RadialBiased {
                tier: Tier::Precise,
                layer_range,
                ..
            } => assert_eq!(layer_range, (0, 1)),
            other => panic!("expected Precise RadialBiased, got {other:?}"),
        }
    }

    #[test]
    fn mmr_select_prunes_near_duplicates_and_breaks_ties_deterministically() {
        // 3 near-duplicate refund facts + 2 distinct policy facts, budget fits only 3 entries
        let cands = vec![
            MmrCandidate {
                fact_id: "f_dup_1".into(),
                fact_digest: "aaa1".into(),
                text: "pol_refund.policy.window = EU customers receive 14 day digital refund window".into(),
                relevance: 4.0,
                authority_tier: 4,
                valid_from: 1000,
                token_cost: 12,
            },
            MmrCandidate {
                fact_id: "f_dup_2".into(),
                fact_digest: "aaa2".into(),
                text: "pol_refund.policy.window = EU customers receive 14-day digital refund window".into(),
                relevance: 4.0,
                authority_tier: 4,
                valid_from: 1000,
                token_cost: 12,
            },
            MmrCandidate {
                fact_id: "f_dup_3".into(),
                fact_digest: "aaa3".into(),
                text: "pol_refund.policy.window = EU customers receive a 14 day digital refund window".into(),
                relevance: 4.0,
                authority_tier: 4,
                valid_from: 1000,
                token_cost: 12,
            },
            MmrCandidate {
                fact_id: "f_esc".into(),
                fact_digest: "bbb1".into(),
                text: "pol_esc.policy.approval = Disputes above 500 EUR escalate to Finance Lead".into(),
                relevance: 4.0,
                authority_tier: 4,
                valid_from: 900,
                token_cost: 12,
            },
            MmrCandidate {
                fact_id: "f_sla".into(),
                fact_digest: "ccc1".into(),
                text: "pol_sla.policy.response = Enterprise incident tickets require response in 4 hours".into(),
                relevance: 4.0,
                authority_tier: 4,
                valid_from: 800,
                token_cost: 12,
            },
        ];

        // Budget of 36 tokens fits exactly 3 facts: MMR must choose f_dup_1 + both distinct
        // policies (f_esc, f_sla) and prune near-duplicates f_dup_2 and f_dup_3.
        let selected = mmr_select(&cands, 36, DEFAULT_MMR_LAMBDA);
        let selected_ids: Vec<&str> = selected.iter().map(|&i| cands[i].fact_id.as_str()).collect();
        assert_eq!(selected_ids.len(), 3);
        assert_eq!(selected_ids[0], "f_dup_1");
        assert!(selected_ids.contains(&"f_esc"));
        assert!(selected_ids.contains(&"f_sla"));
        assert!(!selected_ids.contains(&"f_dup_2"));
        assert!(!selected_ids.contains(&"f_dup_3"));

        // Reversed input order produces the exact same selected fact IDs (order-independent determinism)
        let mut reversed = cands.clone();
        reversed.reverse();
        let selected_rev = mmr_select(&reversed, 36, DEFAULT_MMR_LAMBDA);
        let selected_rev_ids: Vec<&str> = selected_rev
            .iter()
            .map(|&i| reversed[i].fact_id.as_str())
            .collect();
        assert_eq!(selected_rev_ids, selected_ids);

        // Verify deterministic tie-breaking: (authority_tier DESC, valid_from DESC, fact_digest ASC)
        let tied = vec![
            MmrCandidate {
                fact_id: "z_low_auth".into(),
                fact_digest: "0001".into(),
                text: "alpha distinct policy rule one".into(),
                relevance: 1.0,
                authority_tier: 3,
                valid_from: 5000,
                token_cost: 5,
            },
            MmrCandidate {
                fact_id: "b_digest_later".into(),
                fact_digest: "bbbb".into(),
                text: "beta distinct policy rule two".into(),
                relevance: 1.0,
                authority_tier: 4,
                valid_from: 2000,
                token_cost: 5,
            },
            MmrCandidate {
                fact_id: "a_digest_earlier".into(),
                fact_digest: "aaaa".into(),
                text: "gamma distinct policy rule three".into(),
                relevance: 1.0,
                authority_tier: 4,
                valid_from: 2000,
                token_cost: 5,
            },
            MmrCandidate {
                fact_id: "c_newer_valid".into(),
                fact_digest: "ffff".into(),
                text: "delta distinct policy rule four".into(),
                relevance: 1.0,
                authority_tier: 4,
                valid_from: 3000,
                token_cost: 5,
            },
        ];
        // Pick first winner under 1-item budget -> highest authority (4), newest valid_from (3000)
        assert_eq!(tied[mmr_select(&tied, 5, DEFAULT_MMR_LAMBDA)[0]].fact_id, "c_newer_valid");
        // Under 10-token budget -> next tie at (auth=4, valid_from=2000) broken by fact_digest ASC ("aaaa" < "bbbb")
        let top2: Vec<&str> = mmr_select(&tied, 10, DEFAULT_MMR_LAMBDA)
            .into_iter()
            .map(|i| tied[i].fact_id.as_str())
            .collect();
        assert_eq!(top2, vec!["c_newer_valid", "a_digest_earlier"]);
    }

    #[test]
    fn trigram_jaccard_handles_canonicalization_and_short_strings() {
        assert!((trigram_jaccard("Refund   Policy", "refund policy") - 1.0).abs() < 1e-12);
        assert!((trigram_jaccard("a", "a") - 1.0).abs() < 1e-12);
        assert!((trigram_jaccard("ab", "ab") - 1.0).abs() < 1e-12);
        assert!(trigram_jaccard("refund window 14 days", "escalation finance lead") < 0.1);
        assert!(
            trigram_jaccard(
                "EU customers get 14 day refund window",
                "EU customers get 14-day refund window"
            ) > 0.75
        );
    }
}
