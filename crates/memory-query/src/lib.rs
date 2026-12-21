// Purpose: Public module exports for `memory-query` (4-stage query planner, guarded memory engine,
//          geometric pre-restriction, hyperbolic/product geodesics, hybrid ETC+RLNG hierarchy
//          operators, and plain-Rust geometric explainability).
// Architectural layer: crates/memory-query (depends ONLY on `memory-core`, `memory-storage`,
//                      `memory-index`, and `memory-store-sql`; zero axum/tonic/prost/server/CLI).
// Provenance: Ported from `semantic/query/crates/geometer-query/src/lib.rs` on 2026-12-07.
// Modifications: Removed Tonic/Prost RPC server & proto modules; added `MemoryEngine`, 4-stage
//                ADR 0005/0006 retrieval planner, Guarded Memory Blocks, cryptographic erasure,
//                and ACL-pre-pruned visualiser neighborhood exports.

//! `memory-query`: unified 4-stage retrieval planner, guarded write/block/experience/erasure
//! engine, and hyperbolic/ETC geometry operators for Geometer Memory.
//!
//! Modules:
//! - [`restrict`]: Stage 1 horospherical radial-band & angular-sector pre-restriction helpers
//! - [`geodesic`]: Pure-Rust `f64` `exp_x(t · log_x(y))` hyperbolic & product-manifold geodesics
//! - [`hierarchy`]: Exact ETC ultrametric prefix operators + discrete-bounded RLNG/Lorentz hierarchy
//! - [`explain`]: Plain-Rust [`GeometricExplanation`] and [`DepthRelation`] (zero Tonic/Prost)
//! - [`planner`]: Geometric [`Planner`] + unified 4-stage recall & Guarded Memory Block pipeline
//! - [`engine`]: Thread-safe [`MemoryEngine`] orchestrating SQL, BM25, RLNG, WAL/segments, crypto,
//!   quarantine adjudication, erasure probes, signed manifests, and ACL-pre-pruned visualiser graphs

pub mod engine;
pub mod explain;
pub mod geodesic;
pub mod hierarchy;
pub mod planner;
pub mod restrict;

pub use engine::{
    EdgeInput, IngestEpisodeInput, IngestEpisodeOutcome, IngestFactInput, IngestFactOutcome,
    MemoryEngine, RecordExperienceInput, VaultVisualiserMetadata, VisualiserEdge,
    VisualiserNeighborhoodRequest, VisualiserNeighborhoodResponse, VisualiserNode, DEFAULT_HYP_DIM,
    VISUALISER_CLUSTER_THRESHOLD,
};
pub use geometerdb_query::{
    reconcile_action, ActionCommitRequest, ActionCommitResponse, ActionExplanation,
    ActionPrepRequest, ActionPrepResponse, ActionReconcileRequest, ClockSource, ProposalInput,
    RecallRequest as GeometerRecallRequest, ReconciliationResolution, TaskMergeItemResult,
    TaskMergeReport, ERASURE_PROBE_RESIDUAL_PAYLOAD_COUNT_ZERO,
};
pub use explain::{asserted_relation, explain_pair, explain_poincare_pair, DepthRelation, GeometricExplanation};
pub use geodesic::{
    geodesic_length, geodesic_waypoints, poincare_to_lorentz_c1, product_geodesic_waypoints,
    radius,
};
pub use hierarchy::{
    ancestors_of, descendants_of, geometric_lca, is_ancestor, lca, resolve_effective_rules,
    resolve_effective_rules_with_strict_min, siblings_of, specificity_band, subtree_members,
    subtree_search, within_branch, HIERARCHY_EF,
};
pub use planner::{
    build_active_entity_alias_fst, canonicalize_fact_text, char_trigrams,
    link_query_entities_via_alias_fst, mmr_select, pack_memory_block_mmr, trigram_jaccard,
    AdaptiveEf, BandSource, BlocksRequest, BlocksResponse, IdentityCalibrator, MmrCandidate,
    Planner, QueryError, QueryPlan, RadiusCalibrator, RecallHit, RecallRequest, RecallResponse,
    Tier, DEFAULT_MMR_LAMBDA,
};
pub use restrict::{
    build_restriction, depth_at_radius, depth_band_restriction, in_restriction, query_sector,
    radial_band_to_depth_band,
};
