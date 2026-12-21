// Purpose: Public module exports and `shared_surface` seam for `memory-storage`.
// Architectural layer: crates/memory-storage (pure-Rust storage engine; depends ONLY on `memory-core` and `geometerdb-storage`).
// Provenance: Ported from `semantic/storage/crates/geometer-storage/src/lib.rs` on 2026-12-07.
// Modifications: Re-exports open `crypto` and `error` from `geometerdb-storage` as single source of
//                truth while keeping proprietary Lorentz/WAL/segment/compaction/manifest modules local.

//! `memory-storage`: pure-Rust Lorentz (`c = 1.0`) storage engine for Geometer Memory.
//!
//! Provides:
//! - [`crypto`]: per-subject HKDF-SHA256 + AES-256-GCM envelope encryption & key-wrapping erasure (via `geometerdb-storage`)
//! - [`error`]: unified [`StorageError`] and [`Result`] (via `geometerdb-storage`)
//! - [`math`]: pure-Rust replacement for the 15 `geometer-kernel` math primitives (`c = 1.0`)
//! - [`lorentz`]: boundary-stable horospherical depth, Busemann, Minkowski inner, product distance
//! - [`calib`]: manifold prescription parser and strict `c = 1.0` [`EngineGeometryConfig`]
//! - [`wal`]: `GMWL` v1 CRC32-framed write-ahead log with automatic torn-tail truncation
//! - [`segment`]: 64-byte-aligned `GMSG` v1 mmap segments with SHA-256 checksums & T4 [`TenantStorage`]
//! - [`compact`]: drift-checking compaction with physical erasure of tombstones and erased subjects
//! - [`operators`]: entailment-cone and hierarchy brute-scan operators over [`SegmentReader`]
//! - [`lance_manifest`]: versioned columnar snapshot manifest aligned with `memory_snapshot_id`

pub use geometerdb_storage::crypto;

pub mod anchors;
pub mod calib;
pub mod compact;
pub mod error;
pub mod lance_manifest;
pub mod lorentz;
pub mod math;
pub mod operators;
pub mod rng;
pub mod segment;
pub mod wal;

pub use anchors::{AnchorScheme, Anchors};
pub use calib::{
    load_prescription, parse_manifold, ComponentKind, EngineGeometryConfig, ManifoldComponent,
    Prescription,
};
pub use compact::{
    check_calibration_drift, compact_segments, compact_tenant_storage, drift_over,
    needs_compaction, CompactionOutcome, DRIFT_FLOOR, TOMBSTONE_COMPACT_FRACTION,
};
pub use crypto::{
    derive_subject_key, open_payload, seal_payload, seal_payload_with_nonce, unwrap_subject_key,
    wrap_subject_key, wrap_subject_key_with_nonce, CryptoError, EnvelopeAad, SubjectCiphertext,
    SubjectKey, WrappedSubjectKey, ENVELOPE_VERSION,
};
pub use error::{Result, Result as StorageResult, StorageError};
pub use lance_manifest::{
    export_snapshot_manifest, load_and_verify_manifest, reload_records_from_manifest,
    ColumnSchema, ColumnarShardExport, ColumnarShardPayload, LanceSnapshotManifest,
    SegmentManifestEntry,
};
pub use operators::{
    ancestors_of, cone_query, descendants_of, lca, radius_from_depth, siblings_of, subtree_search,
    ConeDirection, Hit, DEFAULT_APERTURE_K,
};
pub use rng::SplitMix64;
pub use segment::{
    lorentz_stride_floats, record_stride_floats, validate_tenant_id, SegmentReader, SegmentWriter,
    StorageRecord, TenantStorage,
};
pub use wal::{Lsn, Wal, WalEntry};

/// Clean downstream seam for `memory-index` (matching `semantic/storage`'s `shared_surface`).
///
/// Downstream index crates should import storage segment accessors, hierarchy operators,
/// pure-Rust hyperbolic math, and deterministic PRNG exclusively through this module.
pub mod shared_surface {
    pub use crate::anchors::{AnchorScheme, Anchors};
    pub use crate::lorentz::{
        angular_distance, busemann_depth, depth_from_poincare, minkowski_inner,
        null_vector_from_dir, poincare_norm_sq, product_distance,
    };
    pub use crate::math;
    pub use crate::operators::{
        self, ancestors_of, cone_query, descendants_of, lca, radius_from_depth, siblings_of,
        subtree_search, ConeDirection, Hit, DEFAULT_APERTURE_K,
    };
    pub use crate::rng::SplitMix64;
    pub use crate::segment::{
        lorentz_stride_floats, record_stride_floats, SegmentReader, SegmentWriter, StorageRecord,
        TenantStorage,
    };
}
