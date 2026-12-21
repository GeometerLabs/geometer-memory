// Purpose: Public module exports for `memory-index` (proprietary RLNG graph index, filter-aware
//          traversal, and multi-tenant serving layered over open `geometerdb-index` BM25,
//          AliasFst, and atomic `ErasedSubjects`).
// Architectural layer: crates/memory-index (depends ONLY on `memory-core`, `memory-storage`, and
//                      `geometerdb-index`; zero SQL, server, tokio, or CLI).

//! `memory-index`: proprietary RLNG radial-layered navigable graph index and filter-aware
//! pre-restricted hyperbolic traversal layered over open `geometerdb-index` BM25, AliasFst, and
//! atomic subject erasure mask for Geometer Memory.
//!
//! Modules:
//! - [`alias_fst`]: pure-Rust compressed minimal acyclic [`AliasFst`] + Levenshtein-1 matcher (via `geometerdb-index`)
//! - [`erased`]: thread-safe atomic [`ErasedSubjects`] tombstone mask + O(1) [`SubjectBitmap`] (via `geometerdb-index`)
//! - [`bm25`]: pure-Rust deterministic Okapi BM25 (`k1 = 1.2`, `b = 0.75`) with scoped candidate filtering & physical purge (via `geometerdb-index`)
//! - [`rlng`]: radial-band layering (`L - 1 - k`), Hamming HNSW construction, and `RLNG` v1 codec
//! - [`traversal`]: deterministic base-layer (`search_layer0`) traversal
//! - [`search`]: [`IndexedSegment`], `rlng_search`, and `query_segment` with brute fallback
//! - [`filter`]: pre-restricted selectivity estimation, `LazyAcorn` / `EligibilityBitmap` /
//!   `BruteForceHamming` strategies, and `ErasedSubjects` gating
//! - [`serve`]: [`TenantIndex`], [`MultiTenantIndex`], immediate-visibility hot buffer, subject
//!   purge, and RLNG-accelerated hierarchy operators

pub use geometerdb_index::{alias_fst, bm25, erased};

pub mod filter;
pub mod rlng;
pub mod search;
pub mod serve;
pub mod traversal;

pub use alias_fst::{
    normalize_alias, AliasFst, AliasFstBuilder, AliasFstError, ALIAS_FST_MAGIC, ALIAS_FST_VERSION,
};
pub use bm25::{tokenize, Bm25Doc, Bm25DocMeta, Bm25Hit, Bm25Index, BM25_B, BM25_K1};
pub use erased::{ErasedSubjects, SubjectBitmap};
pub use filter::{
    all_eligible, estimate_selectivity, lazy_acorn_search, query_segment_filtered,
    query_segment_filtered_product, restricted_population, select_filter_strategy, AngularSector,
    FilterStrategy, Restriction,
};
pub use rlng::{
    assign_layer_radial, build_rlng_from_segment, build_rlng_segment, compute_boundaries, decode,
    encode, estimate_branching, random_level_draw, spread_from_depth, target_layer_count,
    BuildParams, DecodeError, LayerAssignment, RlngGraph, SplitMix64Handle, RLNG_CODEC_VERSION,
    RLNG_MAGIC,
};
pub use search::{
    brute_search_segment_product, query_segment, query_segment_product, rlng_search,
    rlng_search_product, select_entry_point, IndexedSegment, BRUTE_FALLBACK_THRESHOLD,
};
pub use serve::{
    ancestors_of, cone_query, descendants_of, siblings_of, subtree_search, HotVectorRecord,
    MultiTenantIndex, PurgeStats, TenantIndex,
};
pub use traversal::{search_layer0, search_layer0_prefetched};
