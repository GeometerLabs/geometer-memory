// Purpose: Module root for RLNG radial-band layering, graph construction, and binary codec.
// Architectural layer: crates/memory-index (RLNG graph subsystem).
// Provenance: Ported from `semantic/index/crates/geometer-index/src/rlng/mod.rs` on 2026-12-07.
// Modifications: Exported `build_rlng_from_segment` and `build_rlng_segment` alongside core types.

//! RLNG (Radial-Layered Navigable Graph) subsystem: radial-band layer assignment,
//! batch Hamming HNSW construction, and `RLNG` v1 binary CSR codec.

pub mod codec;
pub mod graph;
pub mod layers;

pub use codec::{decode, encode, DecodeError, RLNG_CODEC_VERSION, RLNG_MAGIC};
pub use graph::{build_rlng_from_segment, build_rlng_segment, BuildParams, RlngGraph};
pub use layers::{
    assign_layer_radial, compute_boundaries, estimate_branching, random_level_draw,
    spread_from_depth, target_layer_count, LayerAssignment, SplitMix64Handle,
};
