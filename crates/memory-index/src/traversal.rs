// Purpose: Deterministic base-layer (layer-0) RLNG candidate traversal with optional software
//          prefetch hints on x86_64.
// Architectural layer: crates/memory-index (query-time layer-0 traversal over `SegmentReader`).
// Provenance: Ported from `semantic/index/crates/geometer-index/src/traversal.rs` on 2026-12-07.
// Modifications: Switched Hamming distance from `geometer_storage::shared_surface::kernel::hamming`
//                to pure-Rust `memory_storage::shared_surface::math::hamming_u64`; exported
//                `search_layer0` (with `search_layer0_prefetched` alias) and handled `ef == 0`
//                and empty segments cleanly.

//! Deterministic base-layer (layer 0) RLNG traversal.
//!
//! Uses a two-phase neighbor expansion (software prefetch binary codes on x86_64, then compute
//! Hamming distances and speculatively prefetch promising Lorentz records within `1.2x` of the
//! current worst-kept candidate). Prefetching is a latency hint only and never alters the
//! deterministic candidate set or ordering.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use memory_storage::shared_surface::{math, SegmentReader};

use crate::rlng::graph::RlngGraph;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prefetch_read(ptr: *const u8) {
    // SAFETY: `_mm_prefetch` is a non-faulting architectural hint.
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn prefetch_read(_ptr: *const u8) {}

/// Candidates within this multiple of the current worst-kept distance receive a speculative
/// Lorentz-record prefetch hint.
const LORENTZ_PREFETCH_THRESHOLD: f32 = 1.2;

/// Deterministic base-layer (layer 0) greedy search returning up to `ef` nearest `(hamming, node)`
/// pairs in ascending `(distance, node)` order.
pub fn search_layer0(
    seg: &SegmentReader,
    graph: &RlngGraph,
    entry: u32,
    query_code: u64,
    ef: usize,
) -> Vec<(u32, u32)> {
    if ef == 0 || seg.n == 0 || graph.is_empty() {
        return Vec::new();
    }
    let mut visited: HashSet<u32> = HashSet::new();
    visited.insert(entry);
    let entry_dist = math::hamming_u64(query_code, seg.code(entry as usize));

    let mut frontier: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
    frontier.push(Reverse((entry_dist, entry)));
    let mut best: BinaryHeap<(u32, u32)> = BinaryHeap::new();
    best.push((entry_dist, entry));

    while let Some(Reverse((cdist, cnode))) = frontier.pop() {
        if best.len() >= ef {
            if let Some(&(worst_dist, _)) = best.peek() {
                if cdist > worst_dist {
                    break;
                }
            }
        }
        let neighbors = graph.neighbors(0, cnode);

        // Phase 1: prefetch binary codes for unvisited neighbors.
        for &nb in neighbors {
            if !visited.contains(&nb) {
                prefetch_read(seg.raw_ptr_at(seg.code_offset(nb as usize)));
            }
        }
        // Phase 2: evaluate Hamming distances and selectively prefetch promising Lorentz records.
        let worst_dist = best.peek().map(|&(d, _)| d);
        for &nb in neighbors {
            if visited.insert(nb) {
                let d = math::hamming_u64(query_code, seg.code(nb as usize));
                let should_add = best.len() < ef || worst_dist.is_some_and(|w| d < w);
                if should_add {
                    if let Some(w) = worst_dist {
                        if (d as f32) < (w as f32) * LORENTZ_PREFETCH_THRESHOLD {
                            prefetch_read(seg.raw_ptr_at(seg.lorentz_record_offset(nb as usize)));
                        }
                    } else {
                        prefetch_read(seg.raw_ptr_at(seg.lorentz_record_offset(nb as usize)));
                    }
                    if best.len() >= ef {
                        best.pop();
                    }
                    best.push((d, nb));
                    frontier.push(Reverse((d, nb)));
                }
            }
        }
    }
    best.into_sorted_vec()
}

/// Alias matching upstream `geometer-index` naming.
#[inline]
pub fn search_layer0_prefetched(
    seg: &SegmentReader,
    graph: &RlngGraph,
    entry: u32,
    query_code: u64,
    ef: usize,
) -> Vec<(u32, u32)> {
    search_layer0(seg, graph, entry, query_code, ef)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rlng::graph::{build_rlng_segment, BuildParams};
    use crate::rlng::layers::LayerAssignment;
    use memory_storage::shared_surface::{SegmentWriter, StorageRecord};

    const DIM: usize = 8;

    fn point(dir: &[f32], r: f32) -> Vec<f32> {
        let n = dir.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-9);
        dir.iter().map(|&x| x / n * r).collect()
    }

    fn seg_from(points: &[(u64, Vec<f32>)]) -> (SegmentReader, tempfile::TempDir) {
        let recs: Vec<StorageRecord> = points
            .iter()
            .map(|(id, p)| StorageRecord {
                id: *id,
                external_id: format!("ext_{id}"),
                tenant_id: "t_trav".to_string(),
                subject_id: None,
                plane: "world".to_string(),
                lorentz: math::poincare_to_lorentz_f32(p),
                euclid: vec![],
                payload_encrypted: vec![],
                tombstone: false,
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.gmsg");
        SegmentWriter::new(DIM, 0)
            .unwrap()
            .with_tenant_id("t_trav")
            .write_to_path(&path, &recs)
            .unwrap();
        (SegmentReader::open(&path).unwrap(), dir)
    }

    #[test]
    fn search_layer0_matches_construction_time_search_layer() {
        let a = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let pts: Vec<(u64, Vec<f32>)> = (0..24u64)
            .map(|i| {
                let mut dir = a;
                dir[1] = 0.05 * (i as f32 - 12.0);
                (i, point(&dir, 0.1 + 0.03 * i as f32))
            })
            .collect();
        let (seg, _d) = seg_from(&pts);
        let codes: Vec<u64> = (0..seg.n).map(|i| seg.code(i)).collect();
        let depth: Vec<f32> = (0..seg.n).map(|i| seg.depth(i)).collect();
        let params = BuildParams {
            m: 6,
            ef_construction: 16,
            assignment: LayerAssignment::RadialBand,
            branching_bins: 4,
        };
        let graph = build_rlng_segment(&codes, &depth, &params);

        let entry = graph.top_layer_nodes()[0];
        let query_code = seg.code(10);

        let via_prefetch = search_layer0(&seg, &graph, entry, query_code, 8);
        let via_plain = crate::rlng::graph::search_layer(
            &codes,
            graph.layer_adjacency(0),
            entry,
            query_code,
            8,
        );
        assert_eq!(via_prefetch, via_plain);
    }
}
