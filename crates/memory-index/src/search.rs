// Purpose: Single-segment RLNG search (`IndexedSegment`, `rlng_search`, `query_segment`) with
//          pure-Rust Lorentz/product re-ranking and exact brute-force fallback for small or
//          unindexed segments.
// Architectural layer: crates/memory-index (single-segment vector search over `SegmentReader`).
// Provenance: Ported from `semantic/index/crates/geometer-index/src/search.rs` and
//             `semantic/index/crates/geometer-index/src/indexed_segment.rs` on 2026-12-07.
// Modifications: Replaced `geometer_storage` FFI kernel calls and `OpenSegment` with pure-Rust
//                `memory_storage::shared_surface::{math, product_distance, SegmentReader, Anchors}`;
//                combined `IndexedSegment` here with cached lightweight metadata (`subject_id`,
//                `tenant_id`, `plane`, `external_id`) for O(1) query-time erasure/tenant checks;
//                added deterministic `(score, id)` tie-breaking and brute-force fallback for
//                empty/small graphs.

//! Single-segment RLNG search and [`IndexedSegment`] container.
//!
//! Search proceeds by:
//! 1. Selecting the Hamming-nearest entry point among the sparse top layer.
//! 2. Greedy single-nearest-neighbor descent through upper layers `max_level..=1`.
//! 3. Deterministic base-layer candidate search ([`crate::traversal::search_layer0`]).
//! 4. Exact Lorentz / product-manifold re-rank via [`product_distance`].
//!
//! Segments with empty or small graphs automatically fall back to exact brute-force Lorentz
//! scanning so every segment is always queryable.

use std::sync::Arc;

use memory_storage::shared_surface::{math, product_distance, Anchors, Hit, SegmentReader};

use crate::rlng::codec;
use crate::rlng::graph::{build_rlng_from_segment, BuildParams, RlngGraph};
use crate::traversal::search_layer0;

/// Segments with at most this many records use exact brute-force scanning directly.
pub const BRUTE_FALLBACK_THRESHOLD: usize = 4;

/// A memory-mapped `GMSG` segment paired with its calibration [`Anchors`], decoded/built
/// [`RlngGraph`], and cached per-record metadata for zero-allocation query-time filtering.
#[derive(Clone)]
pub struct IndexedSegment {
    reader: Arc<SegmentReader>,
    anchors: Anchors,
    graph: RlngGraph,
    subjects: Vec<Option<String>>,
    tenants: Vec<String>,
    planes: Vec<String>,
    external_ids: Vec<String>,
}

impl std::fmt::Debug for IndexedSegment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexedSegment")
            .field("n", &self.reader.n)
            .field("dim", &self.reader.dim)
            .field("euclid_dim", &self.reader.euclid_dim)
            .field("graph_n", &self.graph.n())
            .field("graph_layers", &self.graph.num_layers())
            .finish()
    }
}

impl IndexedSegment {
    /// Open/prepare a segment for serving: decodes embedded Section-3 RLNG bytes when present
    /// and valid, or builds an in-memory RLNG graph using `params` otherwise.
    pub fn new(reader: Arc<SegmentReader>, params: &BuildParams) -> Self {
        let anchors = reader.anchors().clone();
        let graph = reader
            .hnsw()
            .and_then(|bytes| codec::decode(bytes).ok())
            .filter(|g| g.n() == reader.n)
            .unwrap_or_else(|| build_rlng_from_segment(&reader, &anchors, params));
        Self::from_parts(reader, anchors, graph)
    }

    /// Construct an [`IndexedSegment`] from an explicit reader, anchor matrix, and RLNG graph.
    pub fn from_parts(reader: Arc<SegmentReader>, anchors: Anchors, graph: RlngGraph) -> Self {
        let mut subjects = Vec::with_capacity(reader.n);
        let mut tenants = Vec::with_capacity(reader.n);
        let mut planes = Vec::with_capacity(reader.n);
        let mut external_ids = Vec::with_capacity(reader.n);
        for i in 0..reader.n {
            if let Ok(rec) = reader.record(i) {
                subjects.push(rec.subject_id);
                tenants.push(rec.tenant_id);
                planes.push(rec.plane);
                external_ids.push(rec.external_id);
            } else {
                subjects.push(None);
                tenants.push(String::new());
                planes.push(String::new());
                external_ids.push(String::new());
            }
        }
        Self {
            reader,
            anchors,
            graph,
            subjects,
            tenants,
            planes,
            external_ids,
        }
    }

    /// Prepare a segment without a graph (forces brute-force fallback on queries).
    pub fn without_graph(reader: Arc<SegmentReader>) -> Self {
        let anchors = reader.anchors().clone();
        Self::from_parts(reader, anchors, RlngGraph::empty(0))
    }

    /// Borrow the underlying [`SegmentReader`].
    #[inline]
    pub fn reader(&self) -> &SegmentReader {
        &self.reader
    }

    /// Borrow the `Arc<SegmentReader>`.
    #[inline]
    pub fn reader_arc(&self) -> &Arc<SegmentReader> {
        &self.reader
    }

    /// Borrow the segment's [`Anchors`].
    #[inline]
    pub fn anchors(&self) -> &Anchors {
        &self.anchors
    }

    /// Borrow the segment's [`RlngGraph`].
    #[inline]
    pub fn graph(&self) -> &RlngGraph {
        &self.graph
    }

    /// True if the graph covers all live/tombstoned records in `reader` and is non-empty.
    #[inline]
    pub fn has_usable_graph(&self) -> bool {
        self.reader.n > 0 && self.graph.n() == self.reader.n
    }

    /// Cached optional `subject_id` for local index `i`.
    #[inline]
    pub fn subject(&self, i: usize) -> Option<&str> {
        self.subjects.get(i).and_then(|s| s.as_deref())
    }

    /// Cached `tenant_id` for local index `i`.
    #[inline]
    pub fn tenant(&self, i: usize) -> &str {
        self.tenants.get(i).map_or("", String::as_str)
    }

    /// Cached epistemic `plane` for local index `i`.
    #[inline]
    pub fn plane(&self, i: usize) -> &str {
        self.planes.get(i).map_or("", String::as_str)
    }

    /// Cached `external_id` for local index `i`.
    #[inline]
    pub fn external_id(&self, i: usize) -> &str {
        self.external_ids.get(i).map_or("", String::as_str)
    }

    /// Return all numeric record IDs belonging to `(tenant_id, subject_id)` in this segment.
    pub fn record_ids_for_subject(&self, tenant_id: &str, subject_id: &str) -> Vec<u64> {
        (0..self.reader.n)
            .filter(|&i| self.tenant(i) == tenant_id && self.subject(i) == Some(subject_id))
            .map(|i| self.reader.id(i))
            .collect()
    }
}

/// Nearest top-layer node to `query_code` by Hamming distance (ties broken by local index).
pub fn select_entry_point(graph: &RlngGraph, seg: &SegmentReader, query_code: u64) -> u32 {
    graph
        .top_layer_nodes()
        .into_iter()
        .min_by_key(|&node| (math::hamming_u64(query_code, seg.code(node as usize)), node))
        .expect("top layer is never empty for a non-trivial graph")
}

/// Greedy single-nearest-neighbor descent through layers `[1, graph.max_level()]`.
pub(crate) fn descend_to_layer1(
    seg: &SegmentReader,
    graph: &RlngGraph,
    entry: u32,
    query_code: u64,
) -> u32 {
    let mut cur = entry;
    let mut cur_dist = math::hamming_u64(query_code, seg.code(cur as usize));
    for layer in (1..=graph.max_level() as usize).rev() {
        loop {
            let mut moved = false;
            for &nb in graph.neighbors(layer, cur) {
                let d = math::hamming_u64(query_code, seg.code(nb as usize));
                if d < cur_dist {
                    cur = nb;
                    cur_dist = d;
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
    }
    cur
}

/// Sort hits deterministically: ascending distance score, ties broken ascending by `id`.
#[inline]
pub(crate) fn sort_and_truncate_hits(hits: &mut Vec<Hit>, k: usize) {
    hits.sort_unstable_by(|a, b| a.score.total_cmp(&b.score).then_with(|| a.id.cmp(&b.id)));
    hits.truncate(k);
}

/// Pure-hyperbolic RLNG search over a single segment whose graph is already built.
pub fn rlng_search(
    seg: &SegmentReader,
    anchors: &Anchors,
    graph: &RlngGraph,
    query_lorentz: &[f32],
    ef: usize,
    k: usize,
) -> Vec<Hit> {
    rlng_search_product(seg, anchors, graph, query_lorentz, &[], ef, k)
}

/// Product-manifold RLNG search over a single segment whose graph is already built.
pub fn rlng_search_product(
    seg: &SegmentReader,
    anchors: &Anchors,
    graph: &RlngGraph,
    query_lorentz: &[f32],
    query_euclid: &[f32],
    ef: usize,
    k: usize,
) -> Vec<Hit> {
    if seg.n == 0 || graph.is_empty() || k == 0 {
        return Vec::new();
    }
    let query_poincare = math::lorentz_to_poincare_f32(query_lorentz);
    let query_code = anchors.encode_product(&query_poincare, query_euclid);

    let entry = select_entry_point(graph, seg, query_code);
    let base_entry = if graph.max_level() > 0 {
        descend_to_layer1(seg, graph, entry, query_code)
    } else {
        entry
    };

    let candidates = search_layer0(seg, graph, base_entry, query_code, ef.max(k));

    let mut hits: Vec<Hit> = candidates
        .into_iter()
        .filter(|&(_, node)| !seg.is_tombstoned(node as usize))
        .map(|(_, node)| {
            let li = node as usize;
            let cand = seg.lorentz(li);
            let cand_euclid = seg.euclid(li);
            Hit {
                id: seg.id(li),
                score: product_distance(query_lorentz, query_euclid, &cand, &cand_euclid),
            }
        })
        .collect();
    sort_and_truncate_hits(&mut hits, k);
    hits
}

/// Exact brute-force scan over all live (non-tombstoned) records in `seg`.
pub fn brute_search_segment_product(
    seg: &SegmentReader,
    query_lorentz: &[f32],
    query_euclid: &[f32],
    k: usize,
) -> Vec<Hit> {
    if seg.n == 0 || k == 0 {
        return Vec::new();
    }
    let mut hits: Vec<Hit> = (0..seg.n)
        .filter(|&i| !seg.is_tombstoned(i))
        .map(|i| {
            let cand = seg.lorentz(i);
            let cand_euclid = seg.euclid(i);
            Hit {
                id: seg.id(i),
                score: product_distance(query_lorentz, query_euclid, &cand, &cand_euclid),
            }
        })
        .collect();
    sort_and_truncate_hits(&mut hits, k);
    hits
}

/// Single-segment pure-hyperbolic query using RLNG with automatic brute fallback when the
/// segment is small or its graph is empty.
pub fn query_segment(seg: &IndexedSegment, query_lorentz: &[f32], ef: usize, k: usize) -> Vec<Hit> {
    query_segment_product(seg, query_lorentz, &[], ef, k)
}

/// Single-segment product-manifold query using RLNG with automatic brute fallback when the
/// segment is small or its graph is empty.
pub fn query_segment_product(
    seg: &IndexedSegment,
    query_lorentz: &[f32],
    query_euclid: &[f32],
    ef: usize,
    k: usize,
) -> Vec<Hit> {
    if seg.reader.n == 0 || k == 0 {
        return Vec::new();
    }
    if !seg.has_usable_graph() || seg.reader.n <= BRUTE_FALLBACK_THRESHOLD {
        return brute_search_segment_product(seg.reader(), query_lorentz, query_euclid, k);
    }
    rlng_search_product(
        seg.reader(),
        seg.anchors(),
        seg.graph(),
        query_lorentz,
        query_euclid,
        ef,
        k,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rlng::layers::LayerAssignment;
    use memory_storage::shared_surface::{SegmentWriter, StorageRecord};

    const DIM: usize = 12;

    fn point(dir: &[f32], r: f32) -> Vec<f32> {
        let n = dir.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-9);
        dir.iter().map(|&x| x / n * r).collect()
    }

    fn hierarchical_corpus() -> Vec<(u64, Vec<f32>)> {
        let mut e = vec![0.0f32; DIM];
        e[0] = 1.0;
        let mut f = vec![0.0f32; DIM];
        f[1] = 1.0;
        let branches = [e, f];
        let mut pts = Vec::new();
        let mut id = 0u64;
        for (bi, b) in branches.iter().enumerate() {
            let jitter_dim = 2 + (bi % (DIM - 2));
            for (ri, &r) in [0.1f32, 0.3, 0.5, 0.65, 0.75, 0.85, 0.9, 0.93, 0.95, 0.97]
                .iter()
                .enumerate()
            {
                let mut dir = b.clone();
                dir[jitter_dim] = 0.05 * (ri as f32 - 4.5);
                pts.push((id, point(&dir, r)));
                id += 1;
            }
        }
        pts
    }

    fn write_indexed_segment(
        points: &[(u64, Vec<f32>)],
        embed_graph: bool,
        assignment: LayerAssignment,
    ) -> (IndexedSegment, tempfile::TempDir) {
        let anchors = Anchors::generate(DIM, 48, 9);
        let recs: Vec<StorageRecord> = points
            .iter()
            .map(|(id, p)| StorageRecord {
                id: *id,
                external_id: format!("ext_{id}"),
                tenant_id: "t_search".to_string(),
                subject_id: Some(format!("subj_{}", id % 3)),
                plane: "world".to_string(),
                lorentz: math::poincare_to_lorentz_f32(p),
                euclid: vec![],
                payload_encrypted: vec![],
                tombstone: false,
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.gmsg");
        let params = BuildParams {
            m: 6,
            ef_construction: 32,
            assignment,
            branching_bins: 4,
        };
        let mut writer = SegmentWriter::new(DIM, 0)
            .unwrap()
            .with_anchors(anchors.clone())
            .with_tenant_id("t_search");
        if embed_graph {
            let codes: Vec<u64> = points.iter().map(|(_, p)| anchors.encode(p)).collect();
            let depth: Vec<f32> = points
                .iter()
                .map(|(_, p)| memory_storage::shared_surface::depth_from_poincare(p))
                .collect();
            let g = crate::rlng::graph::build_rlng_segment(&codes, &depth, &params);
            writer = writer.with_hnsw(codec::encode(&g));
        }
        writer.write_to_path(&path, &recs).unwrap();
        let reader = Arc::new(SegmentReader::open(&path).unwrap());
        let indexed = if embed_graph {
            IndexedSegment::new(reader, &params)
        } else {
            IndexedSegment::without_graph(reader)
        };
        (indexed, dir)
    }

    #[test]
    fn rlng_search_finds_the_query_point_itself() {
        let pts = hierarchical_corpus();
        let (seg, _d) = write_indexed_segment(&pts, true, LayerAssignment::RadialBand);
        let q = math::poincare_to_lorentz_f32(&pts[7].1);
        let hits = query_segment(&seg, &q, 32, 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].id, 7);
    }

    #[test]
    fn empty_graph_falls_back_to_brute_force_exact_search() {
        let pts = hierarchical_corpus();
        let (seg, _d) = write_indexed_segment(&pts, false, LayerAssignment::RadialBand);
        assert!(!seg.has_usable_graph());
        let q = math::poincare_to_lorentz_f32(&pts[3].1);
        let hits = query_segment(&seg, &q, 32, 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].id, 3);
    }
}
