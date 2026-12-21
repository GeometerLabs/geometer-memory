// Purpose: RLNG batch graph construction (Hamming HNSW insertion + diversity heuristic over
//          pure-Rust `memory_storage::shared_surface` primitives).
// Architectural layer: crates/memory-index (pure-Rust RLNG graph construction).
// Provenance: Ported from `semantic/index/crates/geometer-index/src/rlng/graph.rs` on 2026-12-07.
// Modifications: Replaced `geometer_storage::shared_surface::kernel::hamming` with pure-Rust
//                `memory_storage::shared_surface::math::hamming_u64`; added
//                `build_rlng_from_segment(&SegmentReader, &Anchors, &BuildParams)` and
//                deterministic tie-breaking in neighbor selection.

//! RLNG batch construction: standard HNSW insertion and within-layer diversity
//! heuristic over 64-bit binary (Hamming) codes, replacing the random level draw
//! with [`super::layers::assign_layer_radial`].

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use memory_storage::shared_surface::{math, Anchors, SegmentReader};

use super::layers::{
    assign_layer_radial, compute_boundaries, estimate_branching, random_level_draw,
    spread_from_depth, target_layer_count, LayerAssignment, SplitMix64Handle,
};

/// Construction tunables for RLNG graph building.
#[derive(Debug, Clone, Copy)]
pub struct BuildParams {
    pub m: usize,
    pub ef_construction: usize,
    pub assignment: LayerAssignment,
    /// Bin count for `layers::estimate_branching`'s histogram (ignored under
    /// `LayerAssignment::RandomDraw`).
    pub branching_bins: usize,
}

impl Default for BuildParams {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 100,
            assignment: LayerAssignment::RadialBand,
            branching_bins: 12,
        }
    }
}

/// A batch-built, immutable RLNG graph over one segment's vectors, addressed
/// by local index (`0..n`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RlngGraph {
    n: usize,
    m: usize,
    num_layers: usize,
    node_levels: Vec<u8>,
    /// `adjacency[layer][node]` = neighbor local-indices at that layer.
    adjacency: Vec<Vec<Vec<u32>>>,
}

impl RlngGraph {
    /// Construct an empty graph (`n == 0`).
    pub fn empty(m: usize) -> Self {
        Self {
            n: 0,
            m,
            num_layers: 1,
            node_levels: Vec::new(),
            adjacency: vec![Vec::new()],
        }
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn m(&self) -> usize {
        self.m
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn node_level(&self, i: usize) -> u8 {
        self.node_levels[i]
    }

    pub fn max_level(&self) -> u8 {
        self.node_levels.iter().copied().max().unwrap_or(0)
    }

    pub fn neighbors(&self, layer: usize, node: u32) -> &[u32] {
        &self.adjacency[layer][node as usize]
    }

    /// The full adjacency list for one layer — test-only reference for `traversal.rs` parity checks.
    #[cfg(test)]
    pub(crate) fn layer_adjacency(&self, layer: usize) -> &[Vec<u32>] {
        &self.adjacency[layer]
    }

    /// All nodes present at the top (sparsest) layer.
    pub fn top_layer_nodes(&self) -> Vec<u32> {
        let max_level = self.max_level();
        (0..self.n as u32)
            .filter(|&i| self.node_levels[i as usize] == max_level)
            .collect()
    }

    /// Construct directly from decoded parts (`codec.rs`).
    pub(crate) fn from_parts(
        n: usize,
        m: usize,
        num_layers: usize,
        node_levels: Vec<u8>,
        adjacency: Vec<Vec<Vec<u32>>>,
    ) -> Self {
        Self {
            n,
            m,
            num_layers,
            node_levels,
            adjacency,
        }
    }
}

/// Greedy best-first search within one layer, starting from `entry`, keeping up to `ef`
/// nearest candidates to `query_code` by Hamming distance.
/// Returns `(distance, node)` pairs in ascending `(distance, node)` order.
pub(crate) fn search_layer(
    codes: &[u64],
    layer_adj: &[Vec<u32>],
    entry: u32,
    query_code: u64,
    ef: usize,
) -> Vec<(u32, u32)> {
    if ef == 0 || codes.is_empty() {
        return Vec::new();
    }
    let mut visited: HashSet<u32> = HashSet::new();
    visited.insert(entry);
    let entry_dist = math::hamming_u64(query_code, codes[entry as usize]);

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
        for &nb in &layer_adj[cnode as usize] {
            if visited.insert(nb) {
                let d = math::hamming_u64(query_code, codes[nb as usize]);
                let should_add = best.len() < ef || best.peek().is_some_and(|&(w, _)| d < w);
                if should_add {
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

/// Diversity-aware neighbor selection (Malkov–Yashunin heuristic).
fn select_neighbors_heuristic(codes: &[u64], candidates: Vec<(u32, u32)>, m: usize) -> Vec<u32> {
    let mut sorted = candidates;
    sorted.sort_unstable_by_key(|&(d, node)| (d, node));
    let mut selected: Vec<u32> = Vec::with_capacity(m.min(sorted.len()));
    for &(dist_to_query, cand) in &sorted {
        if selected.len() >= m {
            break;
        }
        let dominated = selected.iter().any(|&sel| {
            math::hamming_u64(codes[cand as usize], codes[sel as usize]) < dist_to_query
        });
        if !dominated {
            selected.push(cand);
        }
    }
    selected
}

/// Batch-build an RLNG graph directly from a [`SegmentReader`] and calibration [`Anchors`].
///
/// Reuses the segment's pre-quantized binary codes when `anchors == seg.anchors()`, or
/// re-encodes each record's Poincaré + Euclidean coordinates using `anchors` otherwise.
pub fn build_rlng_from_segment(
    seg: &SegmentReader,
    anchors: &Anchors,
    params: &BuildParams,
) -> RlngGraph {
    let same_anchors = anchors == seg.anchors();
    let mut codes = Vec::with_capacity(seg.n);
    let mut depth = Vec::with_capacity(seg.n);
    for i in 0..seg.n {
        let code = if same_anchors {
            seg.code(i)
        } else {
            let p = math::lorentz_to_poincare_f32(&seg.lorentz(i));
            let e = seg.euclid(i);
            anchors.encode_product(&p, &e)
        };
        codes.push(code);
        depth.push(seg.depth(i));
    }
    build_rlng_segment(&codes, &depth, params)
}

/// Batch-build an RLNG graph from binary codes and horospherical depth values.
pub fn build_rlng_segment(codes: &[u64], depth: &[f32], params: &BuildParams) -> RlngGraph {
    let n = codes.len();
    assert_eq!(depth.len(), n, "codes and depth must be the same length");
    if n == 0 {
        return RlngGraph::empty(params.m);
    }

    let (node_levels, num_layers): (Vec<u8>, usize) = match params.assignment {
        LayerAssignment::RadialBand => {
            let spread: Vec<f32> = depth.iter().map(|&d| spread_from_depth(d)).collect();
            let branching = estimate_branching(&spread, params.branching_bins);
            let target_layers = target_layer_count(n, branching).max(1);
            let boundaries = compute_boundaries(&spread, target_layers, branching);
            let levels: Vec<u8> = spread
                .iter()
                .map(|&s| assign_layer_radial(s, &boundaries))
                .collect();
            (levels, target_layers)
        }
        LayerAssignment::RandomDraw { m, seed } => {
            let mut rng = SplitMix64Handle::new(seed);
            let levels: Vec<u8> = (0..n).map(|_| random_level_draw(&mut rng, m)).collect();
            let num_layers = levels.iter().copied().max().unwrap_or(0) as usize + 1;
            (levels, num_layers)
        }
    };

    // Insertion order: highest assigned level first (ties by index).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| node_levels[b].cmp(&node_levels[a]).then(a.cmp(&b)));

    let mut adjacency: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); n]; num_layers];
    let mut entry_point: Option<u32> = None;
    let mut entry_level: u8 = 0;

    for &idx in &order {
        let idx_u32 = idx as u32;
        let level = node_levels[idx];
        let Some(mut cur) = entry_point else {
            entry_point = Some(idx_u32);
            entry_level = level;
            continue;
        };

        // Coarse greedy descent from entry_level down to level + 1.
        let mut cur_dist = math::hamming_u64(codes[idx], codes[cur as usize]);
        for l in ((level as usize + 1)..=(entry_level as usize)).rev() {
            loop {
                let mut moved = false;
                for &nb in &adjacency[l][cur as usize] {
                    let d = math::hamming_u64(codes[idx], codes[nb as usize]);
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

        // From min(level, entry_level) down to 0: ef-search, heuristic select, link both ways.
        let start_layer = level.min(entry_level) as usize;
        for l in (0..=start_layer).rev() {
            let candidates = search_layer(
                codes,
                &adjacency[l],
                cur,
                codes[idx],
                params.ef_construction.max(params.m),
            );
            let selected = select_neighbors_heuristic(codes, candidates, params.m);
            for &nb in &selected {
                adjacency[l][idx].push(nb);
                adjacency[l][nb as usize].push(idx_u32);
                if adjacency[l][nb as usize].len() > params.m {
                    let nb_code = codes[nb as usize];
                    let cand: Vec<(u32, u32)> = adjacency[l][nb as usize]
                        .iter()
                        .map(|&c| (math::hamming_u64(nb_code, codes[c as usize]), c))
                        .collect();
                    adjacency[l][nb as usize] = select_neighbors_heuristic(codes, cand, params.m);
                }
            }
            if let Some(&best) = selected.first() {
                cur = best;
            }
        }
    }

    RlngGraph {
        n,
        m: params.m,
        num_layers,
        node_levels,
        adjacency,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memory_storage::shared_surface::{SegmentWriter, StorageRecord};

    fn hierarchical_codes(n_per_branch: usize) -> (Vec<u64>, Vec<f32>) {
        let branches: [u64; 4] = [0b0000_0000, 0b0000_1111, 0b1111_0000, 0b1111_1111];
        let mut codes = Vec::new();
        let mut depth = Vec::new();
        for &b in &branches {
            codes.push(b);
            depth.push(-0.1); // spread = 0.1, broad
        }
        for &b in &branches {
            for i in 0..n_per_branch {
                let leaf = b ^ ((i as u64 + 1) & 0b11);
                codes.push(leaf);
                depth.push(-2.0); // spread = 2.0, specific/deep
            }
        }
        (codes, depth)
    }

    #[test]
    fn radial_band_graph_puts_broad_nodes_in_the_top_layer() {
        let (codes, depth) = hierarchical_codes(8);
        let params = BuildParams {
            m: 8,
            ef_construction: 32,
            assignment: LayerAssignment::RadialBand,
            branching_bins: 4,
        };
        let g = build_rlng_segment(&codes, &depth, &params);
        assert!(g.num_layers() >= 2);
        let max_level = g.max_level();
        for i in 0..4 {
            assert_eq!(g.node_level(i), max_level);
        }
        let leaves_at_top = (4..codes.len())
            .filter(|&i| g.node_level(i) == max_level)
            .count();
        assert!(leaves_at_top < codes.len() - 4);
    }

    #[test]
    fn every_node_has_at_least_one_neighbor_and_respects_m_cap() {
        let (codes, depth) = hierarchical_codes(10);
        let m = 5;
        let params = BuildParams {
            m,
            ef_construction: 32,
            assignment: LayerAssignment::RadialBand,
            branching_bins: 4,
        };
        let g = build_rlng_segment(&codes, &depth, &params);
        for i in 0..codes.len() {
            assert!(!g.neighbors(0, i as u32).is_empty());
        }
        for layer in 0..g.num_layers() {
            for i in 0..codes.len() {
                assert!(g.neighbors(layer, i as u32).len() <= m);
            }
        }
    }

    #[test]
    fn build_rlng_from_segment_works_over_gmsg_reader() {
        let dim = 8;
        let recs: Vec<StorageRecord> = (0..16u64)
            .map(|i| {
                let mut p = vec![0.0f32; dim];
                p[0] = 0.1 + 0.04 * i as f32;
                p[1] = 0.03 * ((i % 4) as f32 - 1.5);
                StorageRecord {
                    id: i,
                    external_id: format!("ext_{i}"),
                    tenant_id: "t_graph".to_string(),
                    subject_id: None,
                    plane: "world".to_string(),
                    lorentz: math::poincare_to_lorentz_f32(&p),
                    euclid: vec![],
                    payload_encrypted: vec![],
                    tombstone: false,
                }
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("g.gmsg");
        SegmentWriter::new(dim, 0)
            .unwrap()
            .with_tenant_id("t_graph")
            .write_to_path(&path, &recs)
            .unwrap();
        let reader = SegmentReader::open(&path).unwrap();
        let graph = build_rlng_from_segment(&reader, reader.anchors(), &BuildParams::default());
        assert_eq!(graph.n(), 16);
        for i in 0..16u32 {
            assert!(!graph.neighbors(0, i).is_empty());
        }
    }

    #[test]
    fn empty_segment_builds_a_trivial_graph() {
        let g = build_rlng_segment(&[], &[], &BuildParams::default());
        assert_eq!(g.n(), 0);
        assert!(g.is_empty());
        assert_eq!(g.num_layers(), 1);
    }
}
