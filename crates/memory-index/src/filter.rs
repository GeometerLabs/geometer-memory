// Purpose: Filter-aware pre-restricted vector traversal (`estimate_selectivity`, `FilterStrategy`,
//          `lazy_acorn_search`, `query_segment_filtered`) enforcing geometric pre-restrictions,
//          caller eligibility predicates, tenant isolation, and immediate `ErasedSubjects` masking.
// Architectural layer: crates/memory-index (filtered single-segment traversal; zero SQL/tokio).
// Provenance: Ported from `semantic/index/crates/geometer-index/src/filter.rs` and selectivity
//             types from `semantic/storage/crates/geometer-storage/src/query.rs` on 2026-12-07.
// Modifications: Replaced `geometer_storage` FFI kernel and `OpenSegment` with pure-Rust
//                `memory_storage::shared_surface` + `IndexedSegment`; integrated `ErasedSubjects`
//                (both string subject set and O(1) `SubjectBitmap`) and `bitvec` eligibility
//                bitmap execution directly into pre-restriction filtering.

//! Pre-restricted filter-aware traversal over [`IndexedSegment`].
//!
//! Narrowing order (never post-filtered, avoiding leakage side channels):
//! 1. Geometric free pre-restriction ([`Restriction`]: horospherical depth band + angular sector).
//! 2. Tenant isolation, segment tombstones, and immediate [`ErasedSubjects`] mask (both
//!    `subject_id` set and O(1) numeric [`crate::erased::SubjectBitmap`]).
//! 3. Caller eligibility predicate (`eligible(id)`).
//!
//! Based on residual selectivity against the geometry-narrowed population, selects:
//! - `> 30%`: [`FilterStrategy::LazyAcorn`] (2-hop ACORN reach-through over RLNG layer 0).
//! - `1%..=30%`: [`FilterStrategy::EligibilityBitmap`] (single-pass `BitVec` bitmap + Hamming pool).
//! - `<= 1%`: [`FilterStrategy::BruteForceHamming`] (exhaustive exact scan over admissible set).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use bitvec::prelude::*;
use memory_storage::shared_surface::{
    angular_distance, math, product_distance, Hit, SegmentReader,
};

use crate::erased::ErasedSubjects;
use crate::rlng::graph::RlngGraph;
use crate::search::{
    descend_to_layer1, select_entry_point, sort_and_truncate_hits, IndexedSegment,
    BRUTE_FALLBACK_THRESHOLD,
};

/// An angular sector: candidates whose Poincaré direction is within `max_angle` (radians) of `dir`.
#[derive(Debug, Clone, PartialEq)]
pub struct AngularSector {
    pub dir: Vec<f32>,
    pub max_angle: f32,
}

/// Free geometric pre-restriction: optional horospherical depth band and/or angular sector.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Restriction {
    /// Inclusive band `[min_depth, max_depth]` on stored horospherical depth `ρ`.
    pub depth_band: Option<(f32, f32)>,
    /// Optional angular sector around a Poincaré direction.
    pub angular: Option<AngularSector>,
}

impl Restriction {
    /// True if neither depth band nor angular sector is set.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.depth_band.is_none() && self.angular.is_none()
    }

    /// True if `depth` lies within `depth_band` (or no band is configured).
    #[inline]
    pub fn depth_ok(&self, depth: f32) -> bool {
        match self.depth_band {
            Some((lo, hi)) => depth >= lo && depth <= hi,
            None => true,
        }
    }

    /// True if Poincaré point `poincare` lies within `angular` sector (or none configured).
    #[inline]
    pub fn angular_ok(&self, poincare: &[f32]) -> bool {
        match &self.angular {
            Some(sector) => angular_distance(&sector.dir, poincare) <= sector.max_angle,
            None => true,
        }
    }
}

/// Strategy chosen for evaluating residual non-geometric filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterStrategy {
    /// Selectivity `> 30%`: 2-hop ACORN-style reach-through traversal on RLNG layer 0.
    LazyAcorn,
    /// Selectivity `(1%, 30%]`: precomputed `BitVec` eligibility bitmap + Hamming candidate pool.
    EligibilityBitmap,
    /// Selectivity `<= 1%`: exhaustive scan over admissible records.
    BruteForceHamming,
}

/// Threshold selector: `> 0.30` -> `LazyAcorn`, `> 0.01` -> `EligibilityBitmap`, else `BruteForceHamming`.
#[inline]
pub fn select_filter_strategy(estimated_selectivity: f32) -> FilterStrategy {
    if estimated_selectivity > 0.30 {
        FilterStrategy::LazyAcorn
    } else if estimated_selectivity > 0.01 {
        FilterStrategy::EligibilityBitmap
    } else {
        FilterStrategy::BruteForceHamming
    }
}

/// Default always-eligible predicate.
#[inline]
pub fn all_eligible(_id: u64) -> bool {
    true
}

#[inline]
fn segment_angular_ok(restriction: &Restriction, seg: &SegmentReader, i: usize) -> bool {
    match &restriction.angular {
        Some(sector) => {
            let p = math::lorentz_to_poincare_f32(&seg.lorentz(i));
            angular_distance(&sector.dir, &p) <= sector.max_angle
        }
        None => true,
    }
}

#[inline]
pub(crate) fn is_record_erased(
    seg: &IndexedSegment,
    i: usize,
    tenant_id: &str,
    erased: &ErasedSubjects,
) -> bool {
    let rec_id = seg.reader().id(i);
    if erased.is_id_erased(tenant_id, rec_id) {
        return true;
    }
    erased.is_opt_subject_erased(tenant_id, seg.subject(i))
}

#[inline]
fn is_local_admissible(
    seg: &IndexedSegment,
    i: usize,
    tenant_id: &str,
    restriction: &Restriction,
    erased: &ErasedSubjects,
    eligible: &dyn Fn(u64) -> bool,
) -> bool {
    let reader = seg.reader();
    if reader.is_tombstoned(i) {
        return false;
    }
    if seg.tenant(i) != tenant_id {
        return false;
    }
    if is_record_erased(seg, i, tenant_id, erased) {
        return false;
    }
    if !eligible(reader.id(i)) {
        return false;
    }
    if !restriction.depth_ok(reader.depth(i)) {
        return false;
    }
    if !segment_angular_ok(restriction, reader, i) {
        return false;
    }
    true
}

/// Count of live tenant records admitted by the geometric `restriction` alone (prior to
/// residual `eligible` and `erased` filtering).
pub fn restricted_population(
    seg: &IndexedSegment,
    tenant_id: &str,
    restriction: &Restriction,
) -> usize {
    let reader = seg.reader();
    (0..reader.n)
        .filter(|&i| {
            !reader.is_tombstoned(i)
                && seg.tenant(i) == tenant_id
                && restriction.depth_ok(reader.depth(i))
                && segment_angular_ok(restriction, reader, i)
        })
        .count()
}

/// Estimate residual selectivity against the geometry-narrowed population of `seg` for `tenant_id`.
pub fn estimate_selectivity(
    seg: &IndexedSegment,
    tenant_id: &str,
    restriction: &Restriction,
    erased: &ErasedSubjects,
    eligible: &dyn Fn(u64) -> bool,
) -> f32 {
    let reader = seg.reader();
    let mut restricted_n = 0usize;
    let mut eligible_n = 0usize;
    for i in 0..reader.n {
        if reader.is_tombstoned(i)
            || seg.tenant(i) != tenant_id
            || !restriction.depth_ok(reader.depth(i))
            || !segment_angular_ok(restriction, reader, i)
        {
            continue;
        }
        restricted_n += 1;
        if !is_record_erased(seg, i, tenant_id, erased) && eligible(reader.id(i)) {
            eligible_n += 1;
        }
    }
    if restricted_n == 0 {
        return 0.0;
    }
    eligible_n as f32 / restricted_n as f32
}

/// Base-layer 2-hop LazyAcorn search over `graph` layer 0.
///
/// Ineligible/erased nodes are never added to the candidate result pool, but their immediate
/// neighbors are explored one reach-through hop further so eligible regions remain reachable.
pub fn lazy_acorn_search(
    seg: &SegmentReader,
    graph: &RlngGraph,
    entry: u32,
    query_code: u64,
    ef: usize,
    admit: &dyn Fn(usize) -> bool,
) -> Vec<(u32, u32)> {
    if ef == 0 || seg.n == 0 || graph.is_empty() {
        return Vec::new();
    }
    let mut visited: HashSet<u32> = HashSet::new();
    visited.insert(entry);
    let mut frontier: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
    let mut best: BinaryHeap<(u32, u32)> = BinaryHeap::new();

    let entry_dist = math::hamming_u64(query_code, seg.code(entry as usize));
    frontier.push(Reverse((entry_dist, entry)));
    if admit(entry as usize) {
        best.push((entry_dist, entry));
    }

    while let Some(Reverse((cdist, cnode))) = frontier.pop() {
        if best.len() >= ef {
            if let Some(&(worst_dist, _)) = best.peek() {
                if cdist > worst_dist {
                    break;
                }
            }
        }
        expand_reach_through(
            seg,
            graph,
            cnode,
            query_code,
            ef,
            admit,
            &mut visited,
            &mut frontier,
            &mut best,
            1,
        );
    }
    best.into_sorted_vec()
}

#[allow(clippy::too_many_arguments)]
fn expand_reach_through(
    seg: &SegmentReader,
    graph: &RlngGraph,
    node: u32,
    query_code: u64,
    ef: usize,
    admit: &dyn Fn(usize) -> bool,
    visited: &mut HashSet<u32>,
    frontier: &mut BinaryHeap<Reverse<(u32, u32)>>,
    best: &mut BinaryHeap<(u32, u32)>,
    hops_remaining: u8,
) {
    for &nb in graph.neighbors(0, node) {
        if !visited.insert(nb) {
            continue;
        }
        let d = math::hamming_u64(query_code, seg.code(nb as usize));
        if admit(nb as usize) {
            let should_add = best.len() < ef || best.peek().is_some_and(|&(w, _)| d < w);
            if should_add {
                if best.len() >= ef {
                    best.pop();
                }
                best.push((d, nb));
            }
            frontier.push(Reverse((d, nb)));
        } else if hops_remaining > 0 {
            expand_reach_through(
                seg,
                graph,
                nb,
                query_code,
                ef,
                admit,
                visited,
                frontier,
                best,
                hops_remaining - 1,
            );
        }
    }
}

/// Filtered single-segment pure-hyperbolic query enforcing geometric pre-restrictions,
/// tenant isolation, caller `eligible` predicate, and immediate [`ErasedSubjects`] masking.
#[allow(clippy::too_many_arguments)]
pub fn query_segment_filtered(
    seg: &IndexedSegment,
    tenant_id: &str,
    query_lorentz: &[f32],
    ef: usize,
    k: usize,
    restriction: &Restriction,
    erased: &ErasedSubjects,
    eligible: &dyn Fn(u64) -> bool,
) -> Vec<Hit> {
    query_segment_filtered_product(
        seg,
        tenant_id,
        query_lorentz,
        &[],
        ef,
        k,
        restriction,
        erased,
        eligible,
    )
}

/// Filtered single-segment product-manifold query enforcing geometric pre-restrictions,
/// tenant isolation, caller `eligible` predicate, and immediate [`ErasedSubjects`] masking.
#[allow(clippy::too_many_arguments)]
pub fn query_segment_filtered_product(
    seg: &IndexedSegment,
    tenant_id: &str,
    query_lorentz: &[f32],
    query_euclid: &[f32],
    ef: usize,
    k: usize,
    restriction: &Restriction,
    erased: &ErasedSubjects,
    eligible: &dyn Fn(u64) -> bool,
) -> Vec<Hit> {
    let reader = seg.reader();
    if reader.n == 0 || k == 0 {
        return Vec::new();
    }

    let selectivity = estimate_selectivity(seg, tenant_id, restriction, erased, eligible);
    if selectivity == 0.0 {
        return Vec::new();
    }

    let strategy = if !seg.has_usable_graph() || reader.n <= BRUTE_FALLBACK_THRESHOLD {
        FilterStrategy::BruteForceHamming
    } else {
        select_filter_strategy(selectivity)
    };

    let query_poincare = math::lorentz_to_poincare_f32(query_lorentz);
    let query_code = seg.anchors().encode_product(&query_poincare, query_euclid);
    let pool_cap = ef.max(k);

    match strategy {
        FilterStrategy::LazyAcorn => {
            let graph = seg.graph();
            let entry = select_entry_point(graph, reader, query_code);
            let base_entry = if graph.max_level() > 0 {
                descend_to_layer1(reader, graph, entry, query_code)
            } else {
                entry
            };

            let admit =
                |i: usize| is_local_admissible(seg, i, tenant_id, restriction, erased, eligible);
            let candidates =
                lazy_acorn_search(reader, graph, base_entry, query_code, pool_cap, &admit);

            let mut hits: Vec<Hit> = candidates
                .into_iter()
                .map(|(_, node)| {
                    let li = node as usize;
                    let cand = reader.lorentz(li);
                    let cand_euclid = reader.euclid(li);
                    Hit {
                        id: reader.id(li),
                        score: product_distance(query_lorentz, query_euclid, &cand, &cand_euclid),
                    }
                })
                .collect();
            sort_and_truncate_hits(&mut hits, k);
            hits
        }
        FilterStrategy::EligibilityBitmap => {
            let mut bitmap: BitVec<u64, Lsb0> = BitVec::repeat(false, reader.n);
            for i in 0..reader.n {
                if is_local_admissible(seg, i, tenant_id, restriction, erased, eligible) {
                    bitmap.set(i, true);
                }
            }
            let mut by_hamming: Vec<(u32, usize)> = bitmap
                .iter_ones()
                .map(|i| (math::hamming_u64(query_code, reader.code(i)), i))
                .collect();
            if by_hamming.len() > pool_cap {
                by_hamming.sort_unstable_by_key(|&(d, i)| (d, i));
                by_hamming.truncate(pool_cap);
            }
            let mut hits: Vec<Hit> = by_hamming
                .into_iter()
                .map(|(_, i)| {
                    let cand = reader.lorentz(i);
                    let cand_euclid = reader.euclid(i);
                    Hit {
                        id: reader.id(i),
                        score: product_distance(query_lorentz, query_euclid, &cand, &cand_euclid),
                    }
                })
                .collect();
            sort_and_truncate_hits(&mut hits, k);
            hits
        }
        FilterStrategy::BruteForceHamming => {
            let mut hits: Vec<Hit> = (0..reader.n)
                .filter(|&i| is_local_admissible(seg, i, tenant_id, restriction, erased, eligible))
                .map(|i| {
                    let cand = reader.lorentz(i);
                    let cand_euclid = reader.euclid(i);
                    Hit {
                        id: reader.id(i),
                        score: product_distance(query_lorentz, query_euclid, &cand, &cand_euclid),
                    }
                })
                .collect();
            sort_and_truncate_hits(&mut hits, k);
            hits
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::rlng::graph::BuildParams;
    use crate::rlng::layers::LayerAssignment;
    use memory_storage::shared_surface::{Anchors, SegmentWriter, StorageRecord};

    const DIM: usize = 10;

    fn point(dir: &[f32], r: f32) -> Vec<f32> {
        let n = dir.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-9);
        dir.iter().map(|&x| x / n * r).collect()
    }

    fn chain_corpus(n: usize) -> Vec<(u64, Vec<f32>)> {
        let mut a = vec![0.0f32; DIM];
        a[0] = 1.0;
        (0..n as u64)
            .map(|i| {
                let mut dir = a.clone();
                dir[2] = 0.04 * (i as f32 - n as f32 / 2.0);
                (i, point(&dir, 0.15 + 0.7 * (i as f32 / n as f32)))
            })
            .collect()
    }

    fn seg_with_graph(
        tenant_id: &str,
        points: &[(u64, Vec<f32>)],
    ) -> (IndexedSegment, tempfile::TempDir) {
        let anchors = Anchors::generate(DIM, 40, 21);
        let recs: Vec<StorageRecord> = points
            .iter()
            .map(|(id, p)| StorageRecord {
                id: *id,
                external_id: format!("ext_{id}"),
                tenant_id: tenant_id.to_string(),
                subject_id: Some(format!("subj_{}", id % 4)),
                plane: "world".to_string(),
                lorentz: math::poincare_to_lorentz_f32(p),
                euclid: vec![],
                payload_encrypted: vec![],
                tombstone: false,
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.gmsg");
        SegmentWriter::new(DIM, 0)
            .unwrap()
            .with_anchors(anchors)
            .with_tenant_id(tenant_id)
            .write_to_path(&path, &recs)
            .unwrap();
        let reader = Arc::new(SegmentReader::open(&path).unwrap());
        let params = BuildParams {
            m: 4,
            ef_construction: 16,
            assignment: LayerAssignment::RadialBand,
            branching_bins: 4,
        };
        (IndexedSegment::new(reader, &params), dir)
    }

    #[test]
    fn selectivity_thresholds_pick_the_right_strategy() {
        assert_eq!(select_filter_strategy(0.5), FilterStrategy::LazyAcorn);
        assert_eq!(
            select_filter_strategy(0.1),
            FilterStrategy::EligibilityBitmap
        );
        assert_eq!(
            select_filter_strategy(0.005),
            FilterStrategy::BruteForceHamming
        );
    }

    #[test]
    fn estimate_selectivity_is_computed_against_the_narrowed_population() {
        let pts = chain_corpus(30);
        let (seg, _d) = seg_with_graph("t_sel", &pts);
        let erased = ErasedSubjects::new();

        let full = restricted_population(&seg, "t_sel", &Restriction::default());
        let narrow_band = Restriction {
            depth_band: Some((seg.reader().depth(15), 0.0)),
            angular: None,
        };
        let narrowed = restricted_population(&seg, "t_sel", &narrow_band);
        assert!(narrowed < full);

        let denied: HashSet<u64> = (20..30).collect();
        let eligible = |id: u64| !denied.contains(&id);

        let sel_full =
            estimate_selectivity(&seg, "t_sel", &Restriction::default(), &erased, &eligible);
        let sel_narrow = estimate_selectivity(&seg, "t_sel", &narrow_band, &erased, &eligible);
        assert!(sel_narrow > sel_full);
    }

    #[test]
    fn query_segment_filtered_enforces_erased_subjects_and_tenant_isolation() {
        let pts = chain_corpus(24);
        let (seg, _d) = seg_with_graph("tenant_a", &pts);
        let erased = ErasedSubjects::new();

        // Erase `subj_2` (ids 2, 6, 10, 14, 18, 22) via ErasedSubjects.
        erased.mark_erased("tenant_a", "subj_2");

        let q = math::poincare_to_lorentz_f32(&pts[6].1);
        let hits = query_segment_filtered(
            &seg,
            "tenant_a",
            &q,
            16,
            10,
            &Restriction::default(),
            &erased,
            &all_eligible,
        );
        assert!(!hits.is_empty());
        assert!(
            hits.iter().all(|h| h.id % 4 != 2),
            "erased subject records leaked into RLNG vector search results"
        );

        // Querying under a different tenant MUST return zero hits.
        let cross_tenant = query_segment_filtered(
            &seg,
            "tenant_b",
            &q,
            16,
            10,
            &Restriction::default(),
            &erased,
            &all_eligible,
        );
        assert!(cross_tenant.is_empty());
    }

    #[test]
    fn eligibility_bitmap_and_brute_force_tiers_respect_erased_and_eligible() {
        let pts = chain_corpus(30);
        let (seg, _d) = seg_with_graph("t_tiers", &pts);
        let erased = ErasedSubjects::new();

        // ~10% selectivity -> EligibilityBitmap tier
        let allowed_mid: HashSet<u64> = [3, 6, 9].into_iter().collect();
        let q = math::poincare_to_lorentz_f32(&pts[6].1);
        let hits_mid = query_segment_filtered(
            &seg,
            "t_tiers",
            &q,
            16,
            10,
            &Restriction::default(),
            &erased,
            &|id| allowed_mid.contains(&id),
        );
        assert_eq!(hits_mid.len(), 3);
        assert_eq!(hits_mid[0].id, 6);

        // Now mark numeric id 6 erased via O(1) bitmap -> immediately absent!
        erased.mark_erased_id("t_tiers", 6);
        let hits_after = query_segment_filtered(
            &seg,
            "t_tiers",
            &q,
            16,
            10,
            &Restriction::default(),
            &erased,
            &|id| allowed_mid.contains(&id),
        );
        assert_eq!(hits_after.len(), 2);
        assert!(hits_after.iter().all(|h| h.id != 6));
    }
}
