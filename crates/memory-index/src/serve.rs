// Purpose: Multi-tenant serving (`TenantIndex`, `MultiTenantIndex`) merging immutable RLNG
//          `IndexedSegment`s, an immediate-visibility in-memory hot vector buffer, pure-Rust
//          `Bm25Index`, shared atomic `ErasedSubjects` mask, subject purge, and RLNG-accelerated
//          hierarchy operators (`cone_query`, `descendants_of`, `ancestors_of`, `siblings_of`,
//          `subtree_search`).
// Architectural layer: crates/memory-index (multi-segment & multi-tenant index serving; zero SQL/tokio).
// Provenance: Ported from `semantic/index/crates/geometer-index/src/serve.rs` on 2026-12-07.
// Modifications: Replaced `geometer_storage` FFI kernel calls with pure-Rust
//                `memory_storage::shared_surface` (`c = 1.0`); added `TenantIndex`,
//                `MultiTenantIndex`, immediate-visibility `HotVectorRecord` buffer, integrated
//                `Bm25Index` + shared `ErasedSubjects` zero-recall gating,
//                `purge_subject_from_memory_index`, and erasure-aware hierarchy operators.

//! Multi-tenant and multi-segment serving over RLNG segments, an in-memory hot write buffer,
//! pure-Rust Okapi BM25, and the shared atomic [`ErasedSubjects`] tombstone mask.

use std::collections::{BTreeMap, HashMap, HashSet};

use memory_storage::shared_surface::{
    angular_distance, depth_from_poincare, math, operators, product_distance, ConeDirection, Hit,
    StorageRecord,
};

use crate::bm25::{Bm25Doc, Bm25DocMeta, Bm25Hit, Bm25Index};
use crate::erased::ErasedSubjects;
use crate::filter::{is_record_erased, query_segment_filtered_product, Restriction};
use crate::search::{
    descend_to_layer1, select_entry_point, sort_and_truncate_hits, IndexedSegment,
};
use crate::traversal::search_layer0;

/// In-memory hot vector record providing immediate write visibility prior to segment flush.
#[derive(Debug, Clone, PartialEq)]
pub struct HotVectorRecord {
    pub id: u64,
    pub external_id: String,
    pub tenant_id: String,
    pub subject_id: Option<String>,
    pub plane: String,
    pub branch_prefix: Vec<u8>,
    pub lorentz: Vec<f32>,
    pub euclid: Vec<f32>,
    pub depth: f32,
    pub tombstone: bool,
}

impl HotVectorRecord {
    /// Construct a [`HotVectorRecord`] from a [`StorageRecord`], computing its horospherical depth.
    pub fn from_storage_record(rec: StorageRecord, branch_prefix: Vec<u8>) -> Self {
        let p = math::lorentz_to_poincare_f32(&rec.lorentz);
        let depth = depth_from_poincare(&p);
        Self {
            id: rec.id,
            external_id: rec.external_id,
            tenant_id: rec.tenant_id,
            subject_id: rec.subject_id,
            plane: rec.plane,
            branch_prefix,
            lorentz: rec.lorentz,
            euclid: rec.euclid,
            depth,
            tombstone: rec.tombstone,
        }
    }
}

/// Summary returned by [`MultiTenantIndex::purge_subject_from_memory_index`] /
/// [`TenantIndex::purge_subject`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PurgeStats {
    pub hot_vectors_removed: usize,
    pub bm25_docs_purged: usize,
    pub segment_ids_masked: usize,
}

// ---------------------------------------------------------------------------
// Single-segment RLNG-accelerated hierarchy operators (erasure- & tenant-aware)
// ---------------------------------------------------------------------------

fn rlng_candidate_pool(
    seg: &IndexedSegment,
    tenant_id: &str,
    seed_lorentz: &[f32],
    ef: usize,
    erased: &ErasedSubjects,
) -> Vec<usize> {
    let reader = seg.reader();
    if reader.n == 0 || ef == 0 {
        return Vec::new();
    }
    let admissible = |i: usize| -> bool {
        !reader.is_tombstoned(i)
            && seg.tenant(i) == tenant_id
            && !is_record_erased(seg, i, tenant_id, erased)
    };

    if !seg.has_usable_graph() || ef >= reader.n {
        return (0..reader.n).filter(|&i| admissible(i)).collect();
    }

    let graph = seg.graph();
    let seed_poincare = math::lorentz_to_poincare_f32(seed_lorentz);
    let zero_euclid = vec![0.0f32; reader.euclid_dim];
    let seed_code = seg.anchors().encode_product(&seed_poincare, &zero_euclid);
    let entry = select_entry_point(graph, reader, seed_code);
    let base_entry = if graph.max_level() > 0 {
        descend_to_layer1(reader, graph, entry, seed_code)
    } else {
        entry
    };
    search_layer0(reader, graph, base_entry, seed_code, ef)
        .into_iter()
        .map(|(_, node)| node as usize)
        .filter(|&i| admissible(i))
        .collect()
}

/// RLNG-accelerated `cone_query` over a single [`IndexedSegment`] (`c = 1.0`).
#[allow(clippy::too_many_arguments)]
pub fn cone_query(
    seg: &IndexedSegment,
    tenant_id: &str,
    x_lorentz: &[f32],
    dir: ConeDirection,
    k: usize,
    ef: usize,
    aperture_k: f32,
    erased: &ErasedSubjects,
) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let reader = seg.reader();
    let xp = math::lorentz_to_poincare_f32(x_lorentz);
    let mut hits: Vec<Hit> = rlng_candidate_pool(seg, tenant_id, x_lorentz, ef, erased)
        .into_iter()
        .filter(|&i| {
            let yp = math::lorentz_to_poincare_f32(&reader.lorentz(i));
            match dir {
                ConeDirection::Specialize => math::cone_membership(&xp, &yp, aperture_k),
                ConeDirection::Generalize => math::cone_membership(&yp, &xp, aperture_k),
            }
        })
        .map(|i| Hit {
            id: reader.id(i),
            score: math::lorentz_distance_f32(x_lorentz, &reader.lorentz(i)),
        })
        .collect();
    sort_and_truncate_hits(&mut hits, k);
    hits
}

/// RLNG-accelerated `descendants_of` over a single [`IndexedSegment`] (`c = 1.0`).
#[allow(clippy::too_many_arguments)]
pub fn descendants_of(
    seg: &IndexedSegment,
    tenant_id: &str,
    x_lorentz: &[f32],
    max_radius: f32,
    k: usize,
    ef: usize,
    aperture_k: f32,
    erased: &ErasedSubjects,
) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let reader = seg.reader();
    let xp = math::lorentz_to_poincare_f32(x_lorentz);
    let x_radius = operators::radius_from_depth(depth_from_poincare(&xp));
    let mut hits: Vec<Hit> = rlng_candidate_pool(seg, tenant_id, x_lorentz, ef, erased)
        .into_iter()
        .filter(|&i| {
            let r = operators::radius_from_depth(reader.depth(i));
            let yp = math::lorentz_to_poincare_f32(&reader.lorentz(i));
            r >= x_radius && r <= max_radius && math::cone_membership(&xp, &yp, aperture_k)
        })
        .map(|i| Hit {
            id: reader.id(i),
            score: math::lorentz_distance_f32(x_lorentz, &reader.lorentz(i)),
        })
        .collect();
    sort_and_truncate_hits(&mut hits, k);
    hits
}

/// RLNG-accelerated `ancestors_of` over a single [`IndexedSegment`] (`c = 1.0`).
#[allow(clippy::too_many_arguments)]
pub fn ancestors_of(
    seg: &IndexedSegment,
    tenant_id: &str,
    x_lorentz: &[f32],
    angular_tol: f32,
    ef: usize,
    aperture_k: f32,
    erased: &ErasedSubjects,
) -> Vec<Hit> {
    let reader = seg.reader();
    let xp = math::lorentz_to_poincare_f32(x_lorentz);
    let mut hits: Vec<Hit> = rlng_candidate_pool(seg, tenant_id, x_lorentz, ef, erased)
        .into_iter()
        .filter(|&i| {
            let yp = math::lorentz_to_poincare_f32(&reader.lorentz(i));
            math::cone_membership(&yp, &xp, aperture_k) && angular_distance(&xp, &yp) <= angular_tol
        })
        .map(|i| Hit {
            id: reader.id(i),
            score: math::lorentz_distance_f32(x_lorentz, &reader.lorentz(i)),
        })
        .collect();
    hits.sort_unstable_by(|a, b| a.score.total_cmp(&b.score).then_with(|| a.id.cmp(&b.id)));
    hits
}

/// RLNG-accelerated `siblings_of` over a single [`IndexedSegment`] (`c = 1.0`).
#[allow(clippy::too_many_arguments)]
pub fn siblings_of(
    seg: &IndexedSegment,
    tenant_id: &str,
    x_lorentz: &[f32],
    radial_tol: f32,
    angular_max: f32,
    k: usize,
    ef: usize,
    erased: &ErasedSubjects,
) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let reader = seg.reader();
    let xp = math::lorentz_to_poincare_f32(x_lorentz);
    let x_radius = operators::radius_from_depth(depth_from_poincare(&xp));
    let mut hits: Vec<Hit> = rlng_candidate_pool(seg, tenant_id, x_lorentz, ef, erased)
        .into_iter()
        .filter(|&i| {
            let r = operators::radius_from_depth(reader.depth(i));
            let yp = math::lorentz_to_poincare_f32(&reader.lorentz(i));
            (r - x_radius).abs() <= radial_tol && angular_distance(&xp, &yp) <= angular_max
        })
        .map(|i| Hit {
            id: reader.id(i),
            score: math::lorentz_distance_f32(x_lorentz, &reader.lorentz(i)),
        })
        .filter(|h| h.score > 1e-3)
        .collect();
    sort_and_truncate_hits(&mut hits, k);
    hits
}

/// RLNG-accelerated `subtree_search` over a single [`IndexedSegment`] (`c = 1.0`).
#[allow(clippy::too_many_arguments)]
pub fn subtree_search(
    seg: &IndexedSegment,
    tenant_id: &str,
    root_lorentz: &[f32],
    q_lorentz: &[f32],
    k: usize,
    ef: usize,
    aperture_k: f32,
    erased: &ErasedSubjects,
) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let reader = seg.reader();
    let root_p = math::lorentz_to_poincare_f32(root_lorentz);
    let mut hits: Vec<Hit> = rlng_candidate_pool(seg, tenant_id, root_lorentz, ef, erased)
        .into_iter()
        .filter(|&i| {
            let yp = math::lorentz_to_poincare_f32(&reader.lorentz(i));
            math::cone_membership(&root_p, &yp, aperture_k)
        })
        .map(|i| Hit {
            id: reader.id(i),
            score: math::lorentz_distance_f32(q_lorentz, &reader.lorentz(i)),
        })
        .collect();
    sort_and_truncate_hits(&mut hits, k);
    hits
}

// ---------------------------------------------------------------------------
// Per-tenant & Multi-tenant unified serving index
// ---------------------------------------------------------------------------

fn merge_dedup_hits(
    seg_batches: Vec<Vec<Hit>>,
    hot_hits: Vec<Hit>,
    hot_ids: &BTreeMap<u64, HotVectorRecord>,
    k: Option<usize>,
) -> Vec<Hit> {
    // Newer segments overwrite older segments by ID; hot records supersede all segments.
    let mut merged: HashMap<u64, Hit> = HashMap::new();
    for batch in seg_batches {
        for hit in batch {
            if !hot_ids.contains_key(&hit.id) {
                merged.insert(hit.id, hit);
            }
        }
    }
    for hit in hot_hits {
        merged.insert(hit.id, hit);
    }
    let mut all: Vec<Hit> = merged.into_values().collect();
    all.sort_unstable_by(|a, b| a.score.total_cmp(&b.score).then_with(|| a.id.cmp(&b.id)));
    if let Some(limit) = k {
        all.truncate(limit);
    }
    all
}

/// Per-tenant index combining immutable RLNG [`IndexedSegment`]s, an immediate-visibility hot
/// vector buffer, a per-tenant [`Bm25Index`], and the shared atomic [`ErasedSubjects`] mask.
pub struct TenantIndex {
    tenant_id: String,
    segments: Vec<IndexedSegment>,
    hot: BTreeMap<u64, HotVectorRecord>,
    bm25: Bm25Index,
    erased: ErasedSubjects,
}

impl TenantIndex {
    /// Create a new empty index for `tenant_id` sharing `erased`.
    pub fn new(tenant_id: impl Into<String>, erased: ErasedSubjects) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            segments: Vec::new(),
            hot: BTreeMap::new(),
            bm25: Bm25Index::new(),
            erased,
        }
    }

    pub fn tenant_id(&self) -> &str {
        &self.tenant_id
    }

    pub fn erased(&self) -> &ErasedSubjects {
        &self.erased
    }

    pub fn segments(&self) -> &[IndexedSegment] {
        &self.segments
    }

    pub fn hot_len(&self) -> usize {
        self.hot.len()
    }

    pub fn bm25(&self) -> &Bm25Index {
        &self.bm25
    }

    /// Attach a new immutable [`IndexedSegment`] to this tenant.
    pub fn add_segment(&mut self, seg: IndexedSegment) {
        self.segments.push(seg);
    }

    /// Atomically replace this tenant's segment list (e.g., after compaction).
    pub fn replace_segments(&mut self, segs: Vec<IndexedSegment>) {
        self.segments = segs;
    }

    /// Insert or update a vector in the hot in-memory buffer for immediate query visibility.
    /// Silently ignores records whose `tenant_id` does not match this [`TenantIndex`].
    pub fn upsert_hot_vector(&mut self, rec: HotVectorRecord) {
        if rec.tenant_id != self.tenant_id {
            return;
        }
        self.hot.insert(rec.id, rec);
    }

    /// Remove a vector from the hot buffer by numeric `id`.
    pub fn remove_hot_vector(&mut self, id: u64) -> Option<HotVectorRecord> {
        self.hot.remove(&id)
    }

    /// Clear all hot vectors (e.g., after flushing them into a new [`IndexedSegment`]).
    pub fn clear_hot_vectors(&mut self) {
        self.hot.clear();
    }

    /// Upsert a document into this tenant's BM25 lexical index with immediate visibility.
    pub fn upsert_bm25_doc(&mut self, doc: Bm25Doc) {
        if doc.tenant_id != self.tenant_id {
            return;
        }
        self.bm25.upsert_doc(doc);
    }

    /// Remove a document from this tenant's BM25 lexical index.
    pub fn remove_bm25_doc(&mut self, doc_id: &str) -> bool {
        self.bm25.remove_doc(&self.tenant_id, doc_id)
    }

    #[inline]
    fn is_hot_admissible(&self, rec: &HotVectorRecord) -> bool {
        if rec.tombstone || rec.tenant_id != self.tenant_id {
            return false;
        }
        if self.erased.is_id_erased(&self.tenant_id, rec.id) {
            return false;
        }
        !self
            .erased
            .is_opt_subject_erased(&self.tenant_id, rec.subject_id.as_deref())
    }

    /// Filtered pure-hyperbolic vector search merging immutable segments and the hot buffer.
    pub fn query_vector_filtered(
        &self,
        query_lorentz: &[f32],
        ef: usize,
        k: usize,
        restriction: &Restriction,
        eligible: &dyn Fn(u64) -> bool,
    ) -> Vec<Hit> {
        self.query_vector_filtered_product(query_lorentz, &[], ef, k, restriction, eligible)
    }

    /// Filtered product-manifold vector search merging immutable segments and the hot buffer.
    pub fn query_vector_filtered_product(
        &self,
        query_lorentz: &[f32],
        query_euclid: &[f32],
        ef: usize,
        k: usize,
        restriction: &Restriction,
        eligible: &dyn Fn(u64) -> bool,
    ) -> Vec<Hit> {
        if k == 0 {
            return Vec::new();
        }
        let seg_eligible = |id: u64| !self.hot.contains_key(&id) && eligible(id);
        let seg_batches: Vec<Vec<Hit>> = self
            .segments
            .iter()
            .map(|seg| {
                query_segment_filtered_product(
                    seg,
                    &self.tenant_id,
                    query_lorentz,
                    query_euclid,
                    ef,
                    k,
                    restriction,
                    &self.erased,
                    &seg_eligible,
                )
            })
            .collect();

        let hot_hits: Vec<Hit> = self
            .hot
            .values()
            .filter(|rec| self.is_hot_admissible(rec) && eligible(rec.id))
            .filter(|rec| {
                restriction.depth_ok(rec.depth)
                    && (restriction.angular.is_none() || {
                        let p = math::lorentz_to_poincare_f32(&rec.lorentz);
                        restriction.angular_ok(&p)
                    })
            })
            .map(|rec| Hit {
                id: rec.id,
                score: product_distance(query_lorentz, query_euclid, &rec.lorentz, &rec.euclid),
            })
            .collect();

        merge_dedup_hits(seg_batches, hot_hits, &self.hot, Some(k))
    }

    /// Filtered Okapi BM25 lexical search enforcing [`ErasedSubjects`] and metadata `predicate`.
    pub fn query_bm25_filtered<F>(&self, query: &str, k: usize, predicate: F) -> Vec<Bm25Hit>
    where
        F: Fn(&Bm25DocMeta) -> bool,
    {
        self.bm25
            .search_filtered(&self.tenant_id, query, k, &self.erased, predicate)
    }

    /// Scoped Okapi BM25 lexical search restricting posting-list scoring to `allow_doc`.
    pub fn query_bm25_scoped(
        &self,
        query: &str,
        k: usize,
        allow_doc: impl Fn(&str) -> bool,
    ) -> Vec<Bm25Hit> {
        self.bm25.search_scoped(&self.tenant_id, query, k, allow_doc)
    }

    /// Scoped candidate Okapi BM25 search enforcing [`ErasedSubjects`] and optional `allowed_doc_ids`.
    pub fn query_bm25_candidates(
        &self,
        query: &str,
        k: usize,
        allowed_doc_ids: Option<&HashSet<String>>,
    ) -> Vec<Bm25Hit> {
        self.bm25
            .search_candidates(&self.tenant_id, query, k, &self.erased, allowed_doc_ids)
    }

    /// Immediately mask and purge all in-memory state for `subject_id` in this tenant:
    /// 1. Atomically marks `subject_id` erased in [`ErasedSubjects`] (immediate zero recall).
    /// 2. Masks all matching segment numeric IDs in the O(1) roaring-style bitmap.
    /// 3. Physically drops all matching hot-buffer vectors.
    /// 4. Physically purges all matching BM25 docs, postings, and text.
    pub fn purge_subject(&mut self, subject_id: &str) -> PurgeStats {
        let mut segment_ids = Vec::new();
        for seg in &self.segments {
            segment_ids.extend(seg.record_ids_for_subject(&self.tenant_id, subject_id));
        }

        let hot_ids: Vec<u64> = self
            .hot
            .values()
            .filter(|r| r.subject_id.as_deref() == Some(subject_id))
            .map(|r| r.id)
            .collect();

        let segment_ids_masked = segment_ids.len();
        self.erased.mark_erased_with_ids(
            &self.tenant_id,
            subject_id,
            segment_ids.into_iter().chain(hot_ids.iter().copied()),
        );

        let mut hot_vectors_removed = 0usize;
        for id in hot_ids {
            if self.hot.remove(&id).is_some() {
                hot_vectors_removed += 1;
            }
        }

        let bm25_docs_purged = self.bm25.purge_subject(&self.tenant_id, subject_id);

        PurgeStats {
            hot_vectors_removed,
            bm25_docs_purged,
            segment_ids_masked,
        }
    }

    /// Tenant-wide `cone_query` merging segments and the hot buffer (erasure-aware).
    pub fn cone_query(
        &self,
        x_lorentz: &[f32],
        dir: ConeDirection,
        k: usize,
        ef: usize,
        aperture_k: f32,
    ) -> Vec<Hit> {
        if k == 0 {
            return Vec::new();
        }
        let seg_batches: Vec<Vec<Hit>> = self
            .segments
            .iter()
            .map(|s| {
                cone_query(
                    s,
                    &self.tenant_id,
                    x_lorentz,
                    dir,
                    k,
                    ef,
                    aperture_k,
                    &self.erased,
                )
            })
            .collect();

        let xp = math::lorentz_to_poincare_f32(x_lorentz);
        let hot_hits: Vec<Hit> = self
            .hot
            .values()
            .filter(|r| self.is_hot_admissible(r))
            .filter(|r| {
                let yp = math::lorentz_to_poincare_f32(&r.lorentz);
                match dir {
                    ConeDirection::Specialize => math::cone_membership(&xp, &yp, aperture_k),
                    ConeDirection::Generalize => math::cone_membership(&yp, &xp, aperture_k),
                }
            })
            .map(|r| Hit {
                id: r.id,
                score: math::lorentz_distance_f32(x_lorentz, &r.lorentz),
            })
            .collect();

        merge_dedup_hits(seg_batches, hot_hits, &self.hot, Some(k))
    }

    /// Tenant-wide `descendants_of` merging segments and the hot buffer (erasure-aware).
    pub fn descendants_of(
        &self,
        x_lorentz: &[f32],
        max_radius: f32,
        k: usize,
        ef: usize,
        aperture_k: f32,
    ) -> Vec<Hit> {
        if k == 0 {
            return Vec::new();
        }
        let seg_batches: Vec<Vec<Hit>> = self
            .segments
            .iter()
            .map(|s| {
                descendants_of(
                    s,
                    &self.tenant_id,
                    x_lorentz,
                    max_radius,
                    k,
                    ef,
                    aperture_k,
                    &self.erased,
                )
            })
            .collect();

        let xp = math::lorentz_to_poincare_f32(x_lorentz);
        let x_radius = operators::radius_from_depth(depth_from_poincare(&xp));
        let hot_hits: Vec<Hit> = self
            .hot
            .values()
            .filter(|r| self.is_hot_admissible(r))
            .filter(|r| {
                let rad = operators::radius_from_depth(r.depth);
                let yp = math::lorentz_to_poincare_f32(&r.lorentz);
                rad >= x_radius && rad <= max_radius && math::cone_membership(&xp, &yp, aperture_k)
            })
            .map(|r| Hit {
                id: r.id,
                score: math::lorentz_distance_f32(x_lorentz, &r.lorentz),
            })
            .collect();

        merge_dedup_hits(seg_batches, hot_hits, &self.hot, Some(k))
    }

    /// Tenant-wide `ancestors_of` merging segments and the hot buffer (erasure-aware).
    pub fn ancestors_of(
        &self,
        x_lorentz: &[f32],
        angular_tol: f32,
        ef: usize,
        aperture_k: f32,
    ) -> Vec<Hit> {
        let seg_batches: Vec<Vec<Hit>> = self
            .segments
            .iter()
            .map(|s| {
                ancestors_of(
                    s,
                    &self.tenant_id,
                    x_lorentz,
                    angular_tol,
                    ef,
                    aperture_k,
                    &self.erased,
                )
            })
            .collect();

        let xp = math::lorentz_to_poincare_f32(x_lorentz);
        let hot_hits: Vec<Hit> = self
            .hot
            .values()
            .filter(|r| self.is_hot_admissible(r))
            .filter(|r| {
                let yp = math::lorentz_to_poincare_f32(&r.lorentz);
                math::cone_membership(&yp, &xp, aperture_k)
                    && angular_distance(&xp, &yp) <= angular_tol
            })
            .map(|r| Hit {
                id: r.id,
                score: math::lorentz_distance_f32(x_lorentz, &r.lorentz),
            })
            .collect();

        merge_dedup_hits(seg_batches, hot_hits, &self.hot, None)
    }

    /// Tenant-wide `siblings_of` merging segments and the hot buffer (erasure-aware).
    pub fn siblings_of(
        &self,
        x_lorentz: &[f32],
        radial_tol: f32,
        angular_max: f32,
        k: usize,
        ef: usize,
    ) -> Vec<Hit> {
        if k == 0 {
            return Vec::new();
        }
        let seg_batches: Vec<Vec<Hit>> = self
            .segments
            .iter()
            .map(|s| {
                siblings_of(
                    s,
                    &self.tenant_id,
                    x_lorentz,
                    radial_tol,
                    angular_max,
                    k,
                    ef,
                    &self.erased,
                )
            })
            .collect();

        let xp = math::lorentz_to_poincare_f32(x_lorentz);
        let x_radius = operators::radius_from_depth(depth_from_poincare(&xp));
        let hot_hits: Vec<Hit> = self
            .hot
            .values()
            .filter(|r| self.is_hot_admissible(r))
            .filter(|r| {
                let rad = operators::radius_from_depth(r.depth);
                let yp = math::lorentz_to_poincare_f32(&r.lorentz);
                (rad - x_radius).abs() <= radial_tol && angular_distance(&xp, &yp) <= angular_max
            })
            .map(|r| Hit {
                id: r.id,
                score: math::lorentz_distance_f32(x_lorentz, &r.lorentz),
            })
            .filter(|h| h.score > 1e-3)
            .collect();

        merge_dedup_hits(seg_batches, hot_hits, &self.hot, Some(k))
    }

    /// Tenant-wide `subtree_search` merging segments and the hot buffer (erasure-aware).
    pub fn subtree_search(
        &self,
        root_lorentz: &[f32],
        q_lorentz: &[f32],
        k: usize,
        ef: usize,
        aperture_k: f32,
    ) -> Vec<Hit> {
        if k == 0 {
            return Vec::new();
        }
        let seg_batches: Vec<Vec<Hit>> = self
            .segments
            .iter()
            .map(|s| {
                subtree_search(
                    s,
                    &self.tenant_id,
                    root_lorentz,
                    q_lorentz,
                    k,
                    ef,
                    aperture_k,
                    &self.erased,
                )
            })
            .collect();

        let root_p = math::lorentz_to_poincare_f32(root_lorentz);
        let hot_hits: Vec<Hit> = self
            .hot
            .values()
            .filter(|r| self.is_hot_admissible(r))
            .filter(|r| {
                let yp = math::lorentz_to_poincare_f32(&r.lorentz);
                math::cone_membership(&root_p, &yp, aperture_k)
            })
            .map(|r| Hit {
                id: r.id,
                score: math::lorentz_distance_f32(q_lorentz, &r.lorentz),
            })
            .collect();

        merge_dedup_hits(seg_batches, hot_hits, &self.hot, Some(k))
    }
}

/// Multi-tenant serving container isolating each tenant's RLNG segments and hot vector buffer
/// while delegating BM25 lexical indexing and the shared atomic [`ErasedSubjects`] tombstone mask
/// directly to the open [`geometerdb_index::MultiTenantIndex`] (zero copy, zero duplication).
#[derive(Default)]
pub struct MultiTenantIndex {
    tenants: HashMap<String, TenantIndex>,
    bm25_core: geometerdb_index::MultiTenantIndex,
}

impl MultiTenantIndex {
    /// Create an empty multi-tenant index with a fresh [`geometerdb_index::MultiTenantIndex`].
    pub fn new() -> Self {
        Self {
            tenants: HashMap::new(),
            bm25_core: geometerdb_index::MultiTenantIndex::new(),
        }
    }

    /// Borrow the underlying open [`geometerdb_index::MultiTenantIndex`] (shared BM25 + `ErasedSubjects`).
    pub fn core_index(&self) -> &geometerdb_index::MultiTenantIndex {
        &self.bm25_core
    }

    /// Mutably borrow the underlying open [`geometerdb_index::MultiTenantIndex`] (shared BM25 + `ErasedSubjects`).
    pub fn core_index_mut(&mut self) -> &mut geometerdb_index::MultiTenantIndex {
        &mut self.bm25_core
    }

    /// Borrow the shared atomic [`ErasedSubjects`] mask.
    pub fn erased(&self) -> &ErasedSubjects {
        self.bm25_core.erased()
    }

    /// Alias for [`Self::erased`], matching `geometerdb_index::MultiTenantIndex`.
    pub fn erased_subjects(&self) -> &ErasedSubjects {
        self.bm25_core.erased_subjects()
    }

    /// Borrow the underlying canonical [`Bm25Index`].
    pub fn bm25(&self) -> &Bm25Index {
        self.bm25_core.bm25()
    }

    /// Borrow a tenant's RLNG/hot-vector index if registered.
    pub fn tenant(&self, tenant_id: &str) -> Option<&TenantIndex> {
        self.tenants.get(tenant_id)
    }

    /// Get or lazily initialize an isolated [`TenantIndex`] for `tenant_id` sharing `bm25_core`'s
    /// atomic [`ErasedSubjects`] mask.
    pub fn tenant_mut(&mut self, tenant_id: &str) -> &mut TenantIndex {
        let erased = self.bm25_core.erased().clone();
        self.tenants
            .entry(tenant_id.to_string())
            .or_insert_with(|| TenantIndex::new(tenant_id, erased))
    }

    /// Register an immutable [`IndexedSegment`] under `tenant_id`.
    pub fn add_segment(&mut self, tenant_id: &str, seg: IndexedSegment) {
        self.tenant_mut(tenant_id).add_segment(seg);
    }

    /// Insert or update a hot vector record under `rec.tenant_id` (immediate write visibility).
    pub fn upsert_hot_vector(&mut self, rec: HotVectorRecord) {
        let tid = rec.tenant_id.clone();
        self.tenant_mut(&tid).upsert_hot_vector(rec);
    }

    /// Insert or update a BM25 document under `doc.tenant_id` (immediate write visibility).
    pub fn upsert_bm25_doc(&mut self, doc: Bm25Doc) {
        self.bm25_core.upsert_bm25_doc(doc);
    }

    /// Remove a BM25 document from `tenant_id`.
    pub fn remove_bm25_doc(&mut self, tenant_id: &str, doc_id: &str) -> bool {
        self.bm25_core.bm25_mut().remove_doc(tenant_id, doc_id)
    }

    /// Filtered pure-hyperbolic vector search strictly scoped to `tenant_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn query_vector_filtered(
        &self,
        tenant_id: &str,
        query_lorentz: &[f32],
        ef: usize,
        k: usize,
        restriction: &Restriction,
        eligible: &dyn Fn(u64) -> bool,
    ) -> Vec<Hit> {
        self.tenants.get(tenant_id).map_or_else(Vec::new, |t| {
            t.query_vector_filtered(query_lorentz, ef, k, restriction, eligible)
        })
    }

    /// Filtered product-manifold vector search strictly scoped to `tenant_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn query_vector_filtered_product(
        &self,
        tenant_id: &str,
        query_lorentz: &[f32],
        query_euclid: &[f32],
        ef: usize,
        k: usize,
        restriction: &Restriction,
        eligible: &dyn Fn(u64) -> bool,
    ) -> Vec<Hit> {
        self.tenants.get(tenant_id).map_or_else(Vec::new, |t| {
            t.query_vector_filtered_product(
                query_lorentz,
                query_euclid,
                ef,
                k,
                restriction,
                eligible,
            )
        })
    }

    /// Okapi BM25 lexical search strictly scoped to `tenant_id` with [`ErasedSubjects`] masking.
    pub fn query_bm25(&self, tenant_id: &str, query: &str, k: usize) -> Vec<Bm25Hit> {
        self.bm25_core.query_bm25(tenant_id, query, k)
    }

    /// Filtered Okapi BM25 lexical search strictly scoped to `tenant_id`.
    pub fn query_bm25_filtered<F>(
        &self,
        tenant_id: &str,
        query: &str,
        k: usize,
        predicate: F,
    ) -> Vec<Bm25Hit>
    where
        F: Fn(&Bm25DocMeta) -> bool,
    {
        self.bm25_core
            .query_bm25_filtered(tenant_id, query, k, predicate)
    }

    /// Scoped Okapi BM25 lexical search restricting posting-list scoring to `allow_doc` while
    /// enforcing [`ErasedSubjects`] zero-recall masking.
    pub fn query_bm25_scoped(
        &self,
        tenant_id: &str,
        query: &str,
        k: usize,
        allow_doc: impl Fn(&str) -> bool,
    ) -> Vec<Bm25Hit> {
        self.bm25_core
            .query_bm25_scoped(tenant_id, query, k, allow_doc)
    }

    /// Scoped candidate Okapi BM25 search over optional `allowed_doc_ids` with [`ErasedSubjects`] masking.
    pub fn query_bm25_candidates(
        &self,
        tenant_id: &str,
        query: &str,
        k: usize,
        allowed_doc_ids: Option<&HashSet<String>>,
    ) -> Vec<Bm25Hit> {
        self.bm25_core
            .query_bm25_candidates(tenant_id, query, k, allowed_doc_ids)
    }

    /// Count all live BM25 documents tagged with `(tenant_id, subject_id)` directly from metadata.
    pub fn count_bm25_docs_for_subject(&self, tenant_id: &str, subject_id: &str) -> u64 {
        self.bm25_core
            .count_bm25_docs_for_subject(tenant_id, subject_id)
    }

    /// Immediately mask and physically purge `subject_id` from `tenant_id`'s in-memory indexes
    /// (atomic `ErasedSubjects` mask + O(1) bitmap + hot vector drop + BM25 physical purge).
    pub fn purge_subject_from_memory_index(
        &mut self,
        tenant_id: &str,
        subject_id: &str,
    ) -> PurgeStats {
        let mut stats = if let Some(t) = self.tenants.get_mut(tenant_id) {
            t.purge_subject(subject_id)
        } else {
            PurgeStats::default()
        };
        stats.bm25_docs_purged += self.bm25_core.purge_subject(tenant_id, subject_id);
        stats
    }

    /// Tenant-scoped `cone_query`.
    #[allow(clippy::too_many_arguments)]
    pub fn cone_query(
        &self,
        tenant_id: &str,
        x_lorentz: &[f32],
        dir: ConeDirection,
        k: usize,
        ef: usize,
        aperture_k: f32,
    ) -> Vec<Hit> {
        self.tenants.get(tenant_id).map_or_else(Vec::new, |t| {
            t.cone_query(x_lorentz, dir, k, ef, aperture_k)
        })
    }

    /// Tenant-scoped `descendants_of`.
    #[allow(clippy::too_many_arguments)]
    pub fn descendants_of(
        &self,
        tenant_id: &str,
        x_lorentz: &[f32],
        max_radius: f32,
        k: usize,
        ef: usize,
        aperture_k: f32,
    ) -> Vec<Hit> {
        self.tenants.get(tenant_id).map_or_else(Vec::new, |t| {
            t.descendants_of(x_lorentz, max_radius, k, ef, aperture_k)
        })
    }

    /// Tenant-scoped `ancestors_of`.
    pub fn ancestors_of(
        &self,
        tenant_id: &str,
        x_lorentz: &[f32],
        angular_tol: f32,
        ef: usize,
        aperture_k: f32,
    ) -> Vec<Hit> {
        self.tenants.get(tenant_id).map_or_else(Vec::new, |t| {
            t.ancestors_of(x_lorentz, angular_tol, ef, aperture_k)
        })
    }

    /// Tenant-scoped `siblings_of`.
    #[allow(clippy::too_many_arguments)]
    pub fn siblings_of(
        &self,
        tenant_id: &str,
        x_lorentz: &[f32],
        radial_tol: f32,
        angular_max: f32,
        k: usize,
        ef: usize,
    ) -> Vec<Hit> {
        self.tenants.get(tenant_id).map_or_else(Vec::new, |t| {
            t.siblings_of(x_lorentz, radial_tol, angular_max, k, ef)
        })
    }

    /// Tenant-scoped `subtree_search`.
    #[allow(clippy::too_many_arguments)]
    pub fn subtree_search(
        &self,
        tenant_id: &str,
        root_lorentz: &[f32],
        q_lorentz: &[f32],
        k: usize,
        ef: usize,
        aperture_k: f32,
    ) -> Vec<Hit> {
        self.tenants.get(tenant_id).map_or_else(Vec::new, |t| {
            t.subtree_search(root_lorentz, q_lorentz, k, ef, aperture_k)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Arc;

    use crate::filter::all_eligible;
    use crate::rlng::graph::BuildParams;
    use crate::rlng::layers::LayerAssignment;
    use memory_storage::shared_surface::{Anchors, SegmentReader, SegmentWriter};

    const DIM: usize = 10;

    fn point(dir: &[f32], r: f32) -> Vec<f32> {
        let n = dir.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-9);
        dir.iter().map(|&x| x / n * r).collect()
    }

    fn tree_points() -> Vec<(u64, Vec<f32>)> {
        let mut axis_a = vec![0.0f32; DIM];
        axis_a[0] = 1.0;
        axis_a[1] = 0.1;
        let mut axis_b = vec![0.0f32; DIM];
        axis_b[0] = 1.0;
        axis_b[1] = 0.12;
        let mut axis_far = vec![0.0f32; DIM];
        axis_far[2] = 1.0;
        vec![
            (0, point(&axis_a, 0.2)),
            (1, point(&axis_a, 0.55)),
            (2, point(&axis_a, 0.85)),
            (3, point(&axis_b, 0.56)),
            (4, point(&axis_far, 0.8)),
        ]
    }

    fn make_segment(
        tenant: &str,
        recs: &[StorageRecord],
    ) -> (IndexedSegment, tempfile::TempDir) {
        let anchors = Anchors::generate(DIM, 32, 13);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("seg.gmsg");
        SegmentWriter::new(DIM, 0)
            .unwrap()
            .with_anchors(anchors)
            .with_tenant_id(tenant)
            .write_to_path(&path, recs)
            .unwrap();
        let reader = Arc::new(SegmentReader::open(&path).unwrap());
        let params = BuildParams {
            m: 4,
            ef_construction: 16,
            assignment: LayerAssignment::RadialBand,
            branching_bins: 3,
        };
        (IndexedSegment::new(reader, &params), dir)
    }

    fn ids(hits: &[Hit]) -> HashSet<u64> {
        hits.iter().map(|h| h.id).collect()
    }

    #[test]
    fn rlng_hierarchy_operators_agree_with_storage_brute_operators() {
        let pts = tree_points();
        let recs: Vec<StorageRecord> = pts
            .iter()
            .map(|(id, p)| StorageRecord {
                id: *id,
                external_id: format!("n_{id}"),
                tenant_id: "t_hier".to_string(),
                subject_id: None,
                plane: "world".to_string(),
                lorentz: math::poincare_to_lorentz_f32(p),
                euclid: vec![],
                payload_encrypted: vec![],
                tombstone: false,
            })
            .collect();
        let (seg, _d) = make_segment("t_hier", &recs);
        let erased = ErasedSubjects::new();
        let ef = pts.len();

        let root = math::poincare_to_lorentz_f32(&pts[0].1);
        let child = math::poincare_to_lorentz_f32(&pts[1].1);
        let leaf = math::poincare_to_lorentz_f32(&pts[2].1);

        assert_eq!(
            ids(&cone_query(
                &seg,
                "t_hier",
                &root,
                ConeDirection::Specialize,
                10,
                ef,
                operators::DEFAULT_APERTURE_K,
                &erased,
            )),
            ids(&operators::cone_query(
                seg.reader(),
                &root,
                ConeDirection::Specialize,
                10,
                operators::DEFAULT_APERTURE_K,
            ))
        );
        assert_eq!(
            ids(&descendants_of(
                &seg,
                "t_hier",
                &root,
                0.99,
                10,
                ef,
                operators::DEFAULT_APERTURE_K,
                &erased,
            )),
            ids(&operators::descendants_of(
                seg.reader(),
                &root,
                0.99,
                10,
                operators::DEFAULT_APERTURE_K,
            ))
        );
        assert_eq!(
            ids(&ancestors_of(
                &seg,
                "t_hier",
                &leaf,
                0.35,
                ef,
                operators::DEFAULT_APERTURE_K,
                &erased,
            )),
            ids(&operators::ancestors_of(
                seg.reader(),
                &leaf,
                0.35,
                operators::DEFAULT_APERTURE_K,
            ))
        );
        assert_eq!(
            ids(&siblings_of(
                &seg, "t_hier", &child, 0.05, 0.2, 10, ef, &erased,
            )),
            ids(&operators::siblings_of(
                seg.reader(),
                &child,
                0.05,
                0.2,
                10,
            ))
        );
        assert_eq!(
            ids(&subtree_search(
                &seg,
                "t_hier",
                &root,
                &leaf,
                10,
                ef,
                operators::DEFAULT_APERTURE_K,
                &erased,
            )),
            ids(&operators::subtree_search(
                seg.reader(),
                &root,
                &leaf,
                10,
                operators::DEFAULT_APERTURE_K,
            ))
        );
    }

    #[test]
    fn erased_subjects_gives_immediate_zero_recall_across_both_bm25_and_lorentz_vector_search() {
        let pts = tree_points();
        let recs: Vec<StorageRecord> = pts
            .iter()
            .map(|(id, p)| StorageRecord {
                id: *id,
                external_id: format!("ext_{id}"),
                tenant_id: "tenant_x".to_string(),
                subject_id: Some(if *id == 1 || *id == 2 {
                    "alice".to_string()
                } else {
                    "bob".to_string()
                }),
                plane: "world".to_string(),
                lorentz: math::poincare_to_lorentz_f32(p),
                euclid: vec![],
                payload_encrypted: vec![],
                tombstone: false,
            })
            .collect();
        let (seg, _d) = make_segment("tenant_x", &recs);

        let mut index = MultiTenantIndex::new();
        index.add_segment("tenant_x", seg);

        // Also add a hot vector for alice (id 99) -> immediate write visibility.
        let mut hot_dir = vec![0.0f32; DIM];
        hot_dir[0] = 1.0;
        let hot_p = point(&hot_dir, 0.54);
        let hot_lor = math::poincare_to_lorentz_f32(&hot_p);
        index.upsert_hot_vector(HotVectorRecord::from_storage_record(
            StorageRecord {
                id: 99,
                external_id: "ext_99".to_string(),
                tenant_id: "tenant_x".to_string(),
                subject_id: Some("alice".to_string()),
                plane: "world".to_string(),
                lorentz: hot_lor.clone(),
                euclid: vec![],
                payload_encrypted: vec![],
                tombstone: false,
            },
            b"/users/alice".to_vec(),
        ));

        // Add BM25 docs for alice and bob.
        index.upsert_bm25_doc(Bm25Doc {
            doc_id: "doc_alice".to_string(),
            tenant_id: "tenant_x".to_string(),
            entity_id: "ent_alice".to_string(),
            subject_id: Some("alice".to_string()),
            plane: "world".to_string(),
            authority_tier: 1,
            branch_prefix: b"/users/alice".to_vec(),
            text: "hyperbolic secret dossier alice".to_string(),
        });
        index.upsert_bm25_doc(Bm25Doc {
            doc_id: "doc_bob".to_string(),
            tenant_id: "tenant_x".to_string(),
            entity_id: "ent_bob".to_string(),
            subject_id: Some("bob".to_string()),
            plane: "world".to_string(),
            authority_tier: 1,
            branch_prefix: b"/users/bob".to_vec(),
            text: "hyperbolic public note bob".to_string(),
        });

        // Before erasure: alice is visible in hot vector, segment vector, hierarchy, and BM25.
        let vec_before = index.query_vector_filtered(
            "tenant_x",
            &hot_lor,
            16,
            10,
            &Restriction::default(),
            &all_eligible,
        );
        assert!(vec_before.iter().any(|h| h.id == 99));
        assert!(vec_before.iter().any(|h| h.id == 1));
        let bm25_before = index.query_bm25_filtered("tenant_x", "hyperbolic", 10, |_| true);
        assert_eq!(bm25_before.len(), 2);

        // Step 1: Mark erased via atomic mask ONLY (before purge) -> immediate zero recall!
        index.erased().mark_erased("tenant_x", "alice");

        let vec_after_mask = index.query_vector_filtered(
            "tenant_x",
            &hot_lor,
            16,
            10,
            &Restriction::default(),
            &all_eligible,
        );
        assert!(vec_after_mask
            .iter()
            .all(|h| h.id != 1 && h.id != 2 && h.id != 99));
        assert!(!vec_after_mask.is_empty());

        let bm25_after_mask = index.query_bm25_filtered("tenant_x", "hyperbolic", 10, |_| true);
        assert_eq!(bm25_after_mask.len(), 1);
        assert_eq!(bm25_after_mask[0].doc_id, "doc_bob");

        let root_lor = math::poincare_to_lorentz_f32(&pts[0].1);
        let desc_after_mask = index.descendants_of(
            "tenant_x",
            &root_lor,
            0.99,
            10,
            16,
            operators::DEFAULT_APERTURE_K,
        );
        assert!(desc_after_mask
            .iter()
            .all(|h| h.id != 1 && h.id != 2 && h.id != 99));

        // Step 2: Physical memory purge drops hot vectors and BM25 postings cleanly.
        let stats = index.purge_subject_from_memory_index("tenant_x", "alice");
        assert_eq!(stats.hot_vectors_removed, 1);
        assert_eq!(stats.bm25_docs_purged, 1);
        assert_eq!(stats.segment_ids_masked, 2);
        assert!(!index.bm25().contains_term("tenant_x", "dossier"));
        assert!(!index
            .core_index()
            .bm25()
            .contains_term("tenant_x", "dossier"));
    }

    #[test]
    fn filtered_cross_tenant_and_branch_isolation() {
        let mut dir_a = vec![0.0f32; DIM];
        dir_a[0] = 1.0;
        let p_a = point(&dir_a, 0.4);
        let lor_a = math::poincare_to_lorentz_f32(&p_a);

        let mut index = MultiTenantIndex::new();
        // Tenant A: two branches `/eng` (id 1) and `/hr` (id 2).
        index.upsert_hot_vector(HotVectorRecord::from_storage_record(
            StorageRecord {
                id: 1,
                external_id: "a_eng".to_string(),
                tenant_id: "tenant_a".to_string(),
                subject_id: None,
                plane: "world".to_string(),
                lorentz: lor_a.clone(),
                euclid: vec![],
                payload_encrypted: vec![],
                tombstone: false,
            },
            b"/eng/backend".to_vec(),
        ));
        index.upsert_hot_vector(HotVectorRecord::from_storage_record(
            StorageRecord {
                id: 2,
                external_id: "a_hr".to_string(),
                tenant_id: "tenant_a".to_string(),
                subject_id: None,
                plane: "world".to_string(),
                lorentz: lor_a.clone(),
                euclid: vec![],
                payload_encrypted: vec![],
                tombstone: false,
            },
            b"/hr/payroll".to_vec(),
        ));
        // Tenant B: same coordinates & branch `/eng` (id 100).
        index.upsert_hot_vector(HotVectorRecord::from_storage_record(
            StorageRecord {
                id: 100,
                external_id: "b_eng".to_string(),
                tenant_id: "tenant_b".to_string(),
                subject_id: None,
                plane: "world".to_string(),
                lorentz: lor_a.clone(),
                euclid: vec![],
                payload_encrypted: vec![],
                tombstone: false,
            },
            b"/eng/backend".to_vec(),
        ));

        index.upsert_bm25_doc(Bm25Doc {
            doc_id: "a_eng_doc".to_string(),
            tenant_id: "tenant_a".to_string(),
            entity_id: "e1".to_string(),
            subject_id: None,
            plane: "world".to_string(),
            authority_tier: 1,
            branch_prefix: b"/eng/backend".to_vec(),
            text: "confidential roadmap launch".to_string(),
        });
        index.upsert_bm25_doc(Bm25Doc {
            doc_id: "a_hr_doc".to_string(),
            tenant_id: "tenant_a".to_string(),
            entity_id: "e2".to_string(),
            subject_id: None,
            plane: "world".to_string(),
            authority_tier: 1,
            branch_prefix: b"/hr/payroll".to_vec(),
            text: "confidential roadmap salary".to_string(),
        });
        index.upsert_bm25_doc(Bm25Doc {
            doc_id: "b_eng_doc".to_string(),
            tenant_id: "tenant_b".to_string(),
            entity_id: "e3".to_string(),
            subject_id: None,
            plane: "world".to_string(),
            authority_tier: 1,
            branch_prefix: b"/eng/backend".to_vec(),
            text: "confidential roadmap launch".to_string(),
        });

        // Vector query for tenant_a restricted to branch `/eng` (id 1 only).
        let eng_only_ids: HashSet<u64> = [1].into_iter().collect();
        let vec_a = index.query_vector_filtered(
            "tenant_a",
            &lor_a,
            16,
            10,
            &Restriction::default(),
            &|id| eng_only_ids.contains(&id),
        );
        assert_eq!(vec_a.len(), 1);
        assert_eq!(vec_a[0].id, 1);

        // BM25 query for tenant_a restricted to branch `/eng` never sees `/hr` or tenant_b.
        let bm25_a = index.query_bm25_filtered("tenant_a", "confidential roadmap", 10, |m| {
            m.branch_prefix.starts_with(b"/eng")
        });
        assert_eq!(bm25_a.len(), 1);
        assert_eq!(bm25_a[0].doc_id, "a_eng_doc");

        // Tenant B query never sees tenant A records.
        let vec_b = index.query_vector_filtered(
            "tenant_b",
            &lor_a,
            16,
            10,
            &Restriction::default(),
            &all_eligible,
        );
        assert_eq!(vec_b.len(), 1);
        assert_eq!(vec_b[0].id, 100);
    }
}
