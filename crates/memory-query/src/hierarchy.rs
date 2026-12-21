// Purpose: Hybrid hierarchy operators combining Exact Ultrametric Prefix Skeleton discrete
//          operators (`is_ancestor`, `lca`, `within_branch`, `specificity_band`,
//          `resolve_effective_rules`) with RLNG/Lorentz geometric hierarchy operators
//          (`descendants_of`, `ancestors_of`, `siblings_of`, `subtree_search`) under ADR 0002's
//          strict discrete-prefix & ACL precedence invariant.
// Architectural layer: crates/memory-query (ETC discrete + Lorentz geometric hierarchy operators).
// Provenance: Ported from `semantic/query/crates/geometer-query/src/hierarchy.rs` on 2026-12-07.
// Modifications: Unified `memory_core::taxonomy::TaxonomySkeleton` exact prefix operators with
//                `memory_index::serve::TenantIndex` RLNG-accelerated geometric operators, enforcing
//                ADR 0002's precedence invariant (discrete ETC prefix & ACL admission ALWAYS bounds
//                geometric results) and zero Zig FFI.

//! Hybrid ETC discrete + Lorentz/RLNG geometric hierarchy operators (ADR 0002).
//!
//! ## ADR 0002 Precedence Invariant
//! Exact discrete taxonomy prefix membership and ACL authorization ALWAYS take strict precedence
//! over continuous hyperbolic entailment-cone geometry. Every geometric operator in this module
//! takes an explicit `discrete_admit: &dyn Fn(u64) -> bool` fence so unauthorized or out-of-branch
//! vectors can never leak into results or displace eligible top-`k` hits.

use std::collections::BTreeMap;

use memory_core::taxonomy::TaxonomySkeleton;
use memory_index::TenantIndex;
use memory_storage::operators::{self, Hit, DEFAULT_APERTURE_K};
use serde_json::Value;

/// Default RLNG traversal breadth for geometric hierarchy pool expansion.
pub const HIERARCHY_EF: usize = 400;

// ---------------------------------------------------------------------------
// 1. Exact Ultrametric Prefix Skeleton discrete operators (ADR 0002)
// ---------------------------------------------------------------------------

/// Exact ancestry test on the compiled taxonomy skeleton: `true` iff `ancestor_id` is an ancestor
/// of (or equal to) `descendant_id` on the primary prefix skeleton.
pub fn is_ancestor(skeleton: &TaxonomySkeleton, ancestor_id: &str, descendant_id: &str) -> bool {
    skeleton.is_ancestor(ancestor_id, descendant_id)
}

/// Exact Lowest Common Ancestor `node_uuid` on the compiled taxonomy skeleton.
pub fn lca(skeleton: &TaxonomySkeleton, a_id: &str, b_id: &str) -> Option<String> {
    skeleton.lca(a_id, b_id)
}

/// Exact subtree membership test with optional `max_depth_delta` bound.
pub fn within_branch(
    skeleton: &TaxonomySkeleton,
    branch_id: &str,
    candidate_id: &str,
    max_depth_delta: Option<usize>,
) -> bool {
    skeleton.within_branch(branch_id, candidate_id, max_depth_delta)
}

/// Exact depth specificity band predicate: `min_depth <= depth(node_id) <= max_depth`.
pub fn specificity_band(
    skeleton: &TaxonomySkeleton,
    node_id: &str,
    min_depth: usize,
    max_depth: usize,
) -> bool {
    skeleton.specificity_band(node_id, min_depth, max_depth)
}

/// Deterministic root-to-leaf rule fold where descendant rule keys override ancestor keys.
pub fn resolve_effective_rules(
    skeleton: &TaxonomySkeleton,
    node_id: &str,
) -> Option<BTreeMap<String, Value>> {
    skeleton.resolve_effective_rules(node_id)
}

/// Deterministic root-to-leaf rule fold with strictest-minimum semantics on specified numeric keys
/// (e.g. `max_refund_usd`).
pub fn resolve_effective_rules_with_strict_min(
    skeleton: &TaxonomySkeleton,
    node_id: &str,
    strictest_min_keys: &[&str],
) -> Option<BTreeMap<String, Value>> {
    skeleton.resolve_effective_rules_with_strict_min(node_id, strictest_min_keys)
}

/// Enumerate all `node_uuid`s inside `branch_id`'s exact subtree.
pub fn subtree_members(skeleton: &TaxonomySkeleton, branch_id: &str) -> Vec<String> {
    skeleton.subtree_members(branch_id)
}

// ---------------------------------------------------------------------------
// 2. Lorentz / RLNG geometric hierarchy operators bounded by discrete fence
// ---------------------------------------------------------------------------

fn effective_aperture(aperture_k: f32) -> f32 {
    if aperture_k > 0.0 {
        aperture_k
    } else {
        DEFAULT_APERTURE_K
    }
}

fn filter_and_truncate(
    hits: Vec<Hit>,
    k: Option<usize>,
    discrete_admit: &dyn Fn(u64) -> bool,
) -> Vec<Hit> {
    let mut out: Vec<Hit> = hits
        .into_iter()
        .filter(|h| discrete_admit(h.id))
        .collect();
    out.sort_unstable_by(|a, b| a.score.total_cmp(&b.score).then_with(|| a.id.cmp(&b.id)));
    if let Some(limit) = k {
        out.truncate(limit);
    }
    out
}

/// More-specific points within `cone(x)` up to `max_radius`, strictly bounded by `discrete_admit`
/// (ETC prefix + ACL fence per ADR 0002).
pub fn descendants_of(
    index: &TenantIndex,
    x_lorentz: &[f32],
    max_radius: f32,
    k: usize,
    aperture_k: f32,
    discrete_admit: &dyn Fn(u64) -> bool,
) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let ak = effective_aperture(aperture_k);
    // Oversample candidate pool before discrete fence so unauthorized neighbors never starve `k`.
    let pool_k = k.max(HIERARCHY_EF);
    let raw = index.descendants_of(x_lorentz, max_radius, pool_k, HIERARCHY_EF.max(k), ak);
    filter_and_truncate(raw, Some(k), discrete_admit)
}

/// More-general points (`x ∈ cone(y)`) within `angular_tol`, strictly bounded by `discrete_admit`.
pub fn ancestors_of(
    index: &TenantIndex,
    x_lorentz: &[f32],
    angular_tol: f32,
    aperture_k: f32,
    discrete_admit: &dyn Fn(u64) -> bool,
) -> Vec<Hit> {
    let ak = effective_aperture(aperture_k);
    let raw = index.ancestors_of(x_lorentz, angular_tol, HIERARCHY_EF, ak);
    filter_and_truncate(raw, None, discrete_admit)
}

/// Siblings within radial band `|r(y) - r(x)| <= radial_tol` and angular sector `<= angular_max`,
/// strictly bounded by `discrete_admit`.
pub fn siblings_of(
    index: &TenantIndex,
    x_lorentz: &[f32],
    radial_tol: f32,
    angular_max: f32,
    k: usize,
    discrete_admit: &dyn Fn(u64) -> bool,
) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let pool_k = k.max(HIERARCHY_EF);
    let raw = index.siblings_of(x_lorentz, radial_tol, angular_max, pool_k, HIERARCHY_EF.max(k));
    filter_and_truncate(raw, Some(k), discrete_admit)
}

/// kNN of `q_lorentz` restricted to `cone(root_lorentz)` AND strictly bounded by `discrete_admit`.
pub fn subtree_search(
    index: &TenantIndex,
    root_lorentz: &[f32],
    q_lorentz: &[f32],
    k: usize,
    aperture_k: f32,
    discrete_admit: &dyn Fn(u64) -> bool,
) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let ak = effective_aperture(aperture_k);
    let pool_k = k.max(HIERARCHY_EF);
    let raw = index.subtree_search(root_lorentz, q_lorentz, pool_k, HIERARCHY_EF.max(k), ak);
    filter_and_truncate(raw, Some(k), discrete_admit)
}

/// Closed-form approximate geometric LCA (Einstein gyromidpoint pulled toward the origin by
/// `pull ∈ (0, 1]`). For exact taxonomy LCA, use [`lca`] on [`TaxonomySkeleton`].
pub fn geometric_lca(x_poincare: &[f32], y_poincare: &[f32], pull: f32) -> Vec<f32> {
    operators::lca(x_poincare, y_poincare, pull)
}

#[cfg(test)]
mod tests {
    use super::*;
    use memory_core::taxonomy::TaxonomyNodeInput;
    use memory_index::{ErasedSubjects, HotVectorRecord};
    use memory_storage::math;
    use serde_json::json;

    #[test]
    fn discrete_prefix_precedence_bounds_geometric_descendants() {
        let skel = TaxonomySkeleton::compile(vec![
            TaxonomyNodeInput {
                node_uuid: "org".into(),
                label: "Org".into(),
                parent_uuid: None,
                secondary_parents: vec![],
                rules: BTreeMap::from([("max_refund_usd".into(), json!(500))]),
            },
            TaxonomyNodeInput {
                node_uuid: "emea".into(),
                label: "EMEA".into(),
                parent_uuid: Some("org".into()),
                secondary_parents: vec![],
                rules: BTreeMap::from([("max_refund_usd".into(), json!(250))]),
            },
            TaxonomyNodeInput {
                node_uuid: "apac".into(),
                label: "APAC".into(),
                parent_uuid: Some("org".into()),
                secondary_parents: vec![],
                rules: BTreeMap::from([("max_refund_usd".into(), json!(400))]),
            },
        ])
        .unwrap();

        assert!(is_ancestor(&skel, "org", "emea"));
        assert_eq!(lca(&skel, "emea", "apac").as_deref(), Some("org"));
        assert!(within_branch(&skel, "org", "emea", Some(1)));
        assert!(specificity_band(&skel, "emea", 1, 1));
        assert_eq!(
            resolve_effective_rules(&skel, "emea")
                .unwrap()
                .get("max_refund_usd"),
            Some(&json!(250))
        );

        // Two vectors placed in the exact same geometric cone, but ID 2 belongs to EMEA (denied)
        // while ID 1 belongs to APAC (allowed). ADR 0002 discrete fence MUST exclude ID 2!
        let mut idx = TenantIndex::new("t1", ErasedSubjects::new());
        let root_lor = math::poincare_to_lorentz_f32(&[0.2, 0.0, 0.0, 0.0]);
        let child_a = math::poincare_to_lorentz_f32(&[0.5, 0.0, 0.0, 0.0]);
        let child_b = math::poincare_to_lorentz_f32(&[0.52, 0.0, 0.0, 0.0]);

        idx.upsert_hot_vector(HotVectorRecord {
            id: 1,
            external_id: "apac_fact".into(),
            tenant_id: "t1".into(),
            subject_id: None,
            plane: "world".into(),
            branch_prefix: skel.get("apac").unwrap().prefix.as_bytes().to_vec(),
            lorentz: child_a,
            euclid: vec![],
            depth: memory_storage::lorentz::depth_from_poincare(&[0.5, 0.0, 0.0, 0.0]),
            tombstone: false,
        });
        idx.upsert_hot_vector(HotVectorRecord {
            id: 2,
            external_id: "emea_fact".into(),
            tenant_id: "t1".into(),
            subject_id: None,
            plane: "world".into(),
            branch_prefix: skel.get("emea").unwrap().prefix.as_bytes().to_vec(),
            lorentz: child_b,
            euclid: vec![],
            depth: memory_storage::lorentz::depth_from_poincare(&[0.52, 0.0, 0.0, 0.0]),
            tombstone: false,
        });

        let hits = descendants_of(&idx, &root_lor, 0.99, 5, DEFAULT_APERTURE_K, &|id| id == 1);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 1);
    }
}
