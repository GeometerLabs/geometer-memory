// Purpose: Pure-Rust hyperbolic entailment-cone and hierarchy operators over `SegmentReader` (`c = 1.0`).
// Architectural layer: crates/memory-storage (pure-Rust storage engine operators).
// Provenance: Ported from `semantic/storage/crates/geometer-storage/src/operators.rs` on 2026-12-07.
// Modifications: Replaced `geometer_kernel` FFI calls with pure-Rust `crate::math` primitives
//                specialized to `c = 1.0`, defined local `Hit` struct, and updated tests to use
//                `SegmentWriter` / `StorageRecord`.

//! Hyperbolic hierarchy and entailment-cone operators at unit curvature `c = 1.0`.
//!
//! Computes `cone_query`, `descendants_of`, `ancestors_of`, `siblings_of`, `subtree_search`,
//! and approximate `lca` directly from stored canonical Lorentz coordinates and horospherical
//! depth over a [`SegmentReader`].

use serde::{Deserialize, Serialize};

use crate::lorentz::{angular_distance, depth_from_poincare};
use crate::math;
use crate::segment::SegmentReader;

/// Default entailment-cone aperture constant `K`.
pub const DEFAULT_APERTURE_K: f32 = 0.1;

/// Direction of an entailment-cone query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConeDirection {
    /// More specific: `{ y : y ∈ cone(x) }`.
    Specialize,
    /// More general: `{ y : x ∈ cone(y) }`.
    Generalize,
}

/// Ranked query hit returned by brute-scan hierarchy operators.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Hit {
    pub id: u64,
    pub score: f32,
}

/// Poincaré radius `||p||` from stored horospherical depth `ρ = ln(1 - ||p||^2)`:
/// `||p|| = sqrt(max(1 - e^ρ, 0))`.
pub fn radius_from_depth(depth: f32) -> f32 {
    (1.0 - depth.exp()).max(0.0).sqrt()
}

fn live_candidates(seg: &SegmentReader) -> impl Iterator<Item = (usize, Vec<f32>, f32)> + '_ {
    (0..seg.n).filter(|&i| !seg.is_tombstoned(i)).map(|i| {
        let p = math::lorentz_to_poincare_f32(&seg.lorentz(i));
        let r = radius_from_depth(seg.depth(i));
        (i, p, r)
    })
}

/// kNN restricted to the entailment cone of `x` (`c = 1.0`).
/// Ranked ascending by Lorentz geodesic distance to `x`.
pub fn cone_query(
    seg: &SegmentReader,
    x_lorentz: &[f32],
    dir: ConeDirection,
    k: usize,
    aperture_k: f32,
) -> Vec<Hit> {
    let xp = math::lorentz_to_poincare_f32(x_lorentz);
    let mut hits: Vec<Hit> = live_candidates(seg)
        .filter(|(_, yp, _)| match dir {
            ConeDirection::Specialize => math::cone_membership(&xp, yp, aperture_k),
            ConeDirection::Generalize => math::cone_membership(yp, &xp, aperture_k),
        })
        .map(|(i, _, _)| Hit {
            id: seg.id(i),
            score: math::lorentz_distance_f32(x_lorentz, &seg.lorentz(i)),
        })
        .collect();
    hits.sort_unstable_by(|a, b| a.score.total_cmp(&b.score));
    hits.truncate(k);
    hits
}

/// More-specific points within a radial band:
/// `y ∈ cone(x)` ∩ `radius(x) <= radius(y) <= max_radius`, ranked by Lorentz distance to `x`.
pub fn descendants_of(
    seg: &SegmentReader,
    x_lorentz: &[f32],
    max_radius: f32,
    k: usize,
    aperture_k: f32,
) -> Vec<Hit> {
    let xp = math::lorentz_to_poincare_f32(x_lorentz);
    let x_radius = radius_from_depth(depth_from_poincare(&xp));
    let mut hits: Vec<Hit> = live_candidates(seg)
        .filter(|(_, _, r)| *r >= x_radius && *r <= max_radius)
        .filter(|(_, yp, _)| math::cone_membership(&xp, yp, aperture_k))
        .map(|(i, _, _)| Hit {
            id: seg.id(i),
            score: math::lorentz_distance_f32(x_lorentz, &seg.lorentz(i)),
        })
        .collect();
    hits.sort_unstable_by(|a, b| a.score.total_cmp(&b.score));
    hits.truncate(k);
    hits
}

/// Full set of more-general points: `x ∈ cone(y)` ∩ `angular_distance(x, y) <= angular_tol`,
/// sorted ascending by Lorentz distance to `x`.
pub fn ancestors_of(
    seg: &SegmentReader,
    x_lorentz: &[f32],
    angular_tol: f32,
    aperture_k: f32,
) -> Vec<Hit> {
    let xp = math::lorentz_to_poincare_f32(x_lorentz);
    let mut hits: Vec<Hit> = live_candidates(seg)
        .filter(|(_, yp, _)| {
            math::cone_membership(yp, &xp, aperture_k) && angular_distance(&xp, yp) <= angular_tol
        })
        .map(|(i, _, _)| Hit {
            id: seg.id(i),
            score: math::lorentz_distance_f32(x_lorentz, &seg.lorentz(i)),
        })
        .collect();
    hits.sort_unstable_by(|a, b| a.score.total_cmp(&b.score));
    hits
}

/// Siblings within radial band `|radius(y) - radius(x)| <= radial_tol` and angular sector
/// `angular_distance(x, y) <= angular_max`, excluding `x` itself (`score > 1e-6`).
pub fn siblings_of(
    seg: &SegmentReader,
    x_lorentz: &[f32],
    radial_tol: f32,
    angular_max: f32,
    k: usize,
) -> Vec<Hit> {
    let xp = math::lorentz_to_poincare_f32(x_lorentz);
    let x_radius = radius_from_depth(depth_from_poincare(&xp));
    let mut hits: Vec<Hit> = live_candidates(seg)
        .filter(|(_, _, r)| (*r - x_radius).abs() <= radial_tol)
        .filter(|(_, yp, _)| angular_distance(&xp, yp) <= angular_max)
        .map(|(i, _, _)| Hit {
            id: seg.id(i),
            score: math::lorentz_distance_f32(x_lorentz, &seg.lorentz(i)),
        })
        .filter(|h| h.score > 1e-3)
        .collect();
    hits.sort_unstable_by(|a, b| a.score.total_cmp(&b.score));
    hits.truncate(k);
    hits
}

/// Standard kNN of `q_lorentz` restricted to `cone(root_lorentz)`.
pub fn subtree_search(
    seg: &SegmentReader,
    root_lorentz: &[f32],
    q_lorentz: &[f32],
    k: usize,
    aperture_k: f32,
) -> Vec<Hit> {
    let root_p = math::lorentz_to_poincare_f32(root_lorentz);
    let mut hits: Vec<Hit> = live_candidates(seg)
        .filter(|(_, yp, _)| math::cone_membership(&root_p, yp, aperture_k))
        .map(|(i, _, _)| Hit {
            id: seg.id(i),
            score: math::lorentz_distance_f32(q_lorentz, &seg.lorentz(i)),
        })
        .collect();
    hits.sort_unstable_by(|a, b| a.score.total_cmp(&b.score));
    hits.truncate(k);
    hits
}

/// Closed-form approximate lowest common ancestor: Einstein gyromidpoint pulled toward
/// the origin by `pull ∈ (0, 1]` (`c = 1.0`).
pub fn lca(x_poincare: &[f32], y_poincare: &[f32], pull: f32) -> Vec<f32> {
    let mid = math::poincare_midpoint_f32(x_poincare, y_poincare);
    mid.into_iter().map(|m| m * pull).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::{SegmentWriter, StorageRecord};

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
                external_id: format!("n_{id}"),
                tenant_id: "t_op".into(),
                subject_id: None,
                plane: "world".into(),
                lorentz: math::poincare_to_lorentz_f32(p),
                euclid: vec![],
                payload_encrypted: vec![],
                tombstone: false,
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("op.gmsg");
        SegmentWriter::new(DIM, 0)
            .unwrap()
            .write_to_path(&path, &recs)
            .unwrap();
        (SegmentReader::open(&path).unwrap(), dir)
    }

    fn tree_points() -> Vec<(u64, Vec<f32>)> {
        let axis_a = [1.0f32, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let axis_b = [1.0f32, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let axis_far = [0.0f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        vec![
            (0, point(&axis_a, 0.2)),
            (1, point(&axis_a, 0.55)),
            (2, point(&axis_a, 0.85)),
            (3, point(&axis_b, 0.56)),
            (4, point(&axis_far, 0.8)),
        ]
    }

    #[test]
    fn descendants_ancestors_siblings_subtree_and_lca_work() {
        let pts = tree_points();
        let (seg, _d) = seg_from(&pts);

        let root_lor = math::poincare_to_lorentz_f32(&pts[0].1);
        let desc = descendants_of(&seg, &root_lor, 0.99, 10, DEFAULT_APERTURE_K);
        let desc_ids: std::collections::HashSet<u64> = desc.iter().map(|h| h.id).collect();
        assert!(!desc_ids.contains(&4));
        assert!(desc_ids.contains(&1));

        let leaf_lor = math::poincare_to_lorentz_f32(&pts[2].1);
        let anc = ancestors_of(&seg, &leaf_lor, 0.35, DEFAULT_APERTURE_K);
        let anc_ids: std::collections::HashSet<u64> = anc.iter().map(|h| h.id).collect();
        assert!(anc_ids.contains(&0));
        assert!(!anc_ids.contains(&4));

        let child_lor = math::poincare_to_lorentz_f32(&pts[1].1);
        let sibs = siblings_of(&seg, &child_lor, 0.05, 0.2, 5);
        assert!(sibs.iter().any(|h| h.id == 3));
        assert!(!sibs.iter().any(|h| h.id == 1));

        let sub = subtree_search(&seg, &root_lor, &leaf_lor, 10, DEFAULT_APERTURE_K);
        assert!(!sub.iter().any(|h| h.id == 4));

        let x = point(&[1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.7);
        let y = point(&[1.0, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.7);
        let anc_pt = lca(&x, &y, 0.6);
        let rn = |v: &[f32]| v.iter().map(|&t| t * t).sum::<f32>().sqrt();
        assert!(rn(&anc_pt) < rn(&x));
    }
}
