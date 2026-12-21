// Purpose: Plain-Rust explainable hyperbolic retrieval descriptors (`GeometricExplanation`,
//          `DepthRelation`, `explain_pair`) decoupled from Tonic/Prost.
// Architectural layer: crates/memory-query (retrieval explainability).
// Provenance: Ported from `semantic/query/crates/geometer-query/src/explain.rs` on 2026-12-07.
// Modifications: Decoupled from `pb::GeometricExplanation` (Tonic/Prost) into standalone
//                `Serialize`/`Deserialize` Rust structs; replaced FFI kernel calls with pure-Rust
//                `memory_storage::shared_surface::{angular_distance, depth_from_poincare, math,
//                operators::radius_from_depth}` (`c = 1.0`).

//! Explainable hyperbolic retrieval (`GeometricExplanation` and `DepthRelation`).
//!
//! Computes geodesic distance, radial specificity alignment, angular similarity (`1 - angle/π`),
//! entailment-cone membership, and human-readable depth/topic descriptions directly from Lorentz
//! coordinates at unit curvature `c = 1.0`.

use memory_storage::shared_surface::{angular_distance, depth_from_poincare, math, operators};
use serde::{Deserialize, Serialize};

/// Plain-Rust geometric explanation attached to a vector-matched retrieval hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeometricExplanation {
    pub geodesic_distance: f32,
    pub radial_alignment: f32,
    pub angular_similarity: f32,
    pub in_query_cone: bool,
    pub depth_description: String,
    pub topic_description: String,
}

/// Ground-truth depth relation between query specificity and candidate specificity.
#[derive(Debug, PartialEq, Eq, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepthRelation {
    MoreGeneral,
    Same,
    MoreSpecific,
}

/// Classify the depth relation asserted by `explain_pair` for a `(query_radius, cand_radius)` pair.
pub fn asserted_relation(query_radius: f32, cand_radius: f32) -> DepthRelation {
    let d = cand_radius - query_radius;
    if d > 0.15 {
        DepthRelation::MoreSpecific
    } else if d < -0.15 {
        DepthRelation::MoreGeneral
    } else {
        DepthRelation::Same
    }
}

/// Compute a [`GeometricExplanation`] for candidate `cand_lorentz` relative to `query_lorentz`
/// at unit curvature `c = 1.0` with entailment-cone aperture `aperture_k`.
pub fn explain_pair(
    query_lorentz: &[f32],
    cand_lorentz: &[f32],
    aperture_k: f32,
) -> GeometricExplanation {
    let query_p = math::lorentz_to_poincare_f32(query_lorentz);
    let query_radius = operators::radius_from_depth(depth_from_poincare(&query_p));
    let cand_p = math::lorentz_to_poincare_f32(cand_lorentz);
    let cand_radius = operators::radius_from_depth(depth_from_poincare(&cand_p));
    let geodesic = math::lorentz_distance_f32(query_lorentz, cand_lorentz);

    explain_poincare_pair(&query_p, query_radius, &cand_p, cand_radius, geodesic, aperture_k)
}

/// Compute a [`GeometricExplanation`] reusing precomputed Poincaré coordinates, radii, and
/// geodesic distance (zero redundant distance computation during re-ranking).
pub fn explain_poincare_pair(
    query_poincare: &[f32],
    query_radius: f32,
    cand_poincare: &[f32],
    cand_radius: f32,
    geodesic: f32,
    aperture_k: f32,
) -> GeometricExplanation {
    // Signed radial difference: positive => candidate is MORE specific than query.
    let radial_diff = cand_radius - query_radius;
    let angular_dist = angular_distance(query_poincare, cand_poincare) / std::f32::consts::PI;
    let in_cone = math::cone_membership(query_poincare, cand_poincare, aperture_k);

    let depth_description = if radial_diff.abs() < 0.05 {
        "at approximately the same specificity level as your query"
    } else if radial_diff > 0.15 {
        "more specific than your query — a detailed sub-topic"
    } else if radial_diff < -0.15 {
        "more general than your query — a broader context"
    } else {
        "slightly different specificity from your query"
    };

    let topic_description = if angular_dist < 0.1 {
        "in exactly the same topic area"
    } else if angular_dist < 0.3 {
        "in a closely related topic area"
    } else {
        "in an adjacent topic area"
    };

    GeometricExplanation {
        geodesic_distance: geodesic,
        radial_alignment: 1.0 - radial_diff.abs().min(1.0),
        angular_similarity: 1.0 - angular_dist,
        in_query_cone: in_cone,
        depth_description: depth_description.to_string(),
        topic_description: topic_description.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memory_storage::DEFAULT_APERTURE_K;

    #[test]
    fn explain_pair_detects_more_specific_in_cone_child() {
        let parent = math::poincare_to_lorentz_f32(&[0.3, 0.0, 0.0]);
        let child = math::poincare_to_lorentz_f32(&[0.7, 0.0, 0.0]);
        let exp = explain_pair(&parent, &child, DEFAULT_APERTURE_K);
        assert!(exp.geodesic_distance > 0.0);
        assert!(exp.in_query_cone);
        assert!((exp.angular_similarity - 1.0).abs() < 1e-4);
        assert!(exp.depth_description.contains("more specific"));
        assert_eq!(asserted_relation(0.3, 0.7), DepthRelation::MoreSpecific);
        assert_eq!(asserted_relation(0.7, 0.3), DepthRelation::MoreGeneral);
        assert_eq!(asserted_relation(0.5, 0.52), DepthRelation::Same);
    }
}
