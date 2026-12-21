// Purpose: Pure-Rust hyperbolic (`c = 1.0`) and product-manifold (`ℍ^p × ℝ^q`) geodesic path
//          interpolation via `exp_x(t · log_x(y))` in `f64` for conceptual trajectory queries.
// Architectural layer: crates/memory-query (geodesic geometry operators).
// Provenance: Ported from `semantic/query/crates/geometer-query/src/geodesic.rs` on 2026-12-07.
// Modifications: Replaced `geometer_storage::shared_surface::kernel` FFI calls with pure-Rust
//                `memory_storage::math` (`logmap_f64`, `expmap_f64`, `poincare_distance_f64`,
//                `poincare_to_lorentz_c1`) specialized to unit curvature `c = 1.0`.

//! Hyperbolic (`c = 1.0`) and product-manifold (`ℍ^p × ℝ^q`) geodesic path operators.
//!
//! Uses true Riemannian exponential/logarithmic maps `γ(t) = exp_x(t · log_x(y))` in `f64` so
//! interior waypoints lie strictly on the distance-realizing geodesic (preserving midpoint LCA
//! bowing toward the origin and the product arc-length invariant).

use memory_storage::math;

/// Sample `n` interior waypoints along the unit-curvature (`c = 1.0`) hyperbolic geodesic from
/// `from` to `to` (Poincaré ball coordinates, `f64`), at `t = i / (n + 1)` for `i = 1..=n`.
pub fn geodesic_waypoints(from: &[f64], to: &[f64], n: usize) -> Vec<Vec<f64>> {
    let v = math::logmap_f64(from, to);
    (1..=n)
        .map(|i| {
            let t = i as f64 / (n as f64 + 1.0);
            let tv: Vec<f64> = v.iter().map(|&vi| vi * t).collect();
            math::expmap_f64(from, &tv)
        })
        .collect()
}

/// Full geodesic arc length from `from` to `to` in the Poincaré ball (`c = 1.0`, `f64`).
pub fn geodesic_length(from: &[f64], to: &[f64]) -> f64 {
    math::poincare_distance_f64(from, to)
}

/// Poincaré Euclidean radius `||p||`.
pub fn radius(p: &[f64]) -> f64 {
    p.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

/// Product-manifold (`ℍ^p × ℝ^q`, `c = 1.0`) geodesic waypoints: hyperbolic factor via
/// [`geodesic_waypoints`] and Euclidean factor via linear interpolation at the identical fraction
/// `t = i / (n + 1)`, preserving `d(from, γ(t)) == t · d(from, to)`.
pub fn product_geodesic_waypoints(
    from_h: &[f64],
    from_e: &[f64],
    to_h: &[f64],
    to_e: &[f64],
    n: usize,
) -> Vec<(Vec<f64>, Vec<f64>)> {
    let wp_h = geodesic_waypoints(from_h, to_h, n);
    (1..=n)
        .map(|i| {
            let t = i as f64 / (n as f64 + 1.0);
            let e: Vec<f64> = from_e
                .iter()
                .zip(to_e)
                .map(|(&f, &tt)| (1.0 - t) * f + t * tt)
                .collect();
            (wp_h[i - 1].clone(), e)
        })
        .collect()
}

/// Lift an `f64` Poincaré ball point to canonical `(dim + 1)` `f32` Lorentz hyperboloid coordinates
/// (`c = 1.0`) for feeding waypoints into the kNN search path.
pub fn poincare_to_lorentz_c1(p: &[f64]) -> Vec<f32> {
    math::poincare_to_lorentz_c1(p)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waypoints_advance_monotonically_along_geodesic() {
        let from = vec![0.1f64, -0.2, 0.05];
        let to = vec![-0.3f64, 0.4, 0.1];
        let wp = geodesic_waypoints(&from, &to, 3);
        assert_eq!(wp.len(), 3);
        let d0 = math::poincare_distance_f64(&from, &wp[0]);
        let d1 = math::poincare_distance_f64(&from, &wp[1]);
        let d2 = math::poincare_distance_f64(&from, &wp[2]);
        assert!(d0 < d1 && d1 < d2);
    }

    #[test]
    fn midpoint_radius_dips_below_endpoints_for_cross_subtree_pair() {
        let from = vec![0.6f64, 0.0, 0.0];
        let to = vec![0.0f64, 0.6, 0.0];
        let wp = geodesic_waypoints(&from, &to, 1);
        let mid_r = radius(&wp[0]);
        assert!(mid_r < radius(&from));
        assert!(mid_r < radius(&to));
    }

    #[test]
    fn straight_radial_pair_midpoint_between_radii() {
        let from = vec![0.2f64, 0.0, 0.0];
        let to = vec![0.8f64, 0.0, 0.0];
        let wp = geodesic_waypoints(&from, &to, 1);
        let mid_r = radius(&wp[0]);
        assert!(mid_r > 0.2 && mid_r < 0.8);
    }

    fn product_distance_poincare(
        from_h: &[f64],
        from_e: &[f64],
        to_h: &[f64],
        to_e: &[f64],
    ) -> f64 {
        let dh = math::poincare_distance_f64(from_h, to_h);
        if from_e.is_empty() {
            return dh;
        }
        let de2: f64 = from_e
            .iter()
            .zip(to_e)
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        (dh * dh + de2).sqrt()
    }

    #[test]
    fn product_geodesic_waypoints_satisfy_arc_length_invariant() {
        let from_h = vec![0.1f64, -0.2, 0.05];
        let to_h = vec![-0.3f64, 0.4, 0.1];
        let from_e = vec![1.0f64, -2.0];
        let to_e = vec![3.0f64, 5.0];
        let n = 4;
        let wp = product_geodesic_waypoints(&from_h, &from_e, &to_h, &to_e, n);
        assert_eq!(wp.len(), n);
        let d_full = product_distance_poincare(&from_h, &from_e, &to_h, &to_e);
        for (i, (wh, we)) in wp.iter().enumerate() {
            let t = (i + 1) as f64 / (n as f64 + 1.0);
            let d_partial = product_distance_poincare(&from_h, &from_e, wh, we);
            assert!(
                (d_partial - t * d_full).abs() < 1e-8,
                "t={t}: d_partial={d_partial} vs t*d_full={}",
                t * d_full
            );
        }
    }

    #[test]
    fn product_geodesic_waypoints_reduce_to_pure_hyperbolic_when_euclid_empty() {
        let from_h = vec![0.1f64, -0.2, 0.05];
        let to_h = vec![-0.3f64, 0.4, 0.1];
        let wp_product = product_geodesic_waypoints(&from_h, &[], &to_h, &[], 3);
        let wp_plain = geodesic_waypoints(&from_h, &to_h, 3);
        for ((wh, we), wp) in wp_product.iter().zip(&wp_plain) {
            assert_eq!(wh, wp);
            assert!(we.is_empty());
        }
    }

    #[test]
    fn poincare_to_lorentz_c1_lifts_cleanly_to_f32() {
        let p = [0.25f64, -0.1, 0.05];
        let lor = poincare_to_lorentz_c1(&p);
        assert_eq!(lor.len(), 4);
        let mink = -lor[0] * lor[0] + lor[1..].iter().map(|v| v * v).sum::<f32>();
        assert!((mink + 1.0).abs() < 1e-5);
    }
}
