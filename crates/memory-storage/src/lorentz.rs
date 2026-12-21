// Purpose: Lorentz/Poincaré helpers and boundary-stable horospherical depth re-ranking (`c = 1.0`).
// Architectural layer: crates/memory-storage (pure-Rust hyperbolic geometry helpers).
// Provenance: Ported from `semantic/storage/crates/geometer-storage/src/lorentz.rs` on 2026-12-07.
// Modifications: Replaced `geometer_kernel` FFI calls with pure-Rust `crate::math` primitives and
//                embedded the mpmath-validated golden fixture from
//                `semantic/audit/calibration/product_manifold_golden.json` directly in unit tests
//                so tests are self-contained inside `memory/`.

//! Lorentz/Poincaré helpers and the horospherical depth used for boundary-stable
//! re-ranking.
//!
//! Canonical stored representation is Lorentz `(x_0, x_1..x_dim)`, `(dim+1)` floats at `c = 1.0`.
//! Horospherical depth `ρ = ln(1 - ||p||^2)` avoids catastrophic cancellation near the boundary.

use crate::math;

/// Squared Euclidean norm of a Poincaré point.
pub fn poincare_norm_sq(p: &[f32]) -> f64 {
    p.iter().map(|&v| (v as f64) * (v as f64)).sum()
}

/// Horospherical depth `ρ = ln(1 - ||p||^2)` from a Poincaré point (`c = 1.0`).
/// Floors the argument so a point numerically at/over the boundary stays finite.
pub fn depth_from_poincare(p: &[f32]) -> f32 {
    let one_minus = (1.0 - poincare_norm_sq(p)).max(1e-300);
    one_minus.ln() as f32
}

/// Boundary-stable Busemann `B_ξ(x) = ln||p - û||^2 - ρ`.
///
/// `lorentz` is the candidate's `(dim+1)` Lorentz vector; `depth` is its stored `ρ`;
/// `xi_dir` is the query's unit ideal-boundary direction `û` (length `dim`).
pub fn busemann_depth(lorentz: &[f32], depth: f32, xi_dir: &[f32]) -> f64 {
    let p = math::lorentz_to_poincare_f32(lorentz);
    debug_assert_eq!(p.len(), xi_dir.len());
    let mut p2 = 0.0f64;
    let mut dot = 0.0f64;
    for (&pi, &ui) in p.iter().zip(xi_dir.iter()) {
        p2 += (pi as f64) * (pi as f64);
        dot += (pi as f64) * (ui as f64);
    }
    let d2 = (p2 - 2.0 * dot + 1.0).max(1e-300);
    d2.ln() - depth as f64
}

/// Angle between the radial directions of two Poincaré points, in radians.
pub fn angular_distance(a: &[f32], b: &[f32]) -> f32 {
    let na = a.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let nb = b.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if na < 1e-12 || nb < 1e-12 {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(&x, &y)| x * y).sum();
    (dot / (na * nb)).clamp(-1.0, 1.0).acos()
}

/// Lift a unit boundary direction `û` (length `dim`) to the future-pointing null
/// vector `ξ = (1, û)` (length `dim+1`).
pub fn null_vector_from_dir(xi_dir: &[f32]) -> Vec<f32> {
    let mut xi = Vec::with_capacity(xi_dir.len() + 1);
    xi.push(1.0);
    xi.extend_from_slice(xi_dir);
    xi
}

/// Minkowski inner product `⟨u,v⟩_L = -u_0 v_0 + Σ u_i v_i` on two `(dim+1)` Lorentz
/// vectors, accumulated left-to-right in `f32` to preserve exact order-equivalence with
/// [`math::lorentz_distance_f32`].
pub fn minkowski_inner(u: &[f32], v: &[f32]) -> f32 {
    debug_assert_eq!(u.len(), v.len());
    let mut acc = -u[0] * v[0];
    for i in 1..u.len() {
        acc += u[i] * v[i];
    }
    acc
}

/// Product-manifold (`ℍ^p × ℝ^q`) distance: `sqrt(d_H(xh, yh)^2 + ||xe - ye||^2)`.
///
/// Empty `xe`/`ye` (`euclid_dim == 0`) reduces identically to [`math::lorentz_distance_f32`].
/// Panics if `xe.len() != ye.len()` so a mismatched query dimension never silently degrades.
pub fn product_distance(xh: &[f32], xe: &[f32], yh: &[f32], ye: &[f32]) -> f32 {
    let dh = math::lorentz_distance_f32(xh, yh);
    if xe.is_empty() && ye.is_empty() {
        return dh;
    }
    assert_eq!(
        xe.len(),
        ye.len(),
        "product_distance: euclid factor length mismatch ({} vs {})",
        xe.len(),
        ye.len()
    );
    let de_sq: f64 = xe
        .iter()
        .zip(ye)
        .map(|(&a, &b)| ((a - b) as f64) * ((a - b) as f64))
        .sum();
    ((dh as f64) * (dh as f64) + de_sq).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_aware_busemann_beats_naive_f32_on_the_ray() {
        let dim = 8;
        for &r in &[0.5f32, 0.9, 0.99, 0.999, 0.9999] {
            let mut p = vec![0.0f32; dim];
            p[0] = r;
            let lor = math::poincare_to_lorentz_f32(&p);
            let depth = depth_from_poincare(&p);
            let mut udir = vec![0.0f32; dim];
            udir[0] = 1.0;

            let truth = -2.0 * (r as f64).atanh();
            let b_depth = busemann_depth(&lor, depth, &udir);
            let xi32 = null_vector_from_dir(&udir);
            let b_naive = math::busemann_lorentz_f32(&lor, &xi32) as f64;

            assert!(
                (b_depth - truth).abs() < 5e-3,
                "r={r}: depth-aware {b_depth} vs truth {truth}"
            );
            if r >= 0.999 {
                assert!(
                    (b_depth - truth).abs() <= (b_naive - truth).abs() + 1e-6,
                    "r={r}: depth-aware ({b_depth}) should beat naive f32 ({b_naive}) vs truth {truth}"
                );
            }
        }
    }

    #[test]
    fn depth_aware_matches_full_f64_oracle_off_axis() {
        let dim = 6;
        let p64 = [0.6f64, -0.3, 0.2, 0.1, 0.0, 0.0];
        let p32: Vec<f32> = p64.iter().map(|&v| v as f32).collect();
        let lor = math::poincare_to_lorentz_f32(&p32);
        let depth = depth_from_poincare(&p32);
        let mut udir = vec![0.0f32; dim];
        udir[2] = 1.0;

        let b_depth = busemann_depth(&lor, depth, &udir);
        let lor64 = math::poincare_to_lorentz_c1(&p64);
        let xi64: Vec<f64> = std::iter::once(1.0)
            .chain(udir.iter().map(|&v| v as f64))
            .collect();
        let b_oracle = math::busemann_lorentz_f64(&lor64, &xi64);

        assert!(
            (b_depth - b_oracle).abs() < 1e-4,
            "off-axis: depth {b_depth} vs f64 oracle {b_oracle}"
        );
    }

    #[test]
    fn product_distance_matches_hypmath_mpmath_golden_numbers() {
        // Embedded from semantic/audit/calibration/product_manifold_golden.json
        // (seed=20260703, p_dim=8, q_dim=4, oracle-validated against mpmath / _hypmath.py).
        let uh: [f32; 9] = [
            1.3931267546758181f64 as f32,
            0.29113967769932386f64 as f32,
            -0.24620947777938623f64 as f32,
            -0.4009355044566991f64 as f32,
            0.10851862968960335f64 as f32,
            0.1609467804286481f64 as f32,
            0.5295302793362461f64 as f32,
            0.47770391969886855f64 as f32,
            -0.29730110364867934f64 as f32,
        ];
        let vh: [f32; 9] = [
            2.2234115697222556f64 as f32,
            -0.9718006177461306f64 as f32,
            -0.20957712947851043f64 as f32,
            -0.2959342844817185f64 as f32,
            -0.6898112133179349f64 as f32,
            -0.14499547876872157f64 as f32,
            0.8750647410670738f64 as f32,
            -1.171588166123225f64 as f32,
            0.4821229748202896f64 as f32,
        ];
        let ue: [f32; 4] = [
            -2.0650898027050393f64 as f32,
            0.5720136147658281f64 as f32,
            1.522340659928809f64 as f32,
            -0.5921072268803399f64 as f32,
        ];
        let ve: [f32; 4] = [
            -1.8080276818756098f64 as f32,
            -1.6219538512414549f64 as f32,
            -0.901765820543342f64 as f32,
            0.2270688437599496f64 as f32,
        ];
        let expected_dh = 1.9390529696110672f32;
        let expected_prod = 3.8970299278037355f32;

        let got_dh = math::lorentz_distance_f32(&uh, &vh);
        assert!(
            (got_dh - expected_dh).abs() < 1e-4,
            "lorentz_dist {got_dh} vs golden {expected_dh}"
        );

        let got_prod = product_distance(&uh, &ue, &vh, &ve);
        assert!(
            (got_prod - expected_prod).abs() < 1e-4,
            "product_distance {got_prod} vs golden {expected_prod}"
        );
    }

    #[test]
    fn product_distance_reduces_to_lorentz_when_euclid_empty() {
        let uh = vec![1.2f32, 0.3, -0.1];
        let vh = vec![1.5f32, -0.4, 0.2];
        let plain = math::lorentz_distance_f32(&uh, &vh);
        let prod = product_distance(&uh, &[], &vh, &[]);
        assert!((plain - prod).abs() < 1e-6);
    }

    #[test]
    fn minkowski_inner_selects_same_top_k_as_lorentz_distance_near_ties() {
        let dim = 12;
        let mut seed = 999u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f64 / (1u64 << 31) as f64) - 1.0
        };
        let base: Vec<f32> = (0..dim).map(|_| (next() * 0.5) as f32).collect();
        let query = math::poincare_to_lorentz_f32(&base);

        let candidates: Vec<Vec<f32>> = (0..500)
            .map(|_| {
                let p: Vec<f32> = base.iter().map(|&b| b + (next() * 1e-2) as f32).collect();
                math::poincare_to_lorentz_f32(&p)
            })
            .collect();

        let mut by_inner: Vec<usize> = (0..candidates.len()).collect();
        by_inner.sort_by(|&a, &b| {
            minkowski_inner(&query, &candidates[a])
                .partial_cmp(&minkowski_inner(&query, &candidates[b]))
                .unwrap()
                .reverse()
        });

        let mut by_dist: Vec<usize> = (0..candidates.len()).collect();
        by_dist.sort_by(|&a, &b| {
            math::lorentz_distance_f32(&query, &candidates[a])
                .partial_cmp(&math::lorentz_distance_f32(&query, &candidates[b]))
                .unwrap()
        });

        let top_k = 10;
        let set_inner: std::collections::HashSet<usize> =
            by_inner[..top_k].iter().copied().collect();
        let set_dist: std::collections::HashSet<usize> =
            by_dist[..top_k].iter().copied().collect();
        assert_eq!(set_inner, set_dist);
    }

    #[test]
    #[should_panic(expected = "euclid factor length mismatch")]
    fn product_distance_panics_on_euclid_length_mismatch() {
        let uh = vec![1.2f32, 0.3, -0.1];
        let vh = vec![1.5f32, -0.4, 0.2];
        let _ = product_distance(&uh, &[], &vh, &[1.0, 2.0]);
    }
}
