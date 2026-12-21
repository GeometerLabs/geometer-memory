// Purpose: Pure-Rust implementation of the 15 hyperbolic math primitives (`c = 1.0`) replacing
//          the Zig FFI `geometer-kernel` crate with exact numerical parity to `_hypmath.py`.
// Architectural layer: crates/memory-storage (pure-Rust math kernel, zero FFI).
// Provenance: Ported from `semantic/storage/crates/geometer-kernel/src/lib.rs`,
//             `semantic/kernel/src/{lorentz,poincare,poincare_ops,klein,cone,horoball,binary_encode,precision}.zig`,
//             and validated against `semantic/audit/src/hypergeom/_hypmath.py` on 2026-12-07.
// Modifications: Replaced all Zig C-ABI FFI calls with pure Rust implementations specialized to
//                unit curvature `c = 1.0`, extended `hamming` and `binary_encode_f32` to support
//                multi-word codes alongside 64-bit scalar/flat helpers, and embedded mpmath-validated
//                golden parity tests.

//! Pure-Rust hyperbolic geometry primitives at exact unit curvature `c = 1.0`.
//!
//! Replaces all 15 `geometer-kernel` FFI primitives with zero C/Zig dependencies while
//! preserving exact floating-point semantics (including `log1p`-stable `artanh`/`arccosh`,
//! f32 left-to-right Minkowski inner product accumulation, f64-accumulated Lorentz Busemann,
//! conformal Poincaré entailment cones, and Einstein gyromidpoints via the Klein model).

use std::f32::consts::FRAC_PI_2;

const EPS_F32: f32 = 1e-12;
const EPS_F64: f64 = 1e-12;
const ZERO_GUARD_F32: f32 = 1e-15;
const ZERO_GUARD_F64: f64 = 1e-15;

/// Numerically stable `arccosh(x) = ln_1p((x - 1) + sqrt((x - 1) * (x + 1)))` for `x >= 1`.
#[inline]
fn arccosh_stable_f32(x: f32) -> f32 {
    let xm1 = x - 1.0f32;
    (xm1 + (xm1 * (x + 1.0f32)).sqrt()).ln_1p()
}

/// Numerically stable `arccosh(x) = ln_1p((x - 1) + sqrt((x - 1) * (x + 1)))` for `x >= 1`.
#[inline]
fn arccosh_stable_f64(x: f64) -> f64 {
    let xm1 = x - 1.0f64;
    (xm1 + (xm1 * (x + 1.0f64)).sqrt()).ln_1p()
}

/// Numerically stable `artanh(x) = 0.5 * ln_1p(2x / (1 - x))` for `|x| < 1`.
#[inline]
fn artanh_stable_f64(x: f64) -> f64 {
    0.5f64 * ((2.0f64 * x) / (1.0f64 - x)).ln_1p()
}

/// Multi-word Hamming distance between two equal-length bitcode slices (XOR + popcount).
pub fn hamming(a: &[u64], b: &[u64]) -> u32 {
    assert_eq!(a.len(), b.len(), "hamming operands must have equal length");
    a.iter().zip(b.iter()).map(|(&x, &y)| (x ^ y).count_ones()).sum()
}

/// Scalar 64-bit Hamming distance (XOR + popcount).
#[inline]
pub fn hamming_u64(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Sign-quantize `vec` against an arbitrary number of anchor directions into packed `u64` words.
///
/// Bit `i` (word `i / 64`, bit offset `i % 64`) is set iff `⟨vec, anchors[i]⟩ >= 0.0`
/// (the corrected signed-hyperplane LSH rule from `binary_encode.zig`).
pub fn binary_encode_f32(vec: &[f32], anchors: &[Vec<f32>]) -> Vec<u64> {
    if anchors.is_empty() {
        return Vec::new();
    }
    let n_words = anchors.len().div_ceil(64);
    let mut words = vec![0u64; n_words];
    for (i, anchor) in anchors.iter().enumerate() {
        assert_eq!(
            anchor.len(),
            vec.len(),
            "anchor {i} dimension mismatch: expected {}, got {}",
            vec.len(),
            anchor.len()
        );
        let mut dot = 0.0f32;
        for (&x, &a) in vec.iter().zip(anchor.iter()) {
            dot += x * a;
        }
        if dot >= 0.0f32 {
            words[i / 64] |= 1u64 << (i % 64);
        }
    }
    words
}

/// Sign-quantize `x` (length `dim`) against `n_anchors` (<= 64) row-major flat anchor directions
/// (`anchors_flat.len() == n_anchors * dim`) into a single 64-bit code.
pub fn binary_encode_flat_f32(x: &[f32], anchors_flat: &[f32], n_anchors: usize) -> u64 {
    let dim = x.len();
    assert!(n_anchors <= 64, "single-word binary code holds at most 64 bits");
    assert_eq!(
        anchors_flat.len(),
        n_anchors * dim,
        "anchors must be n_anchors * dim row-major"
    );
    let mut code = 0u64;
    for i in 0..n_anchors {
        let row = &anchors_flat[i * dim..(i + 1) * dim];
        let mut dot = 0.0f32;
        for (&xi, &ai) in x.iter().zip(row.iter()) {
            dot += xi * ai;
        }
        if dot >= 0.0f32 {
            code |= 1u64 << i;
        }
    }
    code
}

/// Lorentz geodesic distance `arccosh(max(1.0, -⟨a, b⟩_L))` in `f32` (`c = 1.0`).
///
/// Accumulates the Minkowski inner product `-a[0]*b[0] + Σ a[i]*b[i]` strictly left-to-right
/// in `f32`, matching `semantic/kernel/src/lorentz.zig::inner(f32, ...)` and
/// `crate::lorentz::minkowski_inner` for exact top-k ranking order equivalence.
pub fn lorentz_distance_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "Lorentz operands must have equal length");
    assert!(a.len() >= 2, "Lorentz vector is at least (dim+1) = 2 long");
    let mut inner = -a[0] * b[0];
    for i in 1..a.len() {
        inner += a[i] * b[i];
    }
    let arg = (-inner).max(1.0f32);
    arccosh_stable_f32(arg)
}

/// Lorentz geodesic distance `arccosh(max(1.0, -⟨a, b⟩_L))` in `f64` (`c = 1.0`).
pub fn lorentz_distance_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "Lorentz operands must have equal length");
    assert!(a.len() >= 2, "Lorentz vector is at least (dim+1) = 2 long");
    let mut inner = -a[0] * b[0];
    for i in 1..a.len() {
        inner += a[i] * b[i];
    }
    let arg = (-inner).max(1.0f64);
    arccosh_stable_f64(arg)
}

/// Poincaré ball (`dim`, `c = 1.0`) → Lorentz hyperboloid (`dim + 1`) in `f64`:
/// `x_0 = (1 + ||p||^2) / (1 - ||p||^2)`, `x_i = 2 * p_i / (1 - ||p||^2)`.
pub fn poincare_to_lorentz_c1(p: &[f64]) -> Vec<f64> {
    let p2: f64 = p.iter().map(|&v| v * v).sum();
    let denom = (1.0 - p2).max(EPS_F64);
    let mut out = Vec::with_capacity(p.len() + 1);
    out.push((1.0 + p2) / denom);
    for &pi in p {
        out.push(2.0 * pi / denom);
    }
    out
}

/// Poincaré ball (`dim`, `c = 1.0`) → Lorentz hyperboloid (`dim + 1`) in `f32`:
/// `x_0 = (1 + ||p||^2) / (1 - ||p||^2)`, `x_i = 2 * p_i / (1 - ||p||^2)`.
pub fn poincare_to_lorentz_f32(p: &[f32]) -> Vec<f32> {
    let p2: f32 = p.iter().map(|&v| v * v).sum();
    let denom = (1.0f32 - p2).max(EPS_F32);
    let mut out = Vec::with_capacity(p.len() + 1);
    out.push((1.0f32 + p2) / denom);
    for &pi in p {
        out.push(2.0f32 * pi / denom);
    }
    out
}

/// Lorentz hyperboloid (`dim + 1`) → Poincaré ball (`dim`, `c = 1.0`) in `f32`:
/// `p_i = x_i / (x_0 + 1)`.
pub fn lorentz_to_poincare_f32(x: &[f32]) -> Vec<f32> {
    assert!(x.len() >= 2, "Lorentz vector is at least (dim+1) = 2 long");
    let denom = (1.0f32 + x[0]).max(EPS_F32);
    x[1..].iter().map(|&xi| xi / denom).collect()
}

/// Lorentz hyperboloid (`dim + 1`) → Poincaré ball (`dim`, `c = 1.0`) in `f64`:
/// `p_i = x_i / (x_0 + 1)`.
pub fn lorentz_to_poincare_f64(x: &[f64]) -> Vec<f64> {
    assert!(x.len() >= 2, "Lorentz vector is at least (dim+1) = 2 long");
    let denom = (1.0f64 + x[0]).max(EPS_F64);
    x[1..].iter().map(|&xi| xi / denom).collect()
}

/// Lorentz-native Busemann `B_ξ(x) = ln(-⟨x, ξ⟩_L / ξ_0)` on `f32` inputs.
///
/// Accumulates the Minkowski inner product in `f64` to mitigate boundary cancellation,
/// matching `semantic/kernel/src/horoball.zig::busemannLorentz`.
pub fn busemann_lorentz_f32(x: &[f32], xi: &[f32]) -> f32 {
    assert_eq!(x.len(), xi.len(), "Busemann operands must have equal length");
    assert!(x.len() >= 2, "Busemann operands must have length >= 2");
    let mut inner = -(x[0] as f64) * (xi[0] as f64);
    for i in 1..x.len() {
        inner += (x[i] as f64) * (xi[i] as f64);
    }
    let arg = (-inner / (xi[0] as f64)).max(1e-300);
    arg.ln() as f32
}

/// Lorentz-native Busemann `B_ξ(x) = ln(-⟨x, ξ⟩_L / ξ_0)` in `f64`.
pub fn busemann_lorentz_f64(x: &[f64], xi: &[f64]) -> f64 {
    assert_eq!(x.len(), xi.len(), "Busemann operands must have equal length");
    assert!(x.len() >= 2, "Busemann operands must have length >= 2");
    let mut inner = -x[0] * xi[0];
    for i in 1..x.len() {
        inner += x[i] * xi[i];
    }
    let arg = (-inner / xi[0]).max(1e-300);
    arg.ln()
}

/// Möbius addition `x ⊕_1 y` in `f32` at unit curvature `c = 1.0`.
fn mobius_add_f32(x: &[f32], y: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), y.len(), "mobius operands must have equal length");
    let mut xy = 0.0f32;
    let mut xx = 0.0f32;
    let mut yy = 0.0f32;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        xy += xi * yi;
        xx += xi * xi;
        yy += yi * yi;
    }
    let a = 1.0f32 + 2.0f32 * xy + yy;
    let b = 1.0f32 - xx;
    let den = (1.0f32 + 2.0f32 * xy + xx * yy).max(ZERO_GUARD_F32);
    x.iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| (a * xi + b * yi) / den)
        .collect()
}

/// Entailment cone half-aperture `ψ(x) = arcsin(K * (1 - ||x||^2) / ||x||)` at `c = 1.0`,
/// saturating to `π/2` near the origin.
pub fn cone_aperture(parent_p: &[f32], aperture_k: f32) -> f32 {
    let xn = parent_p.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if xn < ZERO_GUARD_F32 {
        return FRAC_PI_2;
    }
    let arg = aperture_k * (1.0f32 - xn * xn) / xn;
    if arg >= 1.0f32 {
        FRAC_PI_2
    } else if arg <= -1.0f32 {
        -FRAC_PI_2
    } else {
        arg.asin()
    }
}

/// Raw entailment cone angle `Ξ(parent_p, child_p)` in radians at `c = 1.0`
/// (Ganea, Bécigneul, Hofmann, ICML 2018; conformally invariant in the Poincaré ball).
pub fn cone_angle(parent_p: &[f32], child_p: &[f32]) -> f32 {
    assert_eq!(
        parent_p.len(),
        child_p.len(),
        "cone operands must have equal length"
    );
    let neg_x: Vec<f32> = parent_p.iter().map(|&v| -v).collect();
    let diff = mobius_add_f32(&neg_x, child_p);
    let dn = diff.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let xn = parent_p.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if dn < ZERO_GUARD_F32 || xn < ZERO_GUARD_F32 {
        return 0.0f32;
    }
    let dot: f32 = diff.iter().zip(parent_p.iter()).map(|(&a, &b)| a * b).sum();
    let cos_xi = (dot / (dn * xn)).clamp(-1.0f32, 1.0f32);
    cos_xi.acos()
}

/// Entailment cone membership `child_p ∈ cone(parent_p)` iff `Ξ(parent_p, child_p) <= ψ(parent_p)`
/// at `c = 1.0`.
pub fn cone_membership(parent_p: &[f32], child_p: &[f32], aperture_k: f32) -> bool {
    cone_angle(parent_p, child_p) <= cone_aperture(parent_p, aperture_k)
}

/// Hyperbolic midpoint of two Poincaré ball points (`c = 1.0`) via Einstein gyromidpoint
/// in Beltrami-Klein coordinates:
/// - `x_K = 2x / (1 + ||x||^2)`
/// - `m_K = (γ_x x_K + γ_y y_K) / (γ_x + γ_y)` where `γ = 1 / sqrt(1 - ||·||^2)`
/// - `m_P = m_K / (1 + sqrt(1 - ||m_K||^2))`
pub fn poincare_midpoint_f32(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len(), "midpoint operands must have equal length");
    let a2: f32 = a.iter().map(|&v| v * v).sum();
    let b2: f32 = b.iter().map(|&v| v * v).sum();
    let sa = 2.0f32 / (1.0f32 + a2);
    let sb = 2.0f32 / (1.0f32 + b2);
    let xk: Vec<f32> = a.iter().map(|&v| sa * v).collect();
    let yk: Vec<f32> = b.iter().map(|&v| sb * v).collect();

    let xk2: f32 = xk.iter().map(|&v| v * v).sum();
    let yk2: f32 = yk.iter().map(|&v| v * v).sum();
    let gx = 1.0f32 / (1.0f32 - xk2).max(EPS_F32).sqrt();
    let gy = 1.0f32 / (1.0f32 - yk2).max(EPS_F32).sqrt();
    let inv = 1.0f32 / (gx + gy);
    let mk: Vec<f32> = xk
        .iter()
        .zip(yk.iter())
        .map(|(&xi, &yi)| (gx * xi + gy * yi) * inv)
        .collect();

    let mk2: f32 = mk.iter().map(|&v| v * v).sum();
    let denom = 1.0f32 + (1.0f32 - mk2).max(0.0f32).sqrt();
    mk.into_iter().map(|v| v / denom).collect()
}

/// Hyperbolic midpoint of two Poincaré ball points (`c = 1.0`) in `f64` via Einstein gyromidpoint.
pub fn poincare_midpoint_f64(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len(), "midpoint operands must have equal length");
    let a2: f64 = a.iter().map(|&v| v * v).sum();
    let b2: f64 = b.iter().map(|&v| v * v).sum();
    let sa = 2.0 / (1.0 + a2);
    let sb = 2.0 / (1.0 + b2);
    let xk: Vec<f64> = a.iter().map(|&v| sa * v).collect();
    let yk: Vec<f64> = b.iter().map(|&v| sb * v).collect();

    let xk2: f64 = xk.iter().map(|&v| v * v).sum();
    let yk2: f64 = yk.iter().map(|&v| v * v).sum();
    let gx = 1.0 / (1.0 - xk2).max(EPS_F64).sqrt();
    let gy = 1.0 / (1.0 - yk2).max(EPS_F64).sqrt();
    let inv = 1.0 / (gx + gy);
    let mk: Vec<f64> = xk
        .iter()
        .zip(yk.iter())
        .map(|(&xi, &yi)| (gx * xi + gy * yi) * inv)
        .collect();

    let mk2: f64 = mk.iter().map(|&v| v * v).sum();
    let denom = 1.0 + (1.0 - mk2).max(0.0).sqrt();
    mk.into_iter().map(|v| v / denom).collect()
}

/// Möbius addition `x ⊕_1 y` in the Poincaré ball (`c = 1.0`, `f64`).
pub fn mobius_add_f64(x: &[f64], y: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), y.len(), "mobius operands must have equal length");
    let mut xy = 0.0f64;
    let mut xx = 0.0f64;
    let mut yy = 0.0f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        xy += xi * yi;
        xx += xi * xi;
        yy += yi * yi;
    }
    let a = 1.0 + 2.0 * xy + yy;
    let b = 1.0 - xx;
    let den = (1.0 + 2.0 * xy + xx * yy).max(ZERO_GUARD_F64);
    x.iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| (a * xi + b * yi) / den)
        .collect()
}

/// Conformal factor `λ_x = 2 / (1 - ||x||^2)` at `c = 1.0`.
#[inline]
fn lambda_f64(x: &[f64]) -> f64 {
    let xx: f64 = x.iter().map(|&v| v * v).sum();
    2.0 / (1.0 - xx).max(ZERO_GUARD_F64)
}

/// Exponential map at the origin: `exp_0(v) = tanh(||v||) * v / ||v||` (`c = 1.0`, `f64`).
pub fn expmap0_f64(v: &[f64]) -> Vec<f64> {
    let vn = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if vn < ZERO_GUARD_F64 {
        return vec![0.0; v.len()];
    }
    let scale = vn.tanh() / vn;
    v.iter().map(|&x| scale * x).collect()
}

/// Logarithmic map at the origin: `log_0(y) = artanh(||y||) * y / ||y||` (`c = 1.0`, `f64`).
pub fn logmap0_f64(y: &[f64]) -> Vec<f64> {
    let yn = y.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if yn < ZERO_GUARD_F64 {
        return vec![0.0; y.len()];
    }
    let arg = yn.min(1.0 - f64::EPSILON);
    let scale = artanh_stable_f64(arg) / yn;
    y.iter().map(|&x| scale * x).collect()
}

/// Exponential map at basepoint `x`: `exp_x(v) = x ⊕ (tanh(λ_x ||v|| / 2) * v / ||v||)`
/// (`c = 1.0`, `f64`).
pub fn expmap_f64(x: &[f64], v: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), v.len(), "expmap operands must have equal length");
    let vn = v.iter().map(|&vi| vi * vi).sum::<f64>().sqrt();
    if vn < ZERO_GUARD_F64 {
        return x.to_vec();
    }
    let lam = lambda_f64(x);
    let coef = (lam * vn / 2.0).tanh() / vn;
    let scaled: Vec<f64> = v.iter().map(|&vi| coef * vi).collect();
    mobius_add_f64(x, &scaled)
}

/// Logarithmic map at basepoint `x`: `log_x(y) = (2 / λ_x) * artanh(||u||) * u / ||u||`
/// where `u = -x ⊕ y` (`c = 1.0`, `f64`).
pub fn logmap_f64(x: &[f64], y: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), y.len(), "logmap operands must have equal length");
    let neg_x: Vec<f64> = x.iter().map(|&xi| -xi).collect();
    let u = mobius_add_f64(&neg_x, y);
    let un = u.iter().map(|&ui| ui * ui).sum::<f64>().sqrt();
    if un < ZERO_GUARD_F64 {
        return vec![0.0; x.len()];
    }
    let lam = lambda_f64(x);
    let arg = un.min(1.0 - f64::EPSILON);
    let coef = (2.0 / lam) * artanh_stable_f64(arg) / un;
    u.into_iter().map(|ui| ui * coef).collect()
}

/// Poincaré geodesic distance in `f64` at `c = 1.0` via fused single-pass `artanh`
/// matching `semantic/kernel/src/poincare.zig::distance(f64, ..., 1.0)` and isometric
/// with `lorentz_distance_f64` and `_hypmath.py::poincare_distance`.
pub fn poincare_distance_f64(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "distance operands must have equal length");
    let mut xy = 0.0f64;
    let mut xx = 0.0f64;
    let mut yy = 0.0f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        xy += xi * yi;
        xx += xi * xi;
        yy += yi * yi;
    }
    let num = xx - 2.0 * xy + yy;
    let den = (1.0 - 2.0 * xy + xx * yy).max(EPS_F64);
    let norm_sq = (num / den).max(0.0);
    let arg = norm_sq.sqrt().min(1.0 - f64::EPSILON);
    2.0 * artanh_stable_f64(arg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hamming_multiword_and_scalar() {
        assert_eq!(hamming_u64(0, u64::MAX), 64);
        assert_eq!(hamming_u64(0b1011, 0b0000), 3);
        assert_eq!(hamming(&[0, 0b1100], &[u64::MAX, 0b0110]), 66);
    }

    #[test]
    fn binary_encode_matches_signed_hyperplane_rule() {
        let anchors = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(binary_encode_f32(&[0.3, 0.4], &anchors), vec![0b11]);
        assert_eq!(binary_encode_f32(&[-0.3, 0.4], &anchors), vec![0b10]);
        assert_eq!(
            binary_encode_flat_f32(&[-0.3, 0.4], &[1.0, 0.0, 0.0, 1.0], 2),
            0b10
        );

        // Multi-word (>64 anchors) packing check.
        let many_anchors: Vec<Vec<f32>> = (0..70)
            .map(|i| if i % 2 == 0 { vec![1.0, 0.0] } else { vec![-1.0, 0.0] })
            .collect();
        let code = binary_encode_f32(&[0.5, 0.0], &many_anchors);
        assert_eq!(code.len(), 2);
        assert_eq!(code[0], 0x5555_5555_5555_5555u64);
        assert_eq!(code[1], 0b010101u64);
    }

    #[test]
    fn poincare_lorentz_isometry_and_roundtrip_c1() {
        let p = [0.23094768303471336f64, -0.20146328251061352, 0.2942928532412816];
        let q = [0.1927460795672988f64, -0.35631678572362135, 0.19747101623546862];

        let lp = poincare_to_lorentz_c1(&p);
        let lq = poincare_to_lorentz_c1(&q);

        // Hyperboloid constraint <x, x>_L = -1.
        let norm_l = -lp[0] * lp[0] + lp[1..].iter().map(|v| v * v).sum::<f64>();
        assert!((norm_l + 1.0).abs() < 1e-12);

        // Roundtrip Lorentz -> Poincare.
        let p_back = lorentz_to_poincare_f64(&lp);
        for (a, b) in p.iter().zip(p_back.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        // Cross-model isometry: d_P(p, q) == d_L(lp, lq).
        let dp = poincare_distance_f64(&p, &q);
        let dl = lorentz_distance_f64(&lp, &lq);
        assert!((dp - dl).abs() < 1e-12, "poincare {dp} vs lorentz {dl}");

        // f32 roundtrip parity.
        let pf32: Vec<f32> = p.iter().map(|&v| v as f32).collect();
        let lpf32 = poincare_to_lorentz_f32(&pf32);
        let p_back32 = lorentz_to_poincare_f32(&lpf32);
        for (a, b) in pf32.iter().zip(p_back32.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn golden_poincare_midpoint_matches_hypmath_mpmath_oracle() {
        // From semantic/audit/calibration/product_manifold_golden.json (mpmath-validated).
        let x = [0.23094768303471336f64, -0.20146328251061352, 0.2942928532412816];
        let y = [0.1927460795672988f64, -0.35631678572362135, 0.19747101623546862];
        let expected = [0.20935482224720028f64, -0.2770268263493587, 0.24262685796106895];

        let mid64 = poincare_midpoint_f64(&x, &y);
        for (got, exp) in mid64.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-12, "f64 midpoint {got} vs {exp}");
        }

        // Equidistant and on geodesic.
        let d_xm = poincare_distance_f64(&x, &mid64);
        let d_my = poincare_distance_f64(&mid64, &y);
        let d_xy = poincare_distance_f64(&x, &y);
        assert!((d_xm - d_my).abs() < 1e-12);
        assert!((d_xy - (d_xm + d_my)).abs() < 1e-12);

        let xf32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let yf32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        let mid32 = poincare_midpoint_f32(&xf32, &yf32);
        for (got, &exp) in mid32.iter().zip(expected.iter()) {
            assert!((*got as f64 - exp).abs() < 1e-5, "f32 midpoint {got} vs {exp}");
        }
    }

    #[test]
    fn busemann_lorentz_origin_and_ray_analytic_truth() {
        let origin = [1.0f64, 0.0, 0.0, 0.0];
        let xi = [1.0f64, 1.0, 0.0, 0.0];
        assert!(busemann_lorentz_f64(&origin, &xi).abs() < 1e-12);

        // Rescaling xi by 3.0 must leave B unchanged.
        let p = [0.4f64, -0.1, 0.0];
        let lp = poincare_to_lorentz_c1(&p);
        let xi_scaled = [3.0f64, 3.0, 0.0, 0.0];
        assert!(
            (busemann_lorentz_f64(&lp, &xi) - busemann_lorentz_f64(&lp, &xi_scaled)).abs() < 1e-12
        );

        // Analytic on-ray truth: B_xi(r*u) = -2 * artanh(r).
        let r = 0.6f64;
        let pr = [r, 0.0, 0.0];
        let lpr = poincare_to_lorentz_c1(&pr);
        let b = busemann_lorentz_f64(&lpr, &xi);
        let truth = -2.0 * r.atanh();
        assert!((b - truth).abs() < 1e-12);
    }

    #[test]
    fn cone_membership_and_angle_properties() {
        let x = [0.3f32, 0.0, 0.0];
        let y_ray = [0.6f32, 0.0, 0.0];
        assert!(cone_membership(&x, &y_ray, 0.1));
        assert!(cone_angle(&x, &y_ray) < 1e-3);

        let x2 = [0.5f32, 0.0, 0.0];
        let y_off = [0.5f32, 0.5, 0.0];
        assert!(!cone_membership(&x2, &y_off, 0.01));
    }

    #[test]
    fn mobius_and_exp_log_maps_invert_cleanly() {
        let x = [0.1f64, -0.2, 0.05];
        let y = [-0.3f64, 0.4, 0.1];
        let zero = [0.0f64, 0.0, 0.0];

        // x (+) 0 = x and x (+) (-x) = 0.
        let s0 = mobius_add_f64(&x, &zero);
        let neg_x: Vec<f64> = x.iter().map(|v| -v).collect();
        let sinv = mobius_add_f64(&x, &neg_x);
        for (a, b) in s0.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        for &v in &sinv {
            assert!(v.abs() < 1e-12);
        }

        // expmap0 / logmap0 roundtrip.
        let v0 = [0.25f64, -0.15, 0.4];
        let p0 = expmap0_f64(&v0);
        let v0_back = logmap0_f64(&p0);
        for (a, b) in v0.iter().zip(v0_back.iter()) {
            assert!((a - b).abs() < 1e-11);
        }

        // Geodesic endpoints: exp_x(0) = x, exp_x(log_x(y)) = y.
        let v = logmap_f64(&x, &y);
        let at0 = expmap_f64(&x, &zero);
        let at1 = expmap_f64(&x, &v);
        for (a, b) in at0.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        for (a, b) in at1.iter().zip(y.iter()) {
            assert!((a - b).abs() < 1e-10);
        }

        // d(0, [0.5, 0]) = 2 * artanh(0.5) = ln(3).
        let d_origin = poincare_distance_f64(&[0.0, 0.0], &[0.5, 0.0]);
        assert!((d_origin - 3.0f64.ln()).abs() < 1e-12);
    }
}
