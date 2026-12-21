// Purpose: Deterministic random and corpus-adaptive ("Scheme C") binary-code anchor matrices.
// Architectural layer: crates/memory-storage (pure-Rust storage engine).
// Provenance: Ported from `semantic/storage/crates/geometer-storage/src/anchors.rs` on 2026-12-07.
// Modifications: Replaced `geometer_kernel` FFI calls with pure-Rust `crate::math::binary_encode_flat_f32`
//                and `crate::math::hamming_u64`.

//! Binary-code anchor directions (Section 6, "calibration").
//!
//! Signed random-projection LSH: bit `i` is `1` iff `⟨x, ξ_i⟩ >= 0`. Supports
//! hyperbolic-only (`HyperbolicOnly`), joint product (`ProductJoint`), and split
//! product (`ProductSplit`) anchor schemes, plus corpus-adaptive spherical k-means.

use std::collections::HashSet;

use crate::math;
use crate::rng::SplitMix64;

/// Binary-code anchor scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorScheme {
    /// ℍ-only anchors (default for pure-hyperbolic segments).
    HyperbolicOnly,
    /// Anchors spanning the concatenated `ℍ ⊕ ℝ` space (`dim = hyp_dim + euclid_dim`).
    ProductJoint,
    /// Split bit budget: `n_hyp_bits` in ℍ-space (high-order bits) and
    /// `n_anchors - n_hyp_bits` in ℝ-space (low-order bits).
    ProductSplit,
}

impl AnchorScheme {
    pub fn to_u8(self) -> u8 {
        match self {
            AnchorScheme::HyperbolicOnly => 0,
            AnchorScheme::ProductJoint => 1,
            AnchorScheme::ProductSplit => 2,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(AnchorScheme::HyperbolicOnly),
            1 => Some(AnchorScheme::ProductJoint),
            2 => Some(AnchorScheme::ProductSplit),
            _ => None,
        }
    }
}

/// Row-major unit-direction anchors for 64-bit binary code quantization.
#[derive(Debug, Clone, PartialEq)]
pub struct Anchors {
    pub dim: usize,
    pub n_anchors: usize,
    pub seed: u64,
    pub data: Vec<f32>,
    pub scheme: AnchorScheme,
    pub n_hyp_bits: usize,
    pub euclid_dim: usize,
}

impl Anchors {
    /// Deterministic pseudo-random unit-direction anchors from `seed`.
    pub fn generate(dim: usize, n_anchors: usize, seed: u64) -> Self {
        assert!(n_anchors <= 64, "binary code holds at most 64 bits");
        assert!(dim > 0, "anchor dimension must be > 0");
        let mut rng = SplitMix64::new(seed);
        let mut data = vec![0.0f32; n_anchors * dim];
        for a in 0..n_anchors {
            let row = &mut data[a * dim..(a + 1) * dim];
            for v in row.iter_mut() {
                *v = rng.next_gaussian() as f32;
            }
            let norm: f32 = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-20);
            for v in row.iter_mut() {
                *v /= norm;
            }
        }
        Self {
            dim,
            n_anchors,
            seed,
            data,
            scheme: AnchorScheme::HyperbolicOnly,
            n_hyp_bits: 0,
            euclid_dim: 0,
        }
    }

    /// Anchors spanning the joint `(ℍ ⊕ ℝ)` space (`dim = hyp_dim + euclid_dim`).
    pub fn generate_product_joint(
        hyp_dim: usize,
        euclid_dim: usize,
        n_anchors: usize,
        seed: u64,
    ) -> Self {
        let mut a = Self::generate(hyp_dim + euclid_dim, n_anchors, seed);
        a.scheme = AnchorScheme::ProductJoint;
        a
    }

    /// Split product anchors: `n_hyp_bits` in ℍ-space followed by `n_anchors - n_hyp_bits` in ℝ-space.
    pub fn generate_product_split(
        hyp_dim: usize,
        euclid_dim: usize,
        n_anchors: usize,
        n_hyp_bits: usize,
        seed: u64,
    ) -> Self {
        assert!(n_hyp_bits <= n_anchors, "n_hyp_bits must be <= n_anchors");
        assert!(hyp_dim > 0 && euclid_dim > 0);
        let n_r_bits = n_anchors - n_hyp_bits;
        let mut rng = SplitMix64::new(seed);
        let mut gen_block = |count: usize, width: usize| -> Vec<f32> {
            let mut block = vec![0.0f32; count * width];
            for a in 0..count {
                let row = &mut block[a * width..(a + 1) * width];
                for v in row.iter_mut() {
                    *v = rng.next_gaussian() as f32;
                }
                let norm: f32 = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-20);
                for v in row.iter_mut() {
                    *v /= norm;
                }
            }
            block
        };
        let mut data = gen_block(n_hyp_bits, hyp_dim);
        data.extend(gen_block(n_r_bits, euclid_dim));
        Self {
            dim: hyp_dim,
            n_anchors,
            seed,
            data,
            scheme: AnchorScheme::ProductSplit,
            n_hyp_bits,
            euclid_dim,
        }
    }

    /// Corpus-adaptive "Scheme C" anchors via spherical k-means on unit directions.
    /// Falls back to seeded random directions when `points.len() < 2 * n_anchors`.
    pub fn corpus_adaptive(points: &[Vec<f32>], dim: usize, n_anchors: usize, seed: u64) -> Self {
        assert!(n_anchors <= 64, "binary code holds at most 64 bits");
        assert!(dim > 0);
        if points.len() < n_anchors * 2 {
            return Self::generate(dim, n_anchors, seed);
        }

        let dirs: Vec<Vec<f32>> = points
            .iter()
            .map(|p| {
                let n = p.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-20);
                p.iter().map(|&v| v / n).collect()
            })
            .collect();

        let mut rng = SplitMix64::new(seed);
        let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(n_anchors);
        {
            let mut chosen = HashSet::new();
            while centroids.len() < n_anchors {
                let idx = (rng.next_u64() as usize) % dirs.len();
                if chosen.insert(idx) {
                    centroids.push(dirs[idx].clone());
                }
            }
        }

        let random_unit = |rng: &mut SplitMix64| -> Vec<f32> {
            let mut v: Vec<f32> = (0..dim).map(|_| rng.next_gaussian() as f32).collect();
            let n = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-20);
            for x in &mut v {
                *x /= n;
            }
            v
        };

        for _ in 0..15 {
            let mut sums = vec![vec![0.0f32; dim]; n_anchors];
            let mut counts = vec![0usize; n_anchors];
            for d in &dirs {
                let mut best = 0usize;
                let mut best_dot = f32::NEG_INFINITY;
                for (a, c) in centroids.iter().enumerate() {
                    let dot: f32 = d.iter().zip(c).map(|(&x, &y)| x * y).sum();
                    if dot > best_dot {
                        best_dot = dot;
                        best = a;
                    }
                }
                for (s, &x) in sums[best].iter_mut().zip(d) {
                    *s += x;
                }
                counts[best] += 1;
            }
            for a in 0..n_anchors {
                if counts[a] == 0 {
                    centroids[a] = random_unit(&mut rng);
                    continue;
                }
                let norm = sums[a]
                    .iter()
                    .map(|&x| x * x)
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-20);
                for (c, &s) in centroids[a].iter_mut().zip(&sums[a]) {
                    *c = s / norm;
                }
            }
        }

        let mut data = vec![0.0f32; n_anchors * dim];
        for (a, c) in centroids.iter().enumerate() {
            data[a * dim..(a + 1) * dim].copy_from_slice(c);
        }
        Self {
            dim,
            n_anchors,
            seed,
            data,
            scheme: AnchorScheme::HyperbolicOnly,
            n_hyp_bits: 0,
            euclid_dim: 0,
        }
    }

    /// Reconstruct anchors from stored segment header/section metadata.
    pub fn from_parts(
        dim: usize,
        n_anchors: usize,
        seed: u64,
        data: Vec<f32>,
        scheme: AnchorScheme,
        n_hyp_bits: usize,
        euclid_dim: usize,
    ) -> Self {
        match scheme {
            AnchorScheme::HyperbolicOnly | AnchorScheme::ProductJoint => {
                assert_eq!(data.len(), n_anchors * dim);
            }
            AnchorScheme::ProductSplit => {
                let n_r_bits = n_anchors - n_hyp_bits;
                assert_eq!(data.len(), n_hyp_bits * dim + n_r_bits * euclid_dim);
            }
        }
        Self {
            dim,
            n_anchors,
            seed,
            data,
            scheme,
            n_hyp_bits,
            euclid_dim,
        }
    }

    /// Encode a single vector into its 64-bit binary code (`HyperbolicOnly` / `ProductJoint`).
    pub fn encode(&self, poincare: &[f32]) -> u64 {
        assert_ne!(
            self.scheme,
            AnchorScheme::ProductSplit,
            "ProductSplit anchors require encode_product(hyp, euclid)"
        );
        assert_eq!(poincare.len(), self.dim);
        math::binary_encode_flat_f32(poincare, &self.data, self.n_anchors)
    }

    /// Encode a product-manifold point across all [`AnchorScheme`] variants.
    pub fn encode_product(&self, poincare_h: &[f32], euclid: &[f32]) -> u64 {
        match self.scheme {
            AnchorScheme::HyperbolicOnly => self.encode(poincare_h),
            AnchorScheme::ProductJoint => {
                let mut joint = Vec::with_capacity(poincare_h.len() + euclid.len());
                joint.extend_from_slice(poincare_h);
                joint.extend_from_slice(euclid);
                self.encode(&joint)
            }
            AnchorScheme::ProductSplit => {
                let hyp_dim = self.dim;
                let n_r_bits = self.n_anchors - self.n_hyp_bits;
                let hyp_data = &self.data[..self.n_hyp_bits * hyp_dim];
                let r_data = &self.data[self.n_hyp_bits * hyp_dim..];
                let code_h = math::binary_encode_flat_f32(poincare_h, hyp_data, self.n_hyp_bits);
                let code_r = math::binary_encode_flat_f32(euclid, r_data, n_r_bits);
                (code_h << n_r_bits) | code_r
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_are_unit_deterministic_and_preserve_angular_proximity() {
        let dim = 32;
        let a = Anchors::generate(dim, 64, 7);
        let b = Anchors::generate(dim, 64, 7);
        assert_eq!(a.data, b.data);

        let mut x = vec![0.0f32; dim];
        x[0] = 0.5;
        x[1] = 0.1;
        let mut near = x.clone();
        near[1] = 0.12;
        let mut far = vec![0.0f32; dim];
        far[2] = -0.5;
        far[3] = 0.4;

        let cx = a.encode(&x);
        let h_near = math::hamming_u64(cx, a.encode(&near));
        let h_far = math::hamming_u64(cx, a.encode(&far));
        assert!(h_near <= h_far);
    }
}
