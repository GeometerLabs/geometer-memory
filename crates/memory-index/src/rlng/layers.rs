// Purpose: Radial-band layer assignment for RLNG (deterministic replacement for HNSW random
//          level draws calibrated against a segment's horospherical depth histogram).
// Architectural layer: crates/memory-index (pure-Rust RLNG layer assignment).
// Provenance: Ported from `semantic/index/crates/geometer-index/src/rlng/layers.rs` on 2026-12-07.
// Modifications: Switched `SplitMix64` import from `geometer_storage::shared_surface` to
//                `memory_storage::shared_surface`; kept exact ascending-boundary `L - 1 - k`
//                convention and added empty-input guards + `f32::total_cmp` sorting.

//! Radial-band layer assignment: a deterministic replacement for HNSW's
//! random level draw, calibrated against a segment's own radial histogram at
//! batch-construction time.

use memory_storage::shared_surface::SplitMix64;

/// Which layer-assignment mechanism a graph was built with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerAssignment {
    /// Standard HNSW: `floor(-ln(unif(0,1)) * mL)`, independent of data.
    RandomDraw { m: usize, seed: u64 },
    /// RLNG: deterministic, calibrated against this segment's own radial
    /// (horospherical depth) histogram.
    RadialBand,
}

/// Monotonic "spread" proxy from the stored horospherical depth
/// `ρ = ln(1 - ||p||^2)`: `spread = -ρ` increases with Poincaré radius (0 at the
/// origin, growing without bound toward the boundary).
pub fn spread_from_depth(depth: f32) -> f32 {
    -depth
}

/// Target layer count for `n` vectors given an estimated branching factor:
/// `floor(log_b(n))`, at least 1.
pub fn target_layer_count(n: usize, branching_estimate: f64) -> usize {
    if n <= 1 || branching_estimate <= 1.0 {
        return 1;
    }
    ((n as f64).log(branching_estimate).floor() as usize).max(1)
}

/// Estimate a segment's branching factor from its own spread distribution
/// alone by bucketing `spread` into equal-width bins and taking the geometric
/// mean of the population ratio between consecutive non-empty bins.
pub fn estimate_branching(spread: &[f32], bins: usize) -> f64 {
    const FALLBACK: f64 = 2.0;
    if bins < 2 || spread.len() < bins * 2 {
        return FALLBACK;
    }
    let lo = spread.iter().cloned().fold(f32::INFINITY, f32::min);
    let hi = spread.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        return FALLBACK;
    }
    let width = (hi - lo) / bins as f32;
    let mut counts = vec![0usize; bins];
    for &s in spread {
        let idx = (((s - lo) / width) as usize).min(bins - 1);
        counts[idx] += 1;
    }
    let log_ratios: Vec<f64> = counts
        .windows(2)
        .filter(|w| w[0] > 0 && w[1] > 0)
        .map(|w| (w[1] as f64 / w[0] as f64).ln())
        .collect();
    if log_ratios.is_empty() {
        return FALLBACK;
    }
    let mean_log = log_ratios.iter().sum::<f64>() / log_ratios.len() as f64;
    mean_log.exp().max(1.5) // clamp away from a degenerate b <= 1
}

/// Boundaries on `spread` (ascending) for `target_layers` layers, sized so
/// layer `k` holds roughly `n / branching^(target_layers - k)` of the
/// broadest (smallest-spread) nodes.
pub fn compute_boundaries(
    spread: &[f32],
    target_layers: usize,
    branching_estimate: f64,
) -> Vec<f32> {
    let n = spread.len();
    if n == 0 || target_layers == 0 {
        return Vec::new();
    }
    let mut sorted: Vec<f32> = spread.to_vec();
    sorted.sort_by(f32::total_cmp);
    let mut boundaries = Vec::with_capacity(target_layers);
    for k in 0..target_layers {
        let target_count =
            (n as f64 / branching_estimate.powi((target_layers - k) as i32)).max(1.0) as usize;
        let idx = target_count.min(n - 1);
        boundaries.push(sorted[idx]);
    }
    // Ascending by construction: as k grows, the target count n/b^(L-k) grows,
    // so the sorted index (and thus the threshold) is monotonic non-decreasing.
    // `assign_layer_radial` relies on this ordering.
    debug_assert!(
        boundaries.windows(2).all(|w| w[0] <= w[1]),
        "boundaries must be ascending"
    );
    boundaries
}

/// Assigned level for a node of the given `spread` (small spread => broad,
/// general concept => high level => present in many layers).
///
/// `boundaries` is ascending, and `boundaries[k]` is the threshold below which
/// a node reaches layer `L - 1 - k` or higher. A very broad node (small spread)
/// falls under the *smallest* boundary and lands at the top level `L - 1`; a
/// specific node (large spread) falls under none and lands at level `0`.
pub fn assign_layer_radial(spread: f32, boundaries: &[f32]) -> u8 {
    let l = boundaries.len();
    for (k, &boundary) in boundaries.iter().enumerate() {
        if spread < boundary {
            return (l - 1 - k) as u8;
        }
    }
    0
}

/// Standard HNSW's random level draw: `floor(-ln(unif(0,1)) * mL)`, `mL = 1/ln(M)`.
pub fn random_level_draw(rng: &mut SplitMix64Handle, m: usize) -> u8 {
    let m_l = 1.0 / (m.max(2) as f64).ln();
    let u = rng.0.next_f64();
    ((-u.ln()) * m_l).floor() as u8
}

/// Opaque handle wrapping storage's shared [`SplitMix64`].
pub struct SplitMix64Handle(SplitMix64);

impl SplitMix64Handle {
    pub fn new(seed: u64) -> Self {
        Self(SplitMix64::new(seed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_increases_toward_the_boundary() {
        let depth_center = 0.0f32; // r = 0
        let depth_mid = (1.0f32 - 0.5f32 * 0.5f32).ln(); // r = 0.5
        let depth_far = (1.0f32 - 0.9f32 * 0.9f32).ln(); // r = 0.9
        let s_center = spread_from_depth(depth_center);
        let s_mid = spread_from_depth(depth_mid);
        let s_far = spread_from_depth(depth_far);
        assert!(s_center < s_mid);
        assert!(s_mid < s_far);
    }

    #[test]
    fn target_layer_count_matches_log_branching() {
        assert_eq!(target_layer_count(1, 4.0), 1);
        assert_eq!(target_layer_count(16, 4.0), 2);
        assert_eq!(target_layer_count(64, 4.0), 3);
        assert_eq!(target_layer_count(65, 4.0), 3);
        assert_eq!(target_layer_count(255, 4.0), 3);
        assert_eq!(target_layer_count(256, 4.0), 4);
    }

    #[test]
    fn ascending_boundaries_l_minus_1_minus_k_convention() {
        // Explicit check of the ascending-boundary `L - 1 - k` mapping:
        // boundaries = [1.0, 2.0, 3.0] (L = 3)
        // spread < 1.0 (k=0) -> L - 1 - 0 = 2 (top layer)
        // 1.0 <= spread < 2.0 (k=1) -> L - 1 - 1 = 1
        // 2.0 <= spread < 3.0 (k=2) -> L - 1 - 2 = 0
        // spread >= 3.0 -> 0
        let boundaries = [1.0f32, 2.0, 3.0];
        assert_eq!(assign_layer_radial(0.2, &boundaries), 2);
        assert_eq!(assign_layer_radial(1.5, &boundaries), 1);
        assert_eq!(assign_layer_radial(2.5, &boundaries), 0);
        assert_eq!(assign_layer_radial(5.0, &boundaries), 0);
    }

    #[test]
    fn layer_occupancy_follows_exponential_profile() {
        let b_true = 4usize;
        let mut spread = Vec::new();
        for d in 0..7u32 {
            for _ in 0..b_true.pow(d) {
                spread.push(d as f32);
            }
        }
        let n = spread.len();
        let branching = estimate_branching(&spread, 7).max(1.5);
        let target_layers = target_layer_count(n, branching);
        assert!(
            target_layers >= 3,
            "expected several layers, got {target_layers}"
        );
        let boundaries = compute_boundaries(&spread, target_layers, branching);
        assert!(boundaries.windows(2).all(|w| w[0] <= w[1]));

        let levels: Vec<u8> = spread
            .iter()
            .map(|&s| assign_layer_radial(s, &boundaries))
            .collect();

        let ge = |l: u8| levels.iter().filter(|&&x| x >= l).count();
        let mut prev = n + 1;
        for l in 0..target_layers as u8 {
            let c = ge(l);
            assert!(c > 0, "level {l} is empty");
            assert!(c < prev, "count(level>={l})={c} not below previous {prev}");
            prev = c;
        }
        let max_level = *levels.iter().max().unwrap();
        let top = levels.iter().filter(|&&x| x == max_level).count();
        assert!(
            top <= n / 20 + 2,
            "top layer holds {top} of {n} nodes — far too many (inversion?)"
        );
    }

    #[test]
    fn estimate_branching_recovers_known_factor_from_a_synthetic_tree() {
        let b = 3usize;
        let mut spread = Vec::new();
        for d in 0..6u32 {
            let count = b.pow(d);
            for _ in 0..count {
                spread.push(d as f32);
            }
        }
        let est = estimate_branching(&spread, 6);
        assert!(
            (est - b as f64).abs() < 0.5,
            "estimated {est}, expected ~{b}"
        );
    }

    #[test]
    fn estimate_branching_falls_back_on_tiny_or_flat_input() {
        assert_eq!(estimate_branching(&[1.0, 2.0], 4), 2.0);
        assert_eq!(estimate_branching(&vec![1.0f32; 100], 4), 2.0);
    }

    #[test]
    fn assign_layer_puts_broad_points_at_higher_levels() {
        let spread = vec![0.1f32, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0];
        let branching = estimate_branching(&spread, 3).max(1.5);
        let target_layers = target_layer_count(spread.len(), branching).max(2);
        let boundaries = compute_boundaries(&spread, target_layers, branching);
        let broadest_level = assign_layer_radial(spread[0], &boundaries);
        let narrowest_level = assign_layer_radial(*spread.last().unwrap(), &boundaries);
        assert!(
            broadest_level >= narrowest_level,
            "broadest point ({broadest_level}) should be at >= level of narrowest ({narrowest_level})"
        );
    }

    #[test]
    fn random_draw_is_reproducible_by_seed() {
        let mut a = SplitMix64Handle::new(7);
        let mut b = SplitMix64Handle::new(7);
        let draws_a: Vec<u8> = (0..20).map(|_| random_level_draw(&mut a, 16)).collect();
        let draws_b: Vec<u8> = (0..20).map(|_| random_level_draw(&mut b, 16)).collect();
        assert_eq!(draws_a, draws_b);
        assert!(draws_a.iter().filter(|&&l| l == 0).count() > draws_a.len() / 2);
    }
}
