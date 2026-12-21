// Purpose: Deterministic SplitMix64 PRNG for anchor generation and compaction drift sampling.
// Architectural layer: crates/memory-storage (non-cryptographic deterministic PRNG).
// Provenance: Ported from `semantic/storage/crates/geometer-storage/src/rng.rs` on 2026-12-07.
// Modifications: Verbatim port with provenance header; zero external dependencies.

//! SplitMix64 — a tiny, dependency-free deterministic PRNG.
//!
//! Used for reproducible-by-seed anchor generation, compaction drift sampling,
//! and (via `shared_surface`) downstream index crates. Not cryptographic.

/// Deterministic SplitMix64 PRNG state.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1)`, never exactly 0 (safe for `ln`). 53-bit mantissa.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard-normal sample via Box-Muller.
    pub fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}
