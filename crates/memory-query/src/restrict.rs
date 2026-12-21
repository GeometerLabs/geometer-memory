// Purpose: Stage 1 geometric pre-restriction helpers converting Poincaré radial bands and angular
//          sectors into horospherical depth `Restriction` descriptors (`c = 1.0`).
// Architectural layer: crates/memory-query (Stage 1 geometric pre-restriction).
// Provenance: Ported from `semantic/query/crates/geometer-query/src/restrict.rs` on 2026-12-07.
// Modifications: Replaced `geometer_storage::shared_surface::kernel` FFI calls with pure-Rust
//                `memory_storage::shared_surface::{angular_distance, math}` and
//                `memory_index::{AngularSector, Restriction}`.

//! Stage 1 — geometric pre-restriction.
//!
//! Assembles a [`memory_index::Restriction`] (a radial band on stored horospherical depth `ρ`
//! and/or an angular sector) from query options.
//!
//! Two correctness invariants preserved from `geometer-query`:
//! - **Radius → depth inverts:** `ρ = ln(1 − ||p||²)` is decreasing in radius, so a radial band
//!   `[lo, hi]` maps to depth band `[ln(1 − hi²), ln(1 − lo²)]`.
//! - **Angular sector is opt-in:** Standard kNN applies no angular restriction unless explicitly
//!   requested.

use memory_index::{AngularSector, Restriction};
use memory_storage::shared_surface::{angular_distance, math};

/// Horospherical depth `ρ = ln(1 − r²)` at Poincaré radius `r` (`c = 1.0`).
pub fn depth_at_radius(r: f32) -> f32 {
    let r = r.clamp(0.0, 0.999_999);
    (1.0 - r * r).max(1e-30).ln()
}

/// Convert a Poincaré radius band `[lo, hi]` (`0 <= lo <= hi < 1`) into an ordered storage depth
/// band `(depth_lo, depth_hi)` where `depth_lo = ρ(hi)` and `depth_hi = ρ(lo)`.
pub fn radial_band_to_depth_band(lo: f32, hi: f32) -> (f32, f32) {
    let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    (depth_at_radius(hi), depth_at_radius(lo))
}

/// Build a [`Restriction`] from an optional Poincaré radial band and an optional angular sector.
pub fn build_restriction(
    radial_band: Option<(f32, f32)>,
    angular: Option<AngularSector>,
) -> Restriction {
    Restriction {
        depth_band: radial_band.map(|(lo, hi)| radial_band_to_depth_band(lo, hi)),
        angular,
    }
}

/// Build a [`Restriction`] directly from a horospherical depth band `(depth_lo, depth_hi)`.
pub fn depth_band_restriction(
    depth_lo: f32,
    depth_hi: f32,
    angular: Option<AngularSector>,
) -> Restriction {
    Restriction {
        depth_band: Some((depth_lo.min(depth_hi), depth_lo.max(depth_hi))),
        angular,
    }
}

/// Construct an [`AngularSector`] centered on the query's Poincaré unit direction with half-angle
/// `max_angle` (in radians).
pub fn query_sector(query_lorentz: &[f32], max_angle: f32) -> AngularSector {
    let p = math::lorentz_to_poincare_f32(query_lorentz);
    let n = p.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
    AngularSector {
        dir: p.iter().map(|&v| v / n).collect(),
        max_angle,
    }
}

/// Evaluate whether a point with horospherical `depth` and Lorentz coordinates `lorentz` satisfies
/// `restriction`. Projects Lorentz → Poincaré only when an angular sector is configured.
pub fn in_restriction(restriction: &Restriction, depth: f32, lorentz: &[f32]) -> bool {
    if let Some((lo, hi)) = restriction.depth_band {
        if depth < lo || depth > hi {
            return false;
        }
    }
    if let Some(sec) = &restriction.angular {
        let p = math::lorentz_to_poincare_f32(lorentz);
        if angular_distance(&sec.dir, &p) > sec.max_angle {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_lorentz(p: &[f32]) -> Vec<f32> {
        math::poincare_to_lorentz_f32(p)
    }

    #[test]
    fn radial_band_admits_midradius_excludes_boundary() {
        let r = build_restriction(Some((0.2, 0.7)), None);
        let mid = to_lorentz(&[0.5, 0.0, 0.0]);
        let far = to_lorentz(&[0.9, 0.0, 0.0]);
        let near0 = to_lorentz(&[0.05, 0.0, 0.0]);
        assert!(in_restriction(&r, depth_at_radius(0.5), &mid));
        assert!(!in_restriction(&r, depth_at_radius(0.9), &far));
        assert!(!in_restriction(&r, depth_at_radius(0.05), &near0));
    }

    #[test]
    fn depth_band_bounds_are_ordered_after_swap() {
        let (lo, hi) = radial_band_to_depth_band(0.2, 0.7);
        assert!(lo <= hi);
        assert!((lo - depth_at_radius(0.7)).abs() < 1e-6);
        assert!((hi - depth_at_radius(0.2)).abs() < 1e-6);
    }

    #[test]
    fn no_restriction_admits_everything() {
        let r = build_restriction(None, None);
        let far = to_lorentz(&[0.95, 0.0, 0.0]);
        assert!(in_restriction(&r, depth_at_radius(0.95), &far));
    }

    #[test]
    fn angular_sector_excludes_off_axis() {
        let axis = to_lorentz(&[0.5, 0.0, 0.0]);
        let sec = query_sector(&axis, 0.3);
        let r = build_restriction(None, Some(sec));
        let on = to_lorentz(&[0.6, 0.0, 0.0]);
        let off = to_lorentz(&[0.0, 0.6, 0.0]);
        assert!(in_restriction(&r, depth_at_radius(0.6), &on));
        assert!(!in_restriction(&r, depth_at_radius(0.6), &off));
    }
}
