// Purpose: Manifold calibration prescription parser and strict `c = 1.0` `EngineGeometryConfig`.
// Architectural layer: crates/memory-storage (pure-Rust storage engine geometry validation).
// Provenance: Ported from `semantic/storage/crates/geometer-storage/src/calib.rs` on 2026-12-07.
// Modifications: Replaced `EngineConfig` with standalone serializable `EngineGeometryConfig`
//                enforcing `c = 1.0` and rejecting spherical (`S`) factors or non-unit curvature;
//                added `Serialize`/`Deserialize` derives for manifest persistence.

//! Calibration prescription parsing and strict `c = 1.0` engine geometry configuration.
//!
//! Parses manifold specifications such as `"H16"` or `"H11 x R5"` and validates them
//! into an [`EngineGeometryConfig`]. Spherical (`S`) factors, multiple `H`/`R` factors,
//! and any curvature `c != 1.0` are rejected loudly.

use serde::{Deserialize, Serialize};

use crate::error::{Result, StorageError};

/// A manifold component kind matching the audit's `H`/`R`/`S` notation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComponentKind {
    Hyperbolic,
    Euclidean,
    Spherical,
}

/// One factor of a (possibly product) manifold, e.g. `H11`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifoldComponent {
    pub kind: ComponentKind,
    pub dim: u16,
}

/// Validated storage engine geometry configuration strictly enforcing `c = 1.0`
/// and a single hyperbolic factor `ℍ^p` optionally paired with a Euclidean factor `ℝ^q`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineGeometryConfig {
    pub hyp_dim: usize,
    pub euclid_dim: usize,
    pub curvature: f32,
}

impl EngineGeometryConfig {
    /// Pure hyperbolic configuration `ℍ^hyp_dim` at `c = 1.0`.
    pub fn pure_hyperbolic(hyp_dim: usize) -> Result<Self> {
        Self::new_product(hyp_dim, 0, 1.0)
    }

    /// Product-manifold configuration `ℍ^hyp_dim × ℝ^euclid_dim` enforcing `c = 1.0`.
    pub fn new_product(hyp_dim: usize, euclid_dim: usize, curvature: f32) -> Result<Self> {
        let cfg = Self {
            hyp_dim,
            euclid_dim,
            curvature,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Enforce `hyp_dim > 0` and exact unit curvature `c = 1.0`.
    pub fn validate(&self) -> Result<()> {
        if self.hyp_dim == 0 {
            return Err(StorageError::InvalidArgument(
                "EngineGeometryConfig requires hyp_dim > 0".into(),
            ));
        }
        if !self.curvature.is_finite() || (self.curvature - 1.0).abs() > f32::EPSILON {
            return Err(StorageError::InvalidArgument(format!(
                "unsupported curvature {}: memory-storage enforces exact c = 1.0",
                self.curvature
            )));
        }
        Ok(())
    }

    /// Total embedding dimension `hyp_dim + euclid_dim`.
    pub fn total_dim(&self) -> usize {
        self.hyp_dim + self.euclid_dim
    }
}

/// A parsed manifold prescription: factor list, curvature (defaults to `1.0`), and verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prescription {
    pub components: Vec<ManifoldComponent>,
    pub curvature: f32,
    pub verdict: String,
}

impl Prescription {
    /// Total embedding dimension across all factors.
    pub fn total_dim(&self) -> usize {
        self.components.iter().map(|c| c.dim as usize).sum()
    }

    /// True iff the prescription is a single hyperbolic factor.
    pub fn is_pure_hyperbolic(&self) -> bool {
        self.components.len() == 1 && self.components[0].kind == ComponentKind::Hyperbolic
    }

    /// True iff the prescription is exactly one `ℍ` factor (with `dim > 0`), optionally
    /// one `ℝ` factor, zero `𝕊` factors, and exact `c = 1.0`.
    pub fn is_engine_supported(&self) -> bool {
        let n_h = self
            .components
            .iter()
            .filter(|c| c.kind == ComponentKind::Hyperbolic)
            .count();
        let n_r = self
            .components
            .iter()
            .filter(|c| c.kind == ComponentKind::Euclidean)
            .count();
        let n_s = self
            .components
            .iter()
            .filter(|c| c.kind == ComponentKind::Spherical)
            .count();
        let h_nonzero = self
            .components
            .iter()
            .filter(|c| c.kind == ComponentKind::Hyperbolic)
            .all(|c| c.dim > 0);
        n_h == 1
            && h_nonzero
            && n_r <= 1
            && n_s == 0
            && self.curvature.is_finite()
            && (self.curvature - 1.0).abs() <= f32::EPSILON
    }

    /// Derive a validated [`EngineGeometryConfig`] enforcing `c = 1.0` and rejecting `S` factors.
    pub fn to_geometry_config(&self) -> Result<EngineGeometryConfig> {
        if !self.is_engine_supported() {
            return Err(StorageError::InvalidArgument(format!(
                "prescription {:?} (c={}) unsupported: requires a single H factor, optionally \
                 one R factor, zero S factors, and exact c = 1.0",
                self.components, self.curvature
            )));
        }
        let hyp_dim = self
            .components
            .iter()
            .find(|c| c.kind == ComponentKind::Hyperbolic)
            .expect("is_engine_supported guarantees one H factor")
            .dim as usize;
        let euclid_dim = self
            .components
            .iter()
            .find(|c| c.kind == ComponentKind::Euclidean)
            .map(|c| c.dim as usize)
            .unwrap_or(0);
        EngineGeometryConfig::new_product(hyp_dim, euclid_dim, self.curvature)
    }
}

/// Parse a manifold string like `"H16"`, `"H11 x R5"`, or `"H8 × R4 × S4"`
/// (case-insensitive; factors separated by `x`/`X`/`×`, each `<kind><dim>`).
pub fn parse_manifold(s: &str) -> Result<Vec<ManifoldComponent>> {
    let mut out = Vec::new();
    for raw in s.split(['x', 'X', '×']) {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        let mut chars = tok.chars();
        let kind = match chars.next().unwrap().to_ascii_uppercase() {
            'H' => ComponentKind::Hyperbolic,
            'R' | 'E' => ComponentKind::Euclidean,
            'S' => ComponentKind::Spherical,
            k => {
                return Err(StorageError::InvalidArgument(format!(
                    "unknown manifold factor kind '{k}' in {s:?}"
                )));
            }
        };
        let dim: u16 = chars.as_str().trim().parse().map_err(|_| {
            StorageError::InvalidArgument(format!("bad factor dimension in {s:?}"))
        })?;
        out.push(ManifoldComponent { kind, dim });
    }
    if out.is_empty() {
        return Err(StorageError::InvalidArgument(format!(
            "no manifold factors parsed from {s:?}"
        )));
    }
    Ok(out)
}

/// Load a prescription from calibration JSON (`controls.<corpus_key>` or flat top-level).
pub fn load_prescription(json: &str, corpus_key: Option<&str>) -> Result<Prescription> {
    let root: serde_json::Value = serde_json::from_str(json)
        .map_err(|e| StorageError::InvalidArgument(format!("invalid calibration JSON: {e}")))?;

    let entry = match corpus_key {
        Some(key) => root
            .get("controls")
            .and_then(|c| c.get(key))
            .ok_or_else(|| {
                StorageError::InvalidArgument(format!("no controls entry '{key}' in calibration"))
            })?,
        None => &root,
    };

    let manifold_str = entry
        .get("manifold")
        .and_then(|m| m.as_str())
        .ok_or_else(|| StorageError::InvalidArgument("prescription has no `manifold`".into()))?;
    let components = parse_manifold(manifold_str)?;

    let curvature = entry
        .get("curvature")
        .and_then(|c| c.as_f64())
        .map(|c| c as f32)
        .unwrap_or(1.0);

    let verdict = entry
        .get("verdict")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    Ok(Prescription {
        components,
        curvature,
        verdict,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pure_and_product_manifolds() {
        let pure = parse_manifold("H16").unwrap();
        assert_eq!(
            pure,
            vec![ManifoldComponent {
                kind: ComponentKind::Hyperbolic,
                dim: 16
            }]
        );

        let prod = parse_manifold("H11 x R5").unwrap();
        assert_eq!(prod.len(), 2);
        assert_eq!(prod[0].kind, ComponentKind::Hyperbolic);
        assert_eq!(prod[1].kind, ComponentKind::Euclidean);

        let tri = parse_manifold("H8 × R4 × S4").unwrap();
        assert_eq!(tri.len(), 3);
        assert_eq!(tri[2].kind, ComponentKind::Spherical);
    }

    #[test]
    fn rejects_spherical_and_nonunit_curvature() {
        let spherical = Prescription {
            components: parse_manifold("H8 x R4 x S4").unwrap(),
            curvature: 1.0,
            verdict: "".into(),
        };
        assert!(spherical.to_geometry_config().is_err());

        let curved = Prescription {
            components: parse_manifold("H16").unwrap(),
            curvature: 1.4,
            verdict: "".into(),
        };
        assert!(curved.to_geometry_config().is_err());
        assert!(EngineGeometryConfig::new_product(16, 0, 0.5).is_err());

        let two_h = Prescription {
            components: parse_manifold("H8 x H8").unwrap(),
            curvature: 1.0,
            verdict: "".into(),
        };
        assert!(two_h.to_geometry_config().is_err());
    }

    #[test]
    fn valid_pure_and_product_become_geometry_config() {
        let p = Prescription {
            components: parse_manifold("H11 x R5").unwrap(),
            curvature: 1.0,
            verdict: "product".into(),
        };
        let cfg = p.to_geometry_config().unwrap();
        assert_eq!(cfg.hyp_dim, 11);
        assert_eq!(cfg.euclid_dim, 5);
        assert_eq!(cfg.curvature, 1.0);
        assert_eq!(cfg.total_dim(), 16);
    }
}
