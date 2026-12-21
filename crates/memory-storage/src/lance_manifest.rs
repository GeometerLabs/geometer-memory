// Purpose: Versioned Apache-2.0 columnar snapshot manifest (`LanceSnapshotManifest`) aligned with
//          `memory_snapshot_id` for deterministic zero-C++ export and verified reload.
// Architectural layer: crates/memory-storage (depends on `memory-core::jcs` only; zero C++/Arrow/Tokio).
// Provenance: New Geometer Memory module patterned on `semantic/storage/crates/geometer-storage/src/segment.rs`
//             and `memory/crates/memory-core/src/snapshot.rs` on 2026-12-07.
// Modifications: Introduces versioned columnar JSON shards (Parquet-compatible schema metadata) and
//                JCS-canonical SHA-256 manifest digests aligned with `memory_snapshot_id` and
//                `taxonomy_snapshot_id`.

//! Versioned columnar snapshot manifest aligned with `memory_snapshot_id`.
//!
//! Exports per-plane columnar shards (storing encrypted payloads in base64, never plaintext)
//! alongside a JCS-canonical `manifest.json` carrying SHA-256 commitments over every segment
//! file, every columnar shard, `memory_snapshot_id`, and `taxonomy_snapshot_id`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use memory_core::jcs::to_jcs_bytes;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::calib::EngineGeometryConfig;
use crate::error::{Result, StorageError};
use crate::segment::{SegmentReader, StorageRecord};

/// Canonical schema identifier for Geometer Memory snapshot manifests.
pub const MANIFEST_SCHEMA: &str = "geometer-memory-lance-manifest/v1";

/// Format version for [`LanceSnapshotManifest`].
pub const MANIFEST_FORMAT_VERSION: u32 = 1;

/// Logical format identifier for columnar shard exports.
pub const COLUMNAR_SHARD_FORMAT: &str = "parquet-compatible-columnar-json/v1";

/// Domain separation prefix for [`LanceSnapshotManifest::manifest_digest`].
pub const MANIFEST_DIGEST_DOMAIN: &[u8] = b"geometer-memory-lance-manifest/1\0";

/// Parquet-compatible column descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnSchema {
    pub name: String,
    pub logical_type: String,
    pub nullable: bool,
}

/// Integrity entry for a persisted `GMSG` segment file included in a snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentManifestEntry {
    pub segment_file: String,
    pub sha256_hex: String,
    pub record_count: usize,
    pub live_count: usize,
    pub hyp_dim: usize,
    pub euclid_dim: usize,
    pub byte_len: u64,
}

/// Integrity and schema entry for a columnar shard exported per epistemic plane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnarShardExport {
    pub plane: String,
    pub format: String,
    pub columns: Vec<ColumnSchema>,
    pub row_count: usize,
    pub sha256_hex: String,
    pub relative_path: String,
}

/// Versioned columnar snapshot manifest aligned with `memory_snapshot_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanceSnapshotManifest {
    pub schema: String,
    pub format_version: u32,
    pub tenant_id: String,
    pub memory_snapshot_id: String,
    pub taxonomy_snapshot_id: String,
    pub snapshot_version: u64,
    pub geometry: EngineGeometryConfig,
    pub segments: Vec<SegmentManifestEntry>,
    pub columnar_shards: Vec<ColumnarShardExport>,
    pub manifest_digest: String,
}

/// Column-oriented shard payload (Parquet-compatible column arrays; encrypted payloads only).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnarShardPayload {
    pub format: String,
    pub plane: String,
    pub row_count: usize,
    pub id: Vec<u64>,
    pub external_id: Vec<String>,
    pub tenant_id: Vec<String>,
    pub subject_id: Vec<Option<String>>,
    pub lorentz: Vec<Vec<f32>>,
    pub euclid: Vec<Vec<f32>>,
    pub payload_encrypted_b64: Vec<String>,
    pub tombstone: Vec<bool>,
}

/// Canonical Parquet-compatible column schema for exported shards.
pub fn default_shard_schema() -> Vec<ColumnSchema> {
    vec![
        ColumnSchema {
            name: "id".into(),
            logical_type: "UINT64".into(),
            nullable: false,
        },
        ColumnSchema {
            name: "external_id".into(),
            logical_type: "UTF8".into(),
            nullable: false,
        },
        ColumnSchema {
            name: "tenant_id".into(),
            logical_type: "UTF8".into(),
            nullable: false,
        },
        ColumnSchema {
            name: "subject_id".into(),
            logical_type: "UTF8".into(),
            nullable: true,
        },
        ColumnSchema {
            name: "lorentz".into(),
            logical_type: "LIST<FLOAT32>".into(),
            nullable: false,
        },
        ColumnSchema {
            name: "euclid".into(),
            logical_type: "LIST<FLOAT32>".into(),
            nullable: false,
        },
        ColumnSchema {
            name: "payload_encrypted_b64".into(),
            logical_type: "BINARY_BASE64".into(),
            nullable: false,
        },
        ColumnSchema {
            name: "tombstone".into(),
            logical_type: "BOOLEAN".into(),
            nullable: false,
        },
    ]
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize().as_slice())
}

fn compute_manifest_digest(manifest: &LanceSnapshotManifest) -> Result<String> {
    let unsigned = json!({
        "schema": manifest.schema,
        "format_version": manifest.format_version,
        "tenant_id": manifest.tenant_id,
        "memory_snapshot_id": manifest.memory_snapshot_id,
        "taxonomy_snapshot_id": manifest.taxonomy_snapshot_id,
        "snapshot_version": manifest.snapshot_version,
        "geometry": manifest.geometry,
        "segments": manifest.segments,
        "columnar_shards": manifest.columnar_shards,
    });
    let canonical = to_jcs_bytes(&unsigned)
        .map_err(|e| StorageError::Manifest(format!("JCS canonicalization failed: {e}")))?;
    let mut hasher = Sha256::new();
    hasher.update(MANIFEST_DIGEST_DOMAIN);
    hasher.update(&canonical);
    Ok(hex::encode(hasher.finalize().as_slice()))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        uuid::Uuid::new_v4()
    ));
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Export a deterministic versioned columnar snapshot manifest and per-plane columnar shards
/// into `export_dir`, aligned with `memory_snapshot_id` and `taxonomy_snapshot_id`.
///
/// Writes `<export_dir>/shards/<plane>.columnar.json` for each plane present (in sorted order)
/// and `<export_dir>/manifest.json` (canonical JCS bytes).
#[allow(clippy::too_many_arguments)]
pub fn export_snapshot_manifest(
    export_dir: impl AsRef<Path>,
    tenant_id: &str,
    memory_snapshot_id: &str,
    taxonomy_snapshot_id: &str,
    snapshot_version: u64,
    geometry: EngineGeometryConfig,
    segment_paths: &[impl AsRef<Path>],
    records: &[StorageRecord],
) -> Result<LanceSnapshotManifest> {
    geometry.validate()?;
    let export_dir = export_dir.as_ref();
    let shards_dir = export_dir.join("shards");
    fs::create_dir_all(&shards_dir)?;

    // Gather deterministic segment manifest entries sorted by filename.
    let mut segments: Vec<SegmentManifestEntry> = Vec::with_capacity(segment_paths.len());
    for seg_path in segment_paths {
        let p = seg_path.as_ref();
        let reader = SegmentReader::open(p)?;
        let file_name = p
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| StorageError::Manifest("segment path has invalid filename".into()))?
            .to_string();
        let live_count = reader.n.saturating_sub(reader.tombstone_count());
        segments.push(SegmentManifestEntry {
            segment_file: file_name,
            sha256_hex: hex::encode(reader.file_digest()),
            record_count: reader.n,
            live_count,
            hyp_dim: reader.dim,
            euclid_dim: reader.euclid_dim,
            byte_len: reader.byte_len() as u64,
        });
    }
    segments.sort_by(|a, b| a.segment_file.cmp(&b.segment_file));

    // Group records deterministically by plane (sorted by plane, then record id).
    let mut by_plane: BTreeMap<String, Vec<&StorageRecord>> = BTreeMap::new();
    for rec in records {
        if rec.tenant_id != tenant_id {
            return Err(StorageError::TenantIsolation(format!(
                "manifest export for tenant '{}' refused record from tenant '{}'",
                tenant_id, rec.tenant_id
            )));
        }
        by_plane.entry(rec.plane.clone()).or_default().push(rec);
    }

    let mut columnar_shards: Vec<ColumnarShardExport> = Vec::with_capacity(by_plane.len());
    let schema = default_shard_schema();

    for (plane, mut recs) in by_plane {
        recs.sort_by_key(|r| r.id);
        let row_count = recs.len();
        let mut payload = ColumnarShardPayload {
            format: COLUMNAR_SHARD_FORMAT.to_string(),
            plane: plane.clone(),
            row_count,
            id: Vec::with_capacity(row_count),
            external_id: Vec::with_capacity(row_count),
            tenant_id: Vec::with_capacity(row_count),
            subject_id: Vec::with_capacity(row_count),
            lorentz: Vec::with_capacity(row_count),
            euclid: Vec::with_capacity(row_count),
            payload_encrypted_b64: Vec::with_capacity(row_count),
            tombstone: Vec::with_capacity(row_count),
        };
        for r in recs {
            payload.id.push(r.id);
            payload.external_id.push(r.external_id.clone());
            payload.tenant_id.push(r.tenant_id.clone());
            payload.subject_id.push(r.subject_id.clone());
            payload.lorentz.push(r.lorentz.clone());
            payload.euclid.push(r.euclid.clone());
            payload.payload_encrypted_b64.push(B64.encode(&r.payload_encrypted));
            payload.tombstone.push(r.tombstone);
        }

        let safe_plane: String = plane
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let rel_path = format!("shards/{safe_plane}.columnar.json");
        let full_path = export_dir.join(&rel_path);
        let shard_bytes = serde_json::to_vec(&payload)
            .map_err(|e| StorageError::Manifest(format!("shard serialization failed: {e}")))?;
        let digest = sha256_hex(&shard_bytes);
        write_atomic(&full_path, &shard_bytes)?;

        columnar_shards.push(ColumnarShardExport {
            plane,
            format: COLUMNAR_SHARD_FORMAT.to_string(),
            columns: schema.clone(),
            row_count,
            sha256_hex: digest,
            relative_path: rel_path,
        });
    }

    let mut manifest = LanceSnapshotManifest {
        schema: MANIFEST_SCHEMA.to_string(),
        format_version: MANIFEST_FORMAT_VERSION,
        tenant_id: tenant_id.to_string(),
        memory_snapshot_id: memory_snapshot_id.to_string(),
        taxonomy_snapshot_id: taxonomy_snapshot_id.to_string(),
        snapshot_version,
        geometry,
        segments,
        columnar_shards,
        manifest_digest: String::new(),
    };
    manifest.manifest_digest = compute_manifest_digest(&manifest)?;

    let manifest_val = serde_json::to_value(&manifest)
        .map_err(|e| StorageError::Manifest(format!("manifest value error: {e}")))?;
    let manifest_bytes = to_jcs_bytes(&manifest_val)
        .map_err(|e| StorageError::Manifest(format!("manifest JCS error: {e}")))?;
    write_atomic(&export_dir.join("manifest.json"), &manifest_bytes)?;

    Ok(manifest)
}

/// Load `manifest.json` from `export_dir`, verify its canonical SHA-256 `manifest_digest`,
/// validate `geometry` (`c = 1.0`), and verify the SHA-256 digest of every columnar shard file.
pub fn load_and_verify_manifest(export_dir: impl AsRef<Path>) -> Result<LanceSnapshotManifest> {
    let export_dir = export_dir.as_ref();
    let raw = fs::read(export_dir.join("manifest.json"))?;
    let manifest: LanceSnapshotManifest = serde_json::from_slice(&raw)
        .map_err(|e| StorageError::Manifest(format!("invalid manifest JSON: {e}")))?;

    if manifest.schema != MANIFEST_SCHEMA {
        return Err(StorageError::Manifest(format!(
            "unsupported manifest schema: {}",
            manifest.schema
        )));
    }
    if manifest.format_version != MANIFEST_FORMAT_VERSION {
        return Err(StorageError::Manifest(format!(
            "unsupported manifest format_version: {}",
            manifest.format_version
        )));
    }
    manifest.geometry.validate()?;

    let recomputed = compute_manifest_digest(&manifest)?;
    if recomputed != manifest.manifest_digest {
        return Err(StorageError::Manifest(format!(
            "manifest_digest mismatch: expected {}, recomputed {}",
            manifest.manifest_digest, recomputed
        )));
    }

    for shard in &manifest.columnar_shards {
        let shard_path = export_dir.join(&shard.relative_path);
        let bytes = fs::read(&shard_path).map_err(|e| {
            StorageError::Manifest(format!("missing shard '{}': {e}", shard.relative_path))
        })?;
        let actual_sha = sha256_hex(&bytes);
        if actual_sha != shard.sha256_hex {
            return Err(StorageError::Manifest(format!(
                "shard '{}' SHA-256 mismatch: expected {}, got {}",
                shard.relative_path, shard.sha256_hex, actual_sha
            )));
        }
    }

    Ok(manifest)
}

/// Reload all [`StorageRecord`]s deterministically from a verified [`LanceSnapshotManifest`].
pub fn reload_records_from_manifest(
    manifest: &LanceSnapshotManifest,
    export_dir: impl AsRef<Path>,
) -> Result<Vec<StorageRecord>> {
    let export_dir = export_dir.as_ref();
    let mut records = Vec::new();
    for shard in &manifest.columnar_shards {
        let bytes = fs::read(export_dir.join(&shard.relative_path))?;
        let actual_sha = sha256_hex(&bytes);
        if actual_sha != shard.sha256_hex {
            return Err(StorageError::Manifest(format!(
                "shard '{}' modified before reload",
                shard.relative_path
            )));
        }
        let payload: ColumnarShardPayload = serde_json::from_slice(&bytes)
            .map_err(|e| StorageError::Manifest(format!("corrupt shard JSON: {e}")))?;
        if payload.row_count != shard.row_count
            || payload.id.len() != payload.row_count
            || payload.external_id.len() != payload.row_count
            || payload.tenant_id.len() != payload.row_count
            || payload.subject_id.len() != payload.row_count
            || payload.lorentz.len() != payload.row_count
            || payload.euclid.len() != payload.row_count
            || payload.payload_encrypted_b64.len() != payload.row_count
            || payload.tombstone.len() != payload.row_count
        {
            return Err(StorageError::Manifest(
                "columnar shard column length mismatch".into(),
            ));
        }
        for i in 0..payload.row_count {
            let cipher = B64
                .decode(&payload.payload_encrypted_b64[i])
                .map_err(|e| StorageError::Manifest(format!("bad base64 payload: {e}")))?;
            records.push(StorageRecord {
                id: payload.id[i],
                external_id: payload.external_id[i].clone(),
                tenant_id: payload.tenant_id[i].clone(),
                subject_id: payload.subject_id[i].clone(),
                plane: payload.plane.clone(),
                lorentz: payload.lorentz[i].clone(),
                euclid: payload.euclid[i].clone(),
                payload_encrypted: cipher,
                tombstone: payload.tombstone[i],
            });
        }
    }
    records.sort_by_key(|r| r.id);
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math;
    use crate::segment::TenantStorage;

    #[test]
    fn export_verify_and_reload_manifest_is_deterministic_and_tamper_evident() {
        let tmp = tempfile::tempdir().unwrap();
        let storage = TenantStorage::open(tmp.path(), "tenant_m").unwrap();
        let dim = 4;

        let recs = vec![
            StorageRecord {
                id: 10,
                external_id: "fact_10".into(),
                tenant_id: "tenant_m".into(),
                subject_id: Some("subj_1".into()),
                plane: "world".into(),
                lorentz: math::poincare_to_lorentz_f32(&[0.1, 0.2, 0.0, 0.0]),
                euclid: vec![],
                payload_encrypted: b"enc_10".to_vec(),
                tombstone: false,
            },
            StorageRecord {
                id: 20,
                external_id: "fact_20".into(),
                tenant_id: "tenant_m".into(),
                subject_id: None,
                plane: "experience".into(),
                lorentz: math::poincare_to_lorentz_f32(&[0.3, -0.1, 0.0, 0.0]),
                euclid: vec![],
                payload_encrypted: b"enc_20".to_vec(),
                tombstone: false,
            },
        ];

        let (seg_path, _) = storage.write_segment(&recs, dim, 0).unwrap();
        let geom = EngineGeometryConfig::pure_hyperbolic(dim).unwrap();

        let export_a = tmp.path().join("export_a");
        let export_b = tmp.path().join("export_b");
        let snap_id = "aa".repeat(32);
        let tax_id = "bb".repeat(32);

        let m1 = export_snapshot_manifest(
            &export_a,
            "tenant_m",
            &snap_id,
            &tax_id,
            1,
            geom.clone(),
            &[&seg_path],
            &recs,
        )
        .unwrap();
        let m2 = export_snapshot_manifest(
            &export_b,
            "tenant_m",
            &snap_id,
            &tax_id,
            1,
            geom,
            &[&seg_path],
            &recs,
        )
        .unwrap();

        assert_eq!(m1.manifest_digest, m2.manifest_digest);
        assert_eq!(m1.columnar_shards.len(), 2);

        let verified = load_and_verify_manifest(&export_a).unwrap();
        assert_eq!(verified, m1);

        let reloaded = reload_records_from_manifest(&verified, &export_a).unwrap();
        assert_eq!(reloaded, recs);

        // Tampering with a columnar shard MUST fail verification.
        let shard_file = export_a.join(&verified.columnar_shards[0].relative_path);
        let mut raw = fs::read(&shard_file).unwrap();
        raw.push(b' ');
        fs::write(&shard_file, &raw).unwrap();
        assert!(matches!(
            load_and_verify_manifest(&export_a),
            Err(StorageError::Manifest(_))
        ));
    }
}
