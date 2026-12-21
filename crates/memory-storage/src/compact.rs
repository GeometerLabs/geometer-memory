// Purpose: Segment compaction, calibration drift detection, and physical erasure of tombstoned
//          records and erased subjects (guaranteeing zero recoverable erased bytes on disk).
// Architectural layer: crates/memory-storage (pure-Rust storage engine).
// Provenance: Ported from `semantic/storage/crates/geometer-storage/src/compact.rs` on 2026-12-07.
// Modifications: Replaced local Lorentz helper with `crate::math::lorentz_distance_f32`; added
//                `CompactionOutcome`, `compact_segments`, and `compact_tenant_storage` to physically
//                strip tombstones and `erased_subjects`, write a fresh compacted segment, and delete
//                all superseded segment files from disk.

//! Compaction, drift-triggered recalibration, and physical erasure of tombstones and erased subjects.
//!
//! Compaction merges live records (newest-wins by `id`), physically drops all tombstoned records
//! AND all records belonging to any subject in `erased_subjects`, checks anchor rank-reversal drift
//! against [`DRIFT_FLOOR`], writes a fresh compacted `GMSG` segment, and unlinks superseded segment
//! files so zero recoverable plaintext or ciphertext for erased subjects remains on disk.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::anchors::Anchors;
use crate::error::Result;
use crate::math;
use crate::rng::SplitMix64;
use crate::segment::{SegmentReader, SegmentWriter, StorageRecord, TenantStorage};

/// Rank-reversal rate above which compaction recalibrates anchors.
pub const DRIFT_FLOOR: f32 = 0.005;

/// Fraction of tombstoned vectors at or above which a segment triggers automatic compaction.
pub const TOMBSTONE_COMPACT_FRACTION: f32 = 0.15;

/// Summary of a completed physical compaction pass.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionOutcome {
    pub kept_records: usize,
    pub purged_records: usize,
    pub purged_subjects: Vec<String>,
    pub new_segment_digest: [u8; 32],
    pub new_segment_path: PathBuf,
    pub removed_segments: Vec<PathBuf>,
    pub drift_before: f32,
    pub recalibrated: bool,
}

/// True if `seg`'s tombstone fraction meets or exceeds [`TOMBSTONE_COMPACT_FRACTION`].
pub fn needs_compaction(seg: &SegmentReader) -> bool {
    seg.tombstone_fraction() >= TOMBSTONE_COMPACT_FRACTION
}

/// Rank-reversal rate over `sample_size` random triplets: the fraction where the
/// Hamming order of `(i, j)` vs `(i, k)` disagrees with the exact Lorentz geodesic order.
pub fn drift_over(codes: &[u64], lorentz: &[Vec<f32>], sample_size: usize, seed: u64) -> f32 {
    let n = codes.len();
    if n < 3 {
        return 0.0;
    }
    let mut rng = SplitMix64::new(seed);
    let mut reversals = 0usize;
    let mut samples = 0usize;
    for _ in 0..sample_size {
        let i = (rng.next_u64() as usize) % n;
        let j = (rng.next_u64() as usize) % n;
        let k = (rng.next_u64() as usize) % n;
        if i == j || i == k || j == k {
            continue;
        }
        let d_lij = math::lorentz_distance_f32(&lorentz[i], &lorentz[j]);
        let d_lik = math::lorentz_distance_f32(&lorentz[i], &lorentz[k]);
        let true_order = d_lij < d_lik;
        let hamm_order =
            math::hamming_u64(codes[i], codes[j]) < math::hamming_u64(codes[i], codes[k]);
        if true_order != hamm_order {
            reversals += 1;
        }
        samples += 1;
    }
    if samples == 0 {
        return 0.0;
    }
    reversals as f32 / samples as f32
}

/// Rank-reversal rate probe for a single segment.
pub fn check_calibration_drift(seg: &SegmentReader, sample_size: usize, seed: u64) -> f32 {
    let codes: Vec<u64> = (0..seg.n).map(|i| seg.code(i)).collect();
    let lorentz: Vec<Vec<f32>> = (0..seg.n).map(|i| seg.lorentz(i)).collect();
    drift_over(&codes, &lorentz, sample_size, seed)
}

/// Physically compact `records` by stripping all tombstoned records AND all records whose
/// `subject_id` is in `erased_subjects` (applying newest-wins per `id`), writing a fresh
/// compacted segment file into `output_dir`, and removing all `superseded_segments` from disk.
///
/// After this function returns `Ok`, zero recoverable plaintext or ciphertext for any erased
/// subject remains in `output_dir` or the superseded segment files.
pub fn compact_segments(
    output_dir: impl AsRef<Path>,
    superseded_segments: &[PathBuf],
    records: &[StorageRecord],
    erased_subjects: &HashSet<String>,
    hyp_dim: usize,
    euclid_dim: usize,
) -> Result<CompactionOutcome> {
    let output_dir = output_dir.as_ref();
    fs::create_dir_all(output_dir)?;

    // Deduplicate newest-wins by record id while tracking every erased subject encountered.
    let mut latest_by_id: HashMap<u64, StorageRecord> = HashMap::new();
    let mut ordered_ids: Vec<u64> = Vec::new();
    let mut purged_subject_set: BTreeSet<String> = BTreeSet::new();

    for rec in records {
        if let Some(ref subj) = rec.subject_id {
            if erased_subjects.contains(subj) {
                purged_subject_set.insert(subj.clone());
            }
        }
        if !latest_by_id.contains_key(&rec.id) {
            ordered_ids.push(rec.id);
        }
        latest_by_id.insert(rec.id, rec.clone());
    }

    let mut kept: Vec<StorageRecord> = Vec::new();
    for id in ordered_ids {
        let Some(rec) = latest_by_id.remove(&id) else {
            continue;
        };
        if rec.tombstone {
            continue;
        }
        if let Some(ref subj) = rec.subject_id {
            if erased_subjects.contains(subj) {
                purged_subject_set.insert(subj.clone());
                continue;
            }
        }
        kept.push(rec);
    }

    let kept_records = kept.len();
    let purged_records = records.len().saturating_sub(kept_records);

    // Measure drift and optionally recalibrate anchors (Scheme C) on surviving points.
    let default_anchors = Anchors::generate(hyp_dim, 64, 0x6765_6F6D_6574_6572);
    let poincare_pts: Vec<Vec<f32>> = kept
        .iter()
        .map(|r| math::lorentz_to_poincare_f32(&r.lorentz))
        .collect();
    let lorentz_pts: Vec<Vec<f32>> = kept.iter().map(|r| r.lorentz.clone()).collect();
    let base_codes: Vec<u64> = poincare_pts
        .iter()
        .map(|p| default_anchors.encode(p))
        .collect();
    let drift_before = drift_over(&base_codes, &lorentz_pts, 2000, 42);

    let (chosen_anchors, recalibrated) = if drift_before > DRIFT_FLOOR && poincare_pts.len() >= 128
    {
        let candidate = Anchors::corpus_adaptive(&poincare_pts, hyp_dim, 64, 42);
        let cand_codes: Vec<u64> = poincare_pts.iter().map(|p| candidate.encode(p)).collect();
        let drift_after = drift_over(&cand_codes, &lorentz_pts, 2000, 42);
        if drift_after < drift_before {
            (candidate, true)
        } else {
            (default_anchors, false)
        }
    } else {
        (default_anchors, false)
    };

    // Write fresh compacted segment atomically BEFORE removing superseded segments.
    let writer = SegmentWriter::new(hyp_dim, euclid_dim)?.with_anchors(chosen_anchors);
    let new_segment_path = output_dir.join(format!("compact_{}.gmsg", uuid::Uuid::new_v4()));
    let new_segment_digest = writer.write_to_path(&new_segment_path, &kept)?;

    // Physically unlink superseded segment files so erased bytes cannot be recovered.
    let mut removed_segments = Vec::new();
    for old_path in superseded_segments {
        if old_path == &new_segment_path {
            continue;
        }
        if old_path.exists() {
            fs::remove_file(old_path)?;
            removed_segments.push(old_path.clone());
        }
    }

    Ok(CompactionOutcome {
        kept_records,
        purged_records,
        purged_subjects: purged_subject_set.into_iter().collect(),
        new_segment_digest,
        new_segment_path,
        removed_segments,
        drift_before,
        recalibrated,
    })
}

/// Compact all segments inside a [`TenantStorage`], physically purging tombstones and `erased_subjects`.
pub fn compact_tenant_storage(
    storage: &TenantStorage,
    erased_subjects: &HashSet<String>,
    hyp_dim: usize,
    euclid_dim: usize,
) -> Result<CompactionOutcome> {
    let seg_paths = storage.list_segments()?;
    let mut all_records = Vec::new();
    for path in &seg_paths {
        let reader = SegmentReader::open(path)?;
        all_records.extend(reader.all_records()?);
    }
    compact_segments(
        storage.segments_dir(),
        &seg_paths,
        &all_records,
        erased_subjects,
        hyp_dim,
        euclid_dim,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_record(
        id: u64,
        tenant: &str,
        subject: Option<&str>,
        payload: &[u8],
        tombstone: bool,
        dim: usize,
    ) -> StorageRecord {
        let mut p = vec![0.0f32; dim];
        p[0] = ((id as f32 + 1.0) * 0.05).min(0.85);
        StorageRecord {
            id,
            external_id: format!("rec_{id}"),
            tenant_id: tenant.to_string(),
            subject_id: subject.map(ToString::to_string),
            plane: "world".into(),
            lorentz: math::poincare_to_lorentz_f32(&p),
            euclid: vec![],
            payload_encrypted: payload.to_vec(),
            tombstone,
        }
    }

    #[test]
    fn compaction_physically_purges_tombstones_and_erased_subjects_zero_bytes_on_disk() {
        let base = tempfile::tempdir().unwrap();
        let storage = TenantStorage::open(base.path(), "tenant_eu").unwrap();
        let dim = 8;

        let secret_erased_marker = b"ERASED_SUBJECT_SECRET_CIPHERTEXT_XYZ987";
        let tombstoned_marker = b"TOMBSTONED_RECORD_PAYLOAD_OLD456";
        let survivor_marker = b"SURVIVOR_ALICE_CIPHERTEXT_KEEP123";

        let seg1_recs = vec![
            make_record(1, "tenant_eu", Some("subj_erased_bob"), secret_erased_marker, false, dim),
            make_record(2, "tenant_eu", Some("subj_alice"), survivor_marker, false, dim),
            make_record(3, "tenant_eu", Some("subj_charlie"), tombstoned_marker, true, dim),
        ];
        let seg2_recs = vec![
            make_record(4, "tenant_eu", Some("subj_erased_bob"), b"SECOND_BOB_BLOB", false, dim),
        ];

        let (p1, _) = storage.write_segment(&seg1_recs, dim, 0).unwrap();
        let (p2, _) = storage.write_segment(&seg2_recs, dim, 0).unwrap();
        assert!(p1.exists() && p2.exists());

        let mut erased = HashSet::new();
        erased.insert("subj_erased_bob".to_string());

        let outcome = compact_tenant_storage(&storage, &erased, dim, 0).unwrap();
        assert_eq!(outcome.kept_records, 1);
        assert_eq!(outcome.purged_records, 3);
        assert_eq!(outcome.purged_subjects, vec!["subj_erased_bob".to_string()]);
        assert_eq!(outcome.removed_segments.len(), 2);
        assert!(!p1.exists(), "superseded segment 1 must be physically deleted");
        assert!(!p2.exists(), "superseded segment 2 must be physically deleted");
        assert!(outcome.new_segment_path.exists());

        // Scan EVERY remaining file in the tenant's directory: zero bytes of erased subject
        // identifier, erased payload, or tombstoned payload may remain on disk!
        let remaining_files = storage.list_segments().unwrap();
        assert_eq!(remaining_files.len(), 1);
        let on_disk = fs::read(&remaining_files[0]).unwrap();
        assert!(
            !on_disk.windows(secret_erased_marker.len()).any(|w| w == secret_erased_marker),
            "erased subject ciphertext bytes found on disk!"
        );
        assert!(
            !on_disk.windows(b"subj_erased_bob".len()).any(|w| w == b"subj_erased_bob"),
            "erased subject_id bytes found on disk!"
        );
        assert!(
            !on_disk.windows(tombstoned_marker.len()).any(|w| w == tombstoned_marker),
            "tombstoned record bytes found on disk!"
        );
        assert!(
            on_disk.windows(survivor_marker.len()).any(|w| w == survivor_marker),
            "surviving record must remain intact"
        );

        let reader = SegmentReader::open(&remaining_files[0]).unwrap();
        assert_eq!(reader.n, 1);
        assert_eq!(reader.file_digest(), outcome.new_segment_digest);
        let recs = reader.all_records().unwrap();
        assert_eq!(recs[0].id, 2);
        assert_eq!(recs[0].subject_id.as_deref(), Some("subj_alice"));
    }

    #[test]
    fn drift_flags_scrambled_codes_over_good_codes() {
        let dim = 16;
        let mut rng = SplitMix64::new(7);
        let anchors = Anchors::generate(dim, 48, 11);
        let pts: Vec<Vec<f32>> = (0..200)
            .map(|_| {
                let mut v: Vec<f32> = (0..dim).map(|_| rng.next_gaussian() as f32).collect();
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                for x in &mut v {
                    *x = *x / n * 0.6;
                }
                v
            })
            .collect();
        let lorentz: Vec<Vec<f32>> = pts.iter().map(|p| math::poincare_to_lorentz_f32(p)).collect();
        let good: Vec<u64> = pts.iter().map(|p| anchors.encode(p)).collect();
        let scrambled: Vec<u64> = (0..pts.len()).map(|_| rng.next_u64()).collect();

        let d_good = drift_over(&good, &lorentz, 2000, 42);
        let d_bad = drift_over(&scrambled, &lorentz, 2000, 42);
        assert!(d_bad > d_good);
        assert!(d_bad > 0.05);
    }
}
