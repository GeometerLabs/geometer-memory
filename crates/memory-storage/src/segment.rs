// Purpose: 64-byte-aligned immutable mmap segment format (`GMSG` v1 with SHA-256 section checksums),
//          `StorageRecord`, `SegmentWriter`, `SegmentReader`, and per-tenant physical isolation `TenantStorage`.
// Architectural layer: crates/memory-storage (pure-Rust storage engine; zero Zig FFI, zero SQL).
// Provenance: Ported from `semantic/storage/crates/geometer-storage/src/segment.rs` on 2026-12-07.
// Modifications: Replaced `xxhash-rust` with `sha2` SHA-256 section integrity checksums; replaced
//                `GSEG` magic with `GMSG` v1; added `StorageRecord` (with `external_id`, `tenant_id`,
//                `subject_id`, `plane`, `payload_encrypted`, `tombstone`) and `KIND_META` section;
//                added `SegmentWriter` with atomic write+fsync and `TenantStorage` enforcing T4
//                zero shared vector segments across tenants.

//! Immutable `GMSG` v1 segment format and T4 per-tenant physical storage directories.
//!
//! Layout:
//! - Fixed 80-byte little-endian header (magic `GMSG`, version `1`, `hyp_dim`, `n`, `euclid_dim`,
//!   `curvature = 1.0`, anchor metadata, manifold type, `section_count`, tenant hash commitment).
//! - Self-describing section directory (`kind: u32`, `offset: u64`, `len: u64`, `sha256: [u8; 32]`).
//! - Aligned section bodies:
//!   - `KIND_BINARY (1)`: 64-bit binary codes (`n * 8` B, 8-byte aligned)
//!   - `KIND_RADIAL (2)`: horospherical depth `ρ` (`n * 4` B, 4-byte aligned)
//!   - `KIND_HNSW (3)`: optional opaque graph bytes (8-byte aligned)
//!   - `KIND_LORENTZ (4)`: 64-byte-aligned packed `(hyp_dim + 1) + euclid_dim` f32 coordinates
//!   - `KIND_TOMBSTONE (5)`: `BitVec<u8, Lsb0>` tombstone bitmap (8-byte aligned)
//!   - `KIND_CALIBRATION (6)`: anchor matrix floats (4-byte aligned)
//!   - `KIND_IDS (8)`: internal `u64` record IDs (8-byte aligned)
//!   - `KIND_META (9)`: offset-indexed variable metadata and encrypted payloads (8-byte aligned)

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use bitvec::prelude::*;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::anchors::{AnchorScheme, Anchors};
use crate::error::{Result, StorageError};
use crate::lorentz::depth_from_poincare;
use crate::math;
use crate::wal::Wal;

/// Segment file magic bytes (`"GMSG"`).
pub const SEGMENT_MAGIC: [u8; 4] = *b"GMSG";

/// Segment on-disk format version.
pub const SEGMENT_FORMAT_VERSION: u32 = 1;

/// Alignment in bytes for Section 4 (Lorentz + Euclid coordinates).
pub const SECTION_ALIGN: usize = 64;

const FIXED_HEADER_LEN: usize = 80;
const DIR_ENTRY_LEN: usize = 4 + 8 + 8 + 32; // kind + offset + len + sha256

const KIND_BINARY: u32 = 1;
const KIND_RADIAL: u32 = 2;
const KIND_HNSW: u32 = 3;
const KIND_LORENTZ: u32 = 4;
const KIND_TOMBSTONE: u32 = 5;
const KIND_CALIBRATION: u32 = 6;
const KIND_IDS: u32 = 8;
const KIND_META: u32 = 9;

const MANIFOLD_PURE_HYPERBOLIC: u8 = 0;
const MANIFOLD_PRODUCT: u8 = 1;

/// Canonical storage record persisted in WAL frames and immutable `GMSG` segments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StorageRecord {
    pub id: u64,
    pub external_id: String,
    pub tenant_id: String,
    pub subject_id: Option<String>,
    pub plane: String,
    pub lorentz: Vec<f32>,
    pub euclid: Vec<f32>,
    pub payload_encrypted: Vec<u8>,
    pub tombstone: bool,
}

/// Section-4 record stride in `f32` elements: `(hyp_dim + 1) + euclid_dim` used,
/// padded so the byte stride is a multiple of 64 bytes.
pub fn record_stride_floats(hyp_dim: usize, euclid_dim: usize) -> usize {
    let used_bytes = (hyp_dim + 1 + euclid_dim) * 4;
    let stride_bytes = used_bytes.div_ceil(SECTION_ALIGN) * SECTION_ALIGN;
    stride_bytes / 4
}

fn checked_record_stride_bytes(hyp_dim: usize, euclid_dim: usize) -> Option<usize> {
    let used_bytes = hyp_dim
        .checked_add(1)?
        .checked_add(euclid_dim)?
        .checked_mul(4)?;
    used_bytes.checked_next_multiple_of(SECTION_ALIGN)
}

/// Lorentz stride in `f32` elements for a pure-hyperbolic segment (`euclid_dim == 0`).
/// E.g., `dim = 64` -> `65` used floats (260 B) padded to `80` floats (320 B).
pub fn lorentz_stride_floats(dim: usize) -> usize {
    record_stride_floats(dim, 0)
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(hasher.finalize().as_slice());
    out
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn read_u32(slice: &[u8], off: &mut usize) -> Result<u32> {
    if *off + 4 > slice.len() {
        return Err(StorageError::Corrupt("truncated u32".into()));
    }
    let v = u32::from_le_bytes(slice[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_u64(slice: &[u8], off: &mut usize) -> Result<u64> {
    if *off + 8 > slice.len() {
        return Err(StorageError::Corrupt("truncated u64".into()));
    }
    let v = u64::from_le_bytes(slice[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(v)
}

fn read_f32(slice: &[u8], off: &mut usize) -> Result<f32> {
    if *off + 4 > slice.len() {
        return Err(StorageError::Corrupt("truncated f32".into()));
    }
    let v = f32::from_le_bytes(slice[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_str(slice: &[u8], off: &mut usize) -> Result<String> {
    let len = read_u32(slice, off)? as usize;
    if *off + len > slice.len() {
        return Err(StorageError::Corrupt("truncated string".into()));
    }
    let s = std::str::from_utf8(&slice[*off..*off + len])
        .map_err(|_| StorageError::Corrupt("invalid UTF-8 string".into()))?
        .to_string();
    *off += len;
    Ok(s)
}

fn read_bytes(slice: &[u8], off: &mut usize) -> Result<Vec<u8>> {
    let len = read_u32(slice, off)? as usize;
    if *off + len > slice.len() {
        return Err(StorageError::Corrupt("truncated byte buffer".into()));
    }
    let v = slice[*off..*off + len].to_vec();
    *off += len;
    Ok(v)
}

/// Deterministic binary encoding of a full [`StorageRecord`] (used by WAL).
pub(crate) fn encode_storage_record(rec: &StorageRecord, out: &mut Vec<u8>) {
    out.extend_from_slice(&rec.id.to_le_bytes());
    push_str(out, &rec.external_id);
    push_str(out, &rec.tenant_id);
    match &rec.subject_id {
        Some(s) => {
            out.push(1);
            push_str(out, s);
        }
        None => out.push(0),
    }
    push_str(out, &rec.plane);
    out.extend_from_slice(&(rec.lorentz.len() as u32).to_le_bytes());
    for &v in &rec.lorentz {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&(rec.euclid.len() as u32).to_le_bytes());
    for &v in &rec.euclid {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&(rec.payload_encrypted.len() as u32).to_le_bytes());
    out.extend_from_slice(&rec.payload_encrypted);
    out.push(u8::from(rec.tombstone));
}

/// Deterministic binary decoding of a full [`StorageRecord`] (used by WAL).
pub(crate) fn decode_storage_record(bytes: &[u8]) -> Result<StorageRecord> {
    let mut off = 0usize;
    let id = read_u64(bytes, &mut off)?;
    let external_id = read_str(bytes, &mut off)?;
    let tenant_id = read_str(bytes, &mut off)?;
    if off >= bytes.len() {
        return Err(StorageError::Corrupt("truncated subject_id tag".into()));
    }
    let has_subject = bytes[off];
    off += 1;
    let subject_id = match has_subject {
        0 => None,
        1 => Some(read_str(bytes, &mut off)?),
        _ => return Err(StorageError::Corrupt("invalid subject_id tag".into())),
    };
    let plane = read_str(bytes, &mut off)?;
    let lorentz_len = read_u32(bytes, &mut off)? as usize;
    let mut lorentz = Vec::with_capacity(lorentz_len);
    for _ in 0..lorentz_len {
        lorentz.push(read_f32(bytes, &mut off)?);
    }
    let euclid_len = read_u32(bytes, &mut off)? as usize;
    let mut euclid = Vec::with_capacity(euclid_len);
    for _ in 0..euclid_len {
        euclid.push(read_f32(bytes, &mut off)?);
    }
    let payload_encrypted = read_bytes(bytes, &mut off)?;
    if off >= bytes.len() {
        return Err(StorageError::Corrupt("truncated tombstone flag".into()));
    }
    let tombstone = match bytes[off] {
        0 => false,
        1 => true,
        _ => return Err(StorageError::Corrupt("invalid tombstone flag".into())),
    };
    off += 1;
    if off != bytes.len() {
        return Err(StorageError::Corrupt("trailing bytes in encoded record".into()));
    }
    Ok(StorageRecord {
        id,
        external_id,
        tenant_id,
        subject_id,
        plane,
        lorentz,
        euclid,
        payload_encrypted,
        tombstone,
    })
}

fn encode_meta_entry(rec: &StorageRecord, out: &mut Vec<u8>) {
    push_str(out, &rec.external_id);
    push_str(out, &rec.tenant_id);
    match &rec.subject_id {
        Some(s) => {
            out.push(1);
            push_str(out, s);
        }
        None => out.push(0),
    }
    push_str(out, &rec.plane);
    out.extend_from_slice(&(rec.payload_encrypted.len() as u32).to_le_bytes());
    out.extend_from_slice(&rec.payload_encrypted);
}

struct MetaFields {
    external_id: String,
    tenant_id: String,
    subject_id: Option<String>,
    plane: String,
    payload_encrypted: Vec<u8>,
}

fn decode_meta_entry(bytes: &[u8]) -> Result<MetaFields> {
    let mut off = 0usize;
    let external_id = read_str(bytes, &mut off)?;
    let tenant_id = read_str(bytes, &mut off)?;
    if off >= bytes.len() {
        return Err(StorageError::Corrupt("truncated meta subject_id tag".into()));
    }
    let subject_id = match bytes[off] {
        0 => {
            off += 1;
            None
        }
        1 => {
            off += 1;
            Some(read_str(bytes, &mut off)?)
        }
        _ => return Err(StorageError::Corrupt("invalid meta subject_id tag".into())),
    };
    let plane = read_str(bytes, &mut off)?;
    let payload_encrypted = read_bytes(bytes, &mut off)?;
    if off != bytes.len() {
        return Err(StorageError::Corrupt("trailing bytes in meta entry".into()));
    }
    Ok(MetaFields {
        external_id,
        tenant_id,
        subject_id,
        plane,
        payload_encrypted,
    })
}

struct SectionPlan {
    kind: u32,
    bytes: Vec<u8>,
    align: usize,
}

/// Builder / serializer for immutable `GMSG` v1 segments.
pub struct SegmentWriter {
    hyp_dim: usize,
    euclid_dim: usize,
    anchors: Anchors,
    tenant_id: Option<String>,
    hnsw: Option<Vec<u8>>,
}

impl SegmentWriter {
    /// Create a new writer for `ℍ^hyp_dim × ℝ^euclid_dim` at `c = 1.0` with default seeded anchors.
    pub fn new(hyp_dim: usize, euclid_dim: usize) -> Result<Self> {
        if hyp_dim == 0 {
            return Err(StorageError::InvalidArgument(
                "SegmentWriter requires hyp_dim > 0".into(),
            ));
        }
        let anchors = Anchors::generate(hyp_dim, 64, 0x6765_6F6D_6574_6572);
        Ok(Self {
            hyp_dim,
            euclid_dim,
            anchors,
            tenant_id: None,
            hnsw: None,
        })
    }

    /// Override the calibration anchors used to binarize records.
    pub fn with_anchors(mut self, anchors: Anchors) -> Self {
        self.anchors = anchors;
        self
    }

    /// Pin this writer to a single `tenant_id` (enforcing T4 isolation on write).
    pub fn with_tenant_id(mut self, tenant_id: impl Into<String>) -> Self {
        self.tenant_id = Some(tenant_id.into());
        self
    }

    /// Attach opaque Section-3 (HNSW/RLNG) bytes.
    pub fn with_hnsw(mut self, bytes: Vec<u8>) -> Self {
        self.hnsw = Some(bytes);
        self
    }

    /// Serialize `records` into a complete `GMSG` v1 segment byte image.
    pub fn build_bytes(&self, records: &[StorageRecord]) -> Result<Vec<u8>> {
        let n = records.len();
        let stride = record_stride_floats(self.hyp_dim, self.euclid_dim);

        let mut sec_binary = Vec::with_capacity(n * 8);
        let mut sec_radial = Vec::with_capacity(n * 4);
        let mut sec_ids = Vec::with_capacity(n * 8);
        let mut sec_lorentz = Vec::with_capacity(n * stride * 4);
        let mut tombstones: BitVec<u8, Lsb0> = BitVec::with_capacity(n);

        let mut meta_blobs: Vec<Vec<u8>> = Vec::with_capacity(n);
        let mut pinned_tenant: Option<&str> = self.tenant_id.as_deref();

        for rec in records {
            if rec.lorentz.len() != self.hyp_dim + 1 {
                return Err(StorageError::Dimension {
                    expected: self.hyp_dim + 1,
                    got: rec.lorentz.len(),
                });
            }
            if rec.euclid.len() != self.euclid_dim {
                return Err(StorageError::Dimension {
                    expected: self.euclid_dim,
                    got: rec.euclid.len(),
                });
            }
            match pinned_tenant {
                Some(t) if t != rec.tenant_id => {
                    return Err(StorageError::TenantIsolation(format!(
                        "attempted to mix tenant '{}' into segment for tenant '{}'",
                        rec.tenant_id, t
                    )));
                }
                None => pinned_tenant = Some(&rec.tenant_id),
                _ => {}
            }

            let poincare = math::lorentz_to_poincare_f32(&rec.lorentz);
            let depth = depth_from_poincare(&poincare);
            let code = self.anchors.encode_product(&poincare, &rec.euclid);

            sec_binary.extend_from_slice(&code.to_le_bytes());
            sec_radial.extend_from_slice(&depth.to_le_bytes());
            sec_ids.extend_from_slice(&rec.id.to_le_bytes());
            tombstones.push(rec.tombstone);

            // Section 4: (hyp_dim+1) lorentz floats + euclid_dim floats + zero pad to 64B stride.
            for &v in &rec.lorentz {
                sec_lorentz.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &rec.euclid {
                sec_lorentz.extend_from_slice(&v.to_le_bytes());
            }
            let used_floats = self.hyp_dim + 1 + self.euclid_dim;
            for _ in used_floats..stride {
                sec_lorentz.extend_from_slice(&0f32.to_le_bytes());
            }

            let mut entry = Vec::new();
            encode_meta_entry(rec, &mut entry);
            meta_blobs.push(entry);
        }

        // Build KIND_META: n:u32 | [offset:u64, len:u32]*n | concatenated blobs.
        let meta_table_bytes = 4 + n * 12;
        let total_meta_blob: usize = meta_blobs.iter().map(Vec::len).sum();
        let mut sec_meta = Vec::with_capacity(meta_table_bytes + total_meta_blob);
        sec_meta.extend_from_slice(&(n as u32).to_le_bytes());
        let mut blob_cursor = meta_table_bytes as u64;
        for blob in &meta_blobs {
            sec_meta.extend_from_slice(&blob_cursor.to_le_bytes());
            sec_meta.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            blob_cursor += blob.len() as u64;
        }
        for blob in &meta_blobs {
            sec_meta.extend_from_slice(blob);
        }

        let sec_tomb = tombstones.into_vec();
        let mut sec_calib = Vec::with_capacity(self.anchors.data.len() * 4);
        for &v in &self.anchors.data {
            sec_calib.extend_from_slice(&v.to_le_bytes());
        }

        let mut plans = vec![
            SectionPlan {
                kind: KIND_BINARY,
                bytes: sec_binary,
                align: 8,
            },
            SectionPlan {
                kind: KIND_RADIAL,
                bytes: sec_radial,
                align: 4,
            },
            SectionPlan {
                kind: KIND_IDS,
                bytes: sec_ids,
                align: 8,
            },
            SectionPlan {
                kind: KIND_LORENTZ,
                bytes: sec_lorentz,
                align: SECTION_ALIGN,
            },
            SectionPlan {
                kind: KIND_TOMBSTONE,
                bytes: sec_tomb,
                align: 8,
            },
            SectionPlan {
                kind: KIND_CALIBRATION,
                bytes: sec_calib,
                align: 4,
            },
            SectionPlan {
                kind: KIND_META,
                bytes: sec_meta,
                align: 8,
            },
        ];
        if let Some(hnsw) = &self.hnsw {
            plans.push(SectionPlan {
                kind: KIND_HNSW,
                bytes: hnsw.clone(),
                align: 8,
            });
        }

        let header_len = FIXED_HEADER_LEN + plans.len() * DIR_ENTRY_LEN;
        let mut offsets = Vec::with_capacity(plans.len());
        let mut cursor = header_len;
        for p in &plans {
            let aligned = cursor.div_ceil(p.align) * p.align;
            offsets.push(aligned);
            cursor = aligned + p.bytes.len();
        }
        let total = cursor;

        let mut out = vec![0u8; total];
        let mut h = Vec::with_capacity(header_len);
        h.extend_from_slice(&SEGMENT_MAGIC);
        h.extend_from_slice(&SEGMENT_FORMAT_VERSION.to_le_bytes());
        h.extend_from_slice(&(self.hyp_dim as u32).to_le_bytes());
        h.extend_from_slice(&(n as u32).to_le_bytes());
        h.extend_from_slice(&(self.euclid_dim as u32).to_le_bytes());
        h.extend_from_slice(&1.0f32.to_le_bytes()); // exact c = 1.0
        h.extend_from_slice(&(self.anchors.n_anchors as u32).to_le_bytes());
        h.extend_from_slice(&self.anchors.seed.to_le_bytes());
        let manifold_type = if self.euclid_dim > 0 {
            MANIFOLD_PRODUCT
        } else {
            MANIFOLD_PURE_HYPERBOLIC
        };
        h.push(manifold_type);
        h.push(self.anchors.scheme.to_u8());
        h.extend_from_slice(&(self.anchors.n_hyp_bits as u16).to_le_bytes());
        h.extend_from_slice(&(plans.len() as u32).to_le_bytes());
        let tenant_hash = match pinned_tenant {
            Some(t) => sha256_bytes(t.as_bytes()),
            None => [0u8; 32],
        };
        h.extend_from_slice(&tenant_hash);
        h.extend_from_slice(&[0u8; 4]);
        debug_assert_eq!(h.len(), FIXED_HEADER_LEN);

        for (p, &off) in plans.iter().zip(&offsets) {
            h.extend_from_slice(&p.kind.to_le_bytes());
            h.extend_from_slice(&(off as u64).to_le_bytes());
            h.extend_from_slice(&(p.bytes.len() as u64).to_le_bytes());
            h.extend_from_slice(&sha256_bytes(&p.bytes));
        }
        debug_assert_eq!(h.len(), header_len);
        out[..header_len].copy_from_slice(&h);

        for (p, &off) in plans.iter().zip(&offsets) {
            out[off..off + p.bytes.len()].copy_from_slice(&p.bytes);
        }
        Ok(out)
    }

    /// Atomically write a segment to `path` (temp sibling + `sync_all` + `rename`) and return
    /// the SHA-256 digest of the complete segment image.
    pub fn write_to_path(&self, path: impl AsRef<Path>, records: &[StorageRecord]) -> Result<[u8; 32]> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let bytes = self.build_bytes(records)?;
        let digest = sha256_bytes(&bytes);

        let tmp_name = format!(
            ".{}.{}.tmp",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("segment"),
            uuid::Uuid::new_v4()
        );
        let tmp_path = path.with_file_name(tmp_name);
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(digest)
    }
}

struct DirEntry {
    offset: usize,
    len: usize,
}

/// Read-only view over an mmap'd `GMSG` v1 segment with SHA-256-verified sections.
pub struct SegmentReader {
    _mmap: Mmap,
    ptr: *const u8,
    len: usize,
    pub dim: usize,
    pub euclid_dim: usize,
    pub n: usize,
    pub curvature: f32,
    pub tenant_id_hash: [u8; 32],
    file_digest: [u8; 32],
    anchors: Anchors,
    dirs: HashMap<u32, DirEntry>,
    lorentz_stride_bytes: usize,
}

impl SegmentReader {
    /// Memory-map and validate a `GMSG` v1 segment file, verifying every section's SHA-256 checksum.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: `GMSG` segments are immutable once atomically renamed into place.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_mmap(mmap)
    }

    fn from_mmap(mmap: Mmap) -> Result<Self> {
        let b = &mmap[..];
        let corrupt = |m: &str| StorageError::Corrupt(m.to_string());
        if b.len() < FIXED_HEADER_LEN {
            return Err(corrupt("segment shorter than fixed header"));
        }
        if b[0..4] != SEGMENT_MAGIC {
            return Err(corrupt("bad segment magic (expected GMSG)"));
        }
        let rd_u32 = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let rd_u64 = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let rd_f32 = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());

        if rd_u32(4) != SEGMENT_FORMAT_VERSION {
            return Err(corrupt("unsupported segment format version"));
        }
        let dim = rd_u32(8) as usize;
        let n = rd_u32(12) as usize;
        let euclid_dim = rd_u32(16) as usize;
        let curvature = rd_f32(20);
        if dim == 0 || (curvature - 1.0).abs() > f32::EPSILON {
            return Err(corrupt("segment violates hyp_dim > 0 or c = 1.0"));
        }
        let n_anchors = rd_u32(24) as usize;
        let anchor_seed = rd_u64(28);
        let manifold_type = b[36];
        let bit_scheme = AnchorScheme::from_u8(b[37])
            .ok_or_else(|| corrupt("unknown anchor bit_scheme"))?;
        let n_hyp_bits = u16::from_le_bytes(b[38..40].try_into().unwrap()) as usize;
        let section_count = rd_u32(40) as usize;
        let tenant_id_hash: [u8; 32] = b[44..76].try_into().unwrap();

        match manifold_type {
            MANIFOLD_PURE_HYPERBOLIC => {
                if euclid_dim != 0 {
                    return Err(corrupt(
                        "manifold_type=PureHyperbolic but euclid_dim != 0",
                    ));
                }
            }
            MANIFOLD_PRODUCT => {
                if euclid_dim == 0 {
                    return Err(corrupt("manifold_type=Product but euclid_dim == 0"));
                }
            }
            other => return Err(corrupt(&format!("unknown manifold_type {other}"))),
        }

        let dir_end = FIXED_HEADER_LEN
            .checked_add(section_count.checked_mul(DIR_ENTRY_LEN).ok_or_else(|| corrupt("dir overflow"))?)
            .ok_or_else(|| corrupt("dir end overflow"))?;
        if dir_end > b.len() {
            return Err(corrupt("truncated section directory"));
        }

        let mut dirs = HashMap::with_capacity(section_count);
        let mut off = FIXED_HEADER_LEN;
        for _ in 0..section_count {
            let kind = rd_u32(off);
            let s_off = usize::try_from(rd_u64(off + 4))
                .map_err(|_| corrupt("section offset exceeds usize"))?;
            let s_len = usize::try_from(rd_u64(off + 12))
                .map_err(|_| corrupt("section length exceeds usize"))?;
            let expected_sha: [u8; 32] = b[off + 20..off + 52].try_into().unwrap();
            off += DIR_ENTRY_LEN;

            let end = s_off
                .checked_add(s_len)
                .ok_or_else(|| corrupt("section bounds overflow"))?;
            if end > b.len() {
                return Err(corrupt("section out of bounds"));
            }
            if sha256_bytes(&b[s_off..end]) != expected_sha {
                return Err(corrupt(&format!(
                    "SHA-256 section checksum mismatch for section kind {kind}"
                )));
            }
            if dirs
                .insert(kind, DirEntry { offset: s_off, len: s_len })
                .is_some()
            {
                return Err(corrupt(&format!("duplicate section kind {kind}")));
            }
        }

        for req in [
            KIND_BINARY,
            KIND_RADIAL,
            KIND_IDS,
            KIND_LORENTZ,
            KIND_TOMBSTONE,
            KIND_CALIBRATION,
            KIND_META,
        ] {
            if !dirs.contains_key(&req) {
                return Err(corrupt(&format!("missing required section kind {req}")));
            }
        }

        let stride_bytes = checked_record_stride_bytes(dim, euclid_dim)
            .ok_or_else(|| corrupt("lorentz record stride overflow"))?;
        let expected_lorentz_len = n
            .checked_mul(stride_bytes)
            .ok_or_else(|| corrupt("lorentz section length overflow"))?;
        let expected_u64_len = n
            .checked_mul(8)
            .ok_or_else(|| corrupt("u64 section length overflow"))?;
        let expected_f32_len = n
            .checked_mul(4)
            .ok_or_else(|| corrupt("f32 section length overflow"))?;

        let lor_sec = &dirs[&KIND_LORENTZ];
        if lor_sec.offset % SECTION_ALIGN != 0 {
            return Err(corrupt("Section 4 (Lorentz) is not 64-byte aligned"));
        }
        if lor_sec.len != expected_lorentz_len {
            return Err(corrupt("Section 4 (Lorentz) length mismatch"));
        }
        if dirs[&KIND_BINARY].len != expected_u64_len
            || dirs[&KIND_RADIAL].len != expected_f32_len
            || dirs[&KIND_IDS].len != expected_u64_len
        {
            return Err(corrupt("per-record fixed section length mismatch"));
        }

        let calib = &dirs[&KIND_CALIBRATION];
        if calib.len % 4 != 0 {
            return Err(corrupt("calibration section length not multiple of 4"));
        }
        let calib_n_floats = calib.len / 4;
        let mut anchor_data = Vec::with_capacity(calib_n_floats);
        for i in 0..calib_n_floats {
            anchor_data.push(rd_f32(calib.offset + i * 4));
        }
        let anchor_width = match bit_scheme {
            AnchorScheme::HyperbolicOnly | AnchorScheme::ProductJoint => {
                if n_anchors > 0 {
                    calib_n_floats / n_anchors
                } else {
                    0
                }
            }
            AnchorScheme::ProductSplit => dim,
        };
        let anchors = Anchors::from_parts(
            anchor_width,
            n_anchors,
            anchor_seed,
            anchor_data,
            bit_scheme,
            n_hyp_bits,
            euclid_dim,
        );

        let file_digest = sha256_bytes(b);
        let ptr = mmap.as_ptr();
        let len = mmap.len();
        Ok(Self {
            _mmap: mmap,
            ptr,
            len,
            dim,
            euclid_dim,
            n,
            curvature,
            tenant_id_hash,
            file_digest,
            anchors,
            dirs,
            lorentz_stride_bytes: stride_bytes,
        })
    }

    fn section(&self, kind: u32) -> &DirEntry {
        self.dirs
            .get(&kind)
            .expect("required section validated in open()")
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr` and `len` originate from `_mmap`, which stays pinned for `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// SHA-256 digest of the entire segment file image.
    pub fn file_digest(&self) -> [u8; 32] {
        self.file_digest
    }

    /// Total segment byte length.
    pub fn byte_len(&self) -> usize {
        self.len
    }

    /// Binary code of local vector `i`.
    pub fn code(&self, i: usize) -> u64 {
        assert!(i < self.n);
        let o = self.section(KIND_BINARY).offset + i * 8;
        u64::from_le_bytes(self.bytes()[o..o + 8].try_into().unwrap())
    }

    /// Byte offset of local vector `i`'s binary code within the file (prefetch hint).
    pub fn code_offset(&self, i: usize) -> usize {
        assert!(i < self.n);
        self.section(KIND_BINARY).offset + i * 8
    }

    /// Raw pointer at byte `offset` within the mmap (prefetch hint only).
    ///
    /// Panics if `offset > self.len` so safe callers can never trigger out-of-bounds pointer UB.
    pub fn raw_ptr_at(&self, offset: usize) -> *const u8 {
        assert!(
            offset <= self.len,
            "segment raw_ptr_at offset {offset} exceeds length {}",
            self.len
        );
        // SAFETY: `offset <= self.len` is verified at runtime above, so `ptr.add(offset)` stays
        // within (or one-past-the-end of) the mapped allocation owned by `self._mmap`.
        unsafe { self.ptr.add(offset) }
    }

    /// Horospherical depth `ρ` of local vector `i`.
    pub fn depth(&self, i: usize) -> f32 {
        assert!(i < self.n);
        let o = self.section(KIND_RADIAL).offset + i * 4;
        f32::from_le_bytes(self.bytes()[o..o + 4].try_into().unwrap())
    }

    /// Internal `u64` record ID of local vector `i`.
    pub fn id(&self, i: usize) -> u64 {
        assert!(i < self.n);
        let o = self.section(KIND_IDS).offset + i * 8;
        u64::from_le_bytes(self.bytes()[o..o + 8].try_into().unwrap())
    }

    /// Byte offset of Section-4 record `i` (always a multiple of 64 bytes).
    pub fn lorentz_record_offset(&self, i: usize) -> usize {
        assert!(i < self.n);
        self.section(KIND_LORENTZ).offset + i * self.lorentz_stride_bytes
    }

    /// `(dim + 1)` Lorentz coordinates of local vector `i`.
    pub fn lorentz(&self, i: usize) -> Vec<f32> {
        let base = self.lorentz_record_offset(i);
        let b = self.bytes();
        (0..self.dim + 1)
            .map(|k| f32::from_le_bytes(b[base + k * 4..base + k * 4 + 4].try_into().unwrap()))
            .collect()
    }

    /// `euclid_dim` Euclidean coordinates of local vector `i` (empty when `euclid_dim == 0`).
    pub fn euclid(&self, i: usize) -> Vec<f32> {
        if self.euclid_dim == 0 {
            return Vec::new();
        }
        let base = self.lorentz_record_offset(i) + (self.dim + 1) * 4;
        let b = self.bytes();
        (0..self.euclid_dim)
            .map(|k| f32::from_le_bytes(b[base + k * 4..base + k * 4 + 4].try_into().unwrap()))
            .collect()
    }

    /// True if local vector `i` is marked tombstoned in this segment.
    pub fn is_tombstoned(&self, i: usize) -> bool {
        assert!(i < self.n);
        let tomb = self.section(KIND_TOMBSTONE);
        let byte = i / 8;
        if byte >= tomb.len {
            return false;
        }
        let bits = self.bytes()[tomb.offset + byte];
        (bits >> (i % 8)) & 1 == 1
    }

    /// Number of tombstoned records in this segment.
    pub fn tombstone_count(&self) -> usize {
        (0..self.n).filter(|&i| self.is_tombstoned(i)).count()
    }

    /// Fraction of tombstoned records (`0.0` when empty).
    pub fn tombstone_fraction(&self) -> f32 {
        if self.n == 0 {
            0.0
        } else {
            self.tombstone_count() as f32 / self.n as f32
        }
    }

    /// Reconstruct the complete [`StorageRecord`] for local index `i`.
    pub fn record(&self, i: usize) -> Result<StorageRecord> {
        if i >= self.n {
            return Err(StorageError::InvalidArgument(format!(
                "record index {i} out of bounds (n={})",
                self.n
            )));
        }
        let meta = self.section(KIND_META);
        let sec = &self.bytes()[meta.offset..meta.offset + meta.len];
        let table_off = 4 + i * 12;
        if table_off + 12 > sec.len() {
            return Err(StorageError::Corrupt("truncated KIND_META table".into()));
        }
        let blob_off = u64::from_le_bytes(sec[table_off..table_off + 8].try_into().unwrap()) as usize;
        let blob_len = u32::from_le_bytes(sec[table_off + 8..table_off + 12].try_into().unwrap()) as usize;
        let blob_end = blob_off
            .checked_add(blob_len)
            .ok_or_else(|| StorageError::Corrupt("KIND_META blob overflow".into()))?;
        if blob_end > sec.len() {
            return Err(StorageError::Corrupt("KIND_META blob out of bounds".into()));
        }
        let fields = decode_meta_entry(&sec[blob_off..blob_end])?;
        Ok(StorageRecord {
            id: self.id(i),
            external_id: fields.external_id,
            tenant_id: fields.tenant_id,
            subject_id: fields.subject_id,
            plane: fields.plane,
            lorentz: self.lorentz(i),
            euclid: self.euclid(i),
            payload_encrypted: fields.payload_encrypted,
            tombstone: self.is_tombstoned(i),
        })
    }

    /// Materialize all records stored in this segment.
    pub fn all_records(&self) -> Result<Vec<StorageRecord>> {
        (0..self.n).map(|i| self.record(i)).collect()
    }

    /// Borrow the segment's calibration anchors.
    pub fn anchors(&self) -> &Anchors {
        &self.anchors
    }

    /// Raw opaque Section-3 (HNSW/RLNG) bytes if present.
    pub fn hnsw(&self) -> Option<&[u8]> {
        self.dirs
            .get(&KIND_HNSW)
            .map(|d| &self.bytes()[d.offset..d.offset + d.len])
    }
}

// SAFETY: `SegmentReader` is strictly read-only over an immutable `Mmap` with no interior mutability.
unsafe impl Send for SegmentReader {}
// SAFETY: concurrent shared reads over immutable `Mmap` bytes are sound.
unsafe impl Sync for SegmentReader {}

/// Validate a `tenant_id` for safe per-tenant physical directory isolation (T4).
pub fn validate_tenant_id(tenant_id: &str) -> Result<()> {
    if tenant_id.is_empty() || tenant_id.len() > 128 {
        return Err(StorageError::TenantIsolation(format!(
            "tenant_id must be 1..=128 bytes, got {}",
            tenant_id.len()
        )));
    }
    if tenant_id == "." || tenant_id == ".." || tenant_id.contains("..") {
        return Err(StorageError::TenantIsolation(format!(
            "invalid path-traversal tenant_id: {tenant_id:?}"
        )));
    }
    if !tenant_id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(StorageError::TenantIsolation(format!(
            "tenant_id contains disallowed characters: {tenant_id:?}"
        )));
    }
    Ok(())
}

/// Per-tenant physical storage directory helper enforcing T4 isolation:
/// **zero shared vector segments or WAL files across tenants**.
///
/// Physical layout:
/// `<base_dir>/tenants/<tenant_id>/segments/*.gmsg`
/// `<base_dir>/tenants/<tenant_id>/wal/events.wal`
#[derive(Debug, Clone)]
pub struct TenantStorage {
    tenant_id: String,
    root_dir: PathBuf,
    segments_dir: PathBuf,
    wal_dir: PathBuf,
}

impl TenantStorage {
    /// Open or initialize an isolated physical storage directory for `tenant_id` under `base_dir`.
    pub fn open(base_dir: impl AsRef<Path>, tenant_id: &str) -> Result<Self> {
        validate_tenant_id(tenant_id)?;
        let root_dir = base_dir.as_ref().join("tenants").join(tenant_id);
        let segments_dir = root_dir.join("segments");
        let wal_dir = root_dir.join("wal");
        fs::create_dir_all(&segments_dir)?;
        fs::create_dir_all(&wal_dir)?;
        Ok(Self {
            tenant_id: tenant_id.to_string(),
            root_dir,
            segments_dir,
            wal_dir,
        })
    }

    pub fn tenant_id(&self) -> &str {
        &self.tenant_id
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn segments_dir(&self) -> &Path {
        &self.segments_dir
    }

    pub fn wal_path(&self) -> PathBuf {
        self.wal_dir.join("events.wal")
    }

    /// Open this tenant's isolated WAL file.
    pub fn open_wal(&self, hyp_dim: usize, euclid_dim: usize) -> Result<Wal> {
        Wal::open(self.wal_path(), hyp_dim, euclid_dim)
    }

    /// Write a new immutable segment strictly inside this tenant's physical directory.
    /// Rejects any record whose `tenant_id != self.tenant_id`.
    pub fn write_segment(
        &self,
        records: &[StorageRecord],
        hyp_dim: usize,
        euclid_dim: usize,
    ) -> Result<(PathBuf, [u8; 32])> {
        for rec in records {
            if rec.tenant_id != self.tenant_id {
                return Err(StorageError::TenantIsolation(format!(
                    "record tenant '{}' refused by TenantStorage('{}')",
                    rec.tenant_id, self.tenant_id
                )));
            }
        }
        let writer = SegmentWriter::new(hyp_dim, euclid_dim)?.with_tenant_id(&self.tenant_id);
        let seg_name = format!("seg_{}.gmsg", uuid::Uuid::new_v4());
        let seg_path = self.segments_dir.join(seg_name);
        let digest = writer.write_to_path(&seg_path, records)?;
        Ok((seg_path, digest))
    }

    /// List all `.gmsg` segment files belonging exclusively to this tenant, sorted by name.
    pub fn list_segments(&self) -> Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        for entry in fs::read_dir(&self.segments_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("gmsg") {
                out.push(path);
            }
        }
        out.sort();
        Ok(out)
    }

    /// Open every `.gmsg` segment belonging to this tenant and verify its tenant commitment.
    pub fn open_segments(&self) -> Result<Vec<SegmentReader>> {
        let expected_hash = sha256_bytes(self.tenant_id.as_bytes());
        let mut readers = Vec::new();
        for path in self.list_segments()? {
            let reader = SegmentReader::open(&path)?;
            if reader.n > 0 && reader.tenant_id_hash != expected_hash {
                return Err(StorageError::TenantIsolation(format!(
                    "segment {:?} tenant hash mismatch for tenant '{}'",
                    path, self.tenant_id
                )));
            }
            readers.push(reader);
        }
        Ok(readers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(id: u64, tenant: &str, subject: Option<&str>, dim: usize) -> StorageRecord {
        let mut p = vec![0.0f32; dim];
        p[0] = 0.05 * (id as f32 + 1.0);
        let lorentz = math::poincare_to_lorentz_f32(&p);
        StorageRecord {
            id,
            external_id: format!("ext_{id}"),
            tenant_id: tenant.to_string(),
            subject_id: subject.map(ToString::to_string),
            plane: "world".to_string(),
            lorentz,
            euclid: vec![],
            payload_encrypted: format!("cipher_blob_{id}").into_bytes(),
            tombstone: false,
        }
    }

    #[test]
    fn stride_is_64_byte_aligned_and_320_bytes_for_dim_64() {
        assert_eq!(lorentz_stride_floats(64), 80);
        assert_eq!(lorentz_stride_floats(64) * 4, 320);
        for dim in [1usize, 7, 16, 31, 63, 64, 100, 127] {
            let sb = lorentz_stride_floats(dim) * 4;
            assert_eq!(sb % 64, 0);
            assert!(sb >= (dim + 1) * 4);
        }
        assert_eq!(record_stride_floats(11, 5) * 4 % 64, 0);
    }

    #[test]
    fn segment_mmap_roundtrip_and_sha256_corruption_detection() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s1.gmsg");
        let dim = 8;
        let mut recs = vec![
            sample_record(1, "tenant_a", Some("alice"), dim),
            sample_record(2, "tenant_a", Some("bob"), dim),
            sample_record(3, "tenant_a", None, dim),
        ];
        recs[1].tombstone = true;

        let writer = SegmentWriter::new(dim, 0)
            .unwrap()
            .with_tenant_id("tenant_a")
            .with_hnsw(vec![1, 2, 3, 4]);
        let digest = writer.write_to_path(&path, &recs).unwrap();

        let reader = SegmentReader::open(&path).unwrap();
        assert_eq!(reader.n, 3);
        assert_eq!(reader.dim, dim);
        assert_eq!(reader.euclid_dim, 0);
        assert_eq!(reader.file_digest(), digest);
        assert_eq!(reader.hnsw(), Some(&[1u8, 2, 3, 4][..]));
        assert!(!reader.is_tombstoned(0));
        assert!(reader.is_tombstoned(1));
        assert!(!reader.is_tombstoned(2));

        // Every Lorentz record offset is 64-byte aligned.
        for i in 0..reader.n {
            assert_eq!(reader.lorentz_record_offset(i) % 64, 0);
        }

        let loaded = reader.all_records().unwrap();
        assert_eq!(loaded, recs);

        // Flip a byte in the file body -> SHA-256 checksum MUST catch corruption.
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0x01;
        let bad_path = dir.path().join("bad.gmsg");
        fs::write(&bad_path, &raw).unwrap();
        assert!(matches!(
            SegmentReader::open(&bad_path),
            Err(StorageError::Corrupt(_))
        ));
    }

    #[test]
    fn per_tenant_physical_directory_isolation_t4() {
        let base = tempfile::tempdir().unwrap();
        let ta = TenantStorage::open(base.path(), "tenant_alpha").unwrap();
        let tb = TenantStorage::open(base.path(), "tenant_beta").unwrap();

        assert_ne!(ta.root_dir(), tb.root_dir());
        assert_ne!(ta.segments_dir(), tb.segments_dir());
        assert_ne!(ta.wal_path(), tb.wal_path());

        let ra = vec![sample_record(1, "tenant_alpha", Some("u1"), 4)];
        let rb = vec![sample_record(2, "tenant_beta", Some("u2"), 4)];

        let (pa, _) = ta.write_segment(&ra, 4, 0).unwrap();
        let (pb, _) = tb.write_segment(&rb, 4, 0).unwrap();
        assert!(pa.starts_with(ta.segments_dir()));
        assert!(pb.starts_with(tb.segments_dir()));

        // Cross-tenant write MUST be refused!
        assert!(matches!(
            ta.write_segment(&rb, 4, 0),
            Err(StorageError::TenantIsolation(_))
        ));

        // Path traversal tenant IDs MUST be refused!
        assert!(matches!(
            TenantStorage::open(base.path(), "../escape"),
            Err(StorageError::TenantIsolation(_))
        ));
        assert!(matches!(
            TenantStorage::open(base.path(), "a/b"),
            Err(StorageError::TenantIsolation(_))
        ));

        assert_eq!(ta.open_segments().unwrap().len(), 1);
        assert_eq!(tb.open_segments().unwrap().len(), 1);
    }
}
