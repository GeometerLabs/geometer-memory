// Purpose: Append-only crash-recoverable write-ahead log (`GMWL` v1, CRC32-framed, torn-tail truncation).
// Architectural layer: crates/memory-storage (pure-Rust storage engine).
// Provenance: Ported from `semantic/storage/crates/geometer-storage/src/wal.rs` on 2026-12-07.
// Modifications: Replaced `GWAL` v3 fixed-size records with `GMWL` v1 length-prefixed CRC32-checked
//                frames supporting variable-length `StorageRecord`, `Delete(u64)`, and
//                `PurgeSubject(String)` entries while preserving torn-tail auto-truncation on open.

//! Write-ahead log (`GMWL` v1) with CRC32-protected frames and automatic torn-tail truncation.
//!
//! File layout:
//! - Header (16 bytes): `magic("GMWL") | version(1:u32) | hyp_dim:u32 | euclid_dim:u32`.
//! - Sequence of variable-length frames:
//!   `body_len:u32 | body:[u8; body_len] | crc32:u32`, where `crc32` covers `body_len || body`.
//! - `body[0]` is the entry kind: `0 = Insert(StorageRecord)`, `1 = Delete(u64)`,
//!   `2 = PurgeSubject(String)`.
//!
//! On open, any torn or CRC-failing tail from a mid-write crash is physically truncated back to
//! the intact prefix so subsequent appends never misframe the log.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::{Result, StorageError};
use crate::segment::{decode_storage_record, encode_storage_record, StorageRecord};

/// WAL file magic bytes (`"GMWL"`).
pub const WAL_MAGIC: [u8; 4] = *b"GMWL";

/// WAL format version.
pub const WAL_VERSION: u32 = 1;

const HEADER_LEN: u64 = 16; // magic(4) + version(4) + hyp_dim(4) + euclid_dim(4)

const KIND_INSERT: u8 = 0;
const KIND_DELETE: u8 = 1;
const KIND_PURGE_SUBJECT: u8 = 2;

/// Monotonic log sequence number (one per appended entry).
pub type Lsn = u64;

/// A durable write-ahead log entry.
#[derive(Debug, Clone, PartialEq)]
pub enum WalEntry {
    Insert(StorageRecord),
    Delete(u64),
    PurgeSubject(String),
}

/// Append-only CRC32-framed write-ahead log over a single file.
pub struct Wal {
    path: PathBuf,
    file: File,
    dim: usize,
    euclid_dim: usize,
    next_lsn: Lsn,
}

impl Wal {
    /// Open (or create) a `GMWL` v1 WAL for `(dim, euclid_dim)`.
    /// Validates the header and physically truncates any torn/corrupt tail on open.
    pub fn open(path: impl AsRef<Path>, dim: usize, euclid_dim: usize) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let existed = path.exists();
        let mut file = OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(&path)?;

        let file_len = file.metadata()?.len();
        if existed && file_len >= HEADER_LEN {
            let mut hdr = [0u8; HEADER_LEN as usize];
            {
                let mut r = File::open(&path)?;
                r.read_exact(&mut hdr)?;
            }
            if hdr[0..4] != WAL_MAGIC {
                return Err(StorageError::Corrupt("bad WAL magic (expected GMWL)".into()));
            }
            let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
            let file_dim = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
            let file_euclid_dim = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
            if version != WAL_VERSION {
                return Err(StorageError::Corrupt(format!(
                    "unsupported WAL version {version}"
                )));
            }
            if file_dim != dim || file_euclid_dim != euclid_dim {
                return Err(StorageError::Dimension {
                    expected: file_dim,
                    got: dim,
                });
            }

            let (next_lsn, intact_len) = scan_intact_prefix(&path, file_len)?;
            if file_len != intact_len {
                file.set_len(intact_len)?;
                file.sync_all()?;
            }
            return Ok(Self {
                path,
                file,
                dim,
                euclid_dim,
                next_lsn,
            });
        }

        // Fresh (or partially-created < HEADER_LEN) file: truncate and write clean header.
        file.set_len(0)?;
        let mut hdr = Vec::with_capacity(HEADER_LEN as usize);
        hdr.extend_from_slice(&WAL_MAGIC);
        hdr.extend_from_slice(&WAL_VERSION.to_le_bytes());
        hdr.extend_from_slice(&(dim as u32).to_le_bytes());
        hdr.extend_from_slice(&(euclid_dim as u32).to_le_bytes());
        file.write_all(&hdr)?;
        file.sync_all()?;
        Ok(Self {
            path,
            file,
            dim,
            euclid_dim,
            next_lsn: 0,
        })
    }

    /// Append any [`WalEntry`], fsync, and return its monotonic [`Lsn`].
    pub fn append(&mut self, entry: &WalEntry) -> Result<Lsn> {
        let mut body = Vec::new();
        match entry {
            WalEntry::Insert(rec) => {
                if rec.lorentz.len() != self.dim + 1 {
                    return Err(StorageError::Dimension {
                        expected: self.dim + 1,
                        got: rec.lorentz.len(),
                    });
                }
                if rec.euclid.len() != self.euclid_dim {
                    return Err(StorageError::Dimension {
                        expected: self.euclid_dim,
                        got: rec.euclid.len(),
                    });
                }
                body.push(KIND_INSERT);
                encode_storage_record(rec, &mut body);
            }
            WalEntry::Delete(id) => {
                body.push(KIND_DELETE);
                body.extend_from_slice(&id.to_le_bytes());
            }
            WalEntry::PurgeSubject(subject_id) => {
                body.push(KIND_PURGE_SUBJECT);
                let sb = subject_id.as_bytes();
                body.extend_from_slice(&(sb.len() as u32).to_le_bytes());
                body.extend_from_slice(sb);
            }
        }

        let body_len = u32::try_from(body.len())
            .map_err(|_| StorageError::InvalidArgument("WAL frame exceeds u32::MAX".into()))?;
        let mut frame = Vec::with_capacity(4 + body.len() + 4);
        frame.extend_from_slice(&body_len.to_le_bytes());
        frame.extend_from_slice(&body);
        let crc = crc32fast::hash(&frame);
        frame.extend_from_slice(&crc.to_le_bytes());

        self.file.write_all(&frame)?;
        self.file.sync_data()?;
        let lsn = self.next_lsn;
        self.next_lsn += 1;
        Ok(lsn)
    }

    /// Convenience helper to append an insert entry.
    pub fn append_insert(&mut self, rec: &StorageRecord) -> Result<Lsn> {
        self.append(&WalEntry::Insert(rec.clone()))
    }

    /// Convenience helper to append a logical delete entry.
    pub fn append_delete(&mut self, id: u64) -> Result<Lsn> {
        self.append(&WalEntry::Delete(id))
    }

    /// Convenience helper to append a subject-erasure marker.
    pub fn append_purge_subject(&mut self, subject_id: impl Into<String>) -> Result<Lsn> {
        self.append(&WalEntry::PurgeSubject(subject_id.into()))
    }

    /// Stream every intact entry from the start of the log.
    pub fn replay(&self) -> Result<impl Iterator<Item = WalEntry>> {
        WalReplay::open(&self.path)
    }

    /// Next LSN that will be assigned (equals intact entry count).
    pub fn next_lsn(&self) -> Lsn {
        self.next_lsn
    }

    /// Path to the WAL file on disk.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Truncate the WAL back to the header once entries are durable in immutable segments.
    pub fn truncate_all(&mut self) -> Result<()> {
        self.file.set_len(HEADER_LEN)?;
        self.file.sync_all()?;
        self.next_lsn = 0;
        Ok(())
    }
}

fn decode_frame_body(body: &[u8]) -> Option<WalEntry> {
    let kind = *body.first()?;
    let payload = &body[1..];
    match kind {
        KIND_INSERT => decode_storage_record(payload).ok().map(WalEntry::Insert),
        KIND_DELETE => {
            if payload.len() != 8 {
                return None;
            }
            Some(WalEntry::Delete(u64::from_le_bytes(
                payload.try_into().unwrap(),
            )))
        }
        KIND_PURGE_SUBJECT => {
            if payload.len() < 4 {
                return None;
            }
            let len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
            if payload.len() != 4 + len {
                return None;
            }
            let s = std::str::from_utf8(&payload[4..]).ok()?.to_string();
            Some(WalEntry::PurgeSubject(s))
        }
        _ => None,
    }
}

fn read_next_frame<R: Read>(reader: &mut R, remaining: u64) -> Option<(WalEntry, u64)> {
    if remaining < 8 {
        return None;
    }
    let mut len_buf = [0u8; 4];
    if reader.read_exact(&mut len_buf).is_err() {
        return None;
    }
    let body_len = u32::from_le_bytes(len_buf) as u64;
    let total_frame = 4u64.checked_add(body_len)?.checked_add(4)?;
    if total_frame > remaining || body_len == 0 {
        return None;
    }
    let mut body = vec![0u8; body_len as usize];
    if reader.read_exact(&mut body).is_err() {
        return None;
    }
    let mut crc_buf = [0u8; 4];
    if reader.read_exact(&mut crc_buf).is_err() {
        return None;
    }
    let stored_crc = u32::from_le_bytes(crc_buf);
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&len_buf);
    hasher.update(&body);
    if hasher.finalize() != stored_crc {
        return None;
    }
    let entry = decode_frame_body(&body)?;
    Some((entry, total_frame))
}

fn scan_intact_prefix(path: &Path, file_len: u64) -> Result<(u64, u64)> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(HEADER_LEN))?;
    let mut reader = BufReader::new(file);
    let mut offset = HEADER_LEN;
    let mut count = 0u64;
    while let Some((_, frame_bytes)) = read_next_frame(&mut reader, file_len - offset) {
        offset += frame_bytes;
        count += 1;
    }
    Ok((count, offset))
}

struct WalReplay {
    reader: BufReader<File>,
    remaining: u64,
}

impl WalReplay {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        file.seek(SeekFrom::Start(HEADER_LEN))?;
        Ok(Self {
            reader: BufReader::new(file),
            remaining: len.saturating_sub(HEADER_LEN),
        })
    }
}

impl Iterator for WalReplay {
    type Item = WalEntry;

    fn next(&mut self) -> Option<WalEntry> {
        let (entry, consumed) = read_next_frame(&mut self.reader, self.remaining)?;
        self.remaining -= consumed;
        Some(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math;

    fn sample_rec(id: u64, dim: usize) -> StorageRecord {
        let mut p = vec![0.0f32; dim];
        p[0] = (id as f32 * 0.02).min(0.9);
        StorageRecord {
            id,
            external_id: format!("fact_{id}"),
            tenant_id: "tenant_x".into(),
            subject_id: Some(format!("subj_{}", id % 3)),
            plane: "world".into(),
            lorentz: math::poincare_to_lorentz_f32(&p),
            euclid: vec![],
            payload_encrypted: vec![0xAB, 0xCD, id as u8],
            tombstone: false,
        }
    }

    #[test]
    fn append_and_replay_all_entry_variants() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("events.wal");
        let dim = 8;
        let mut wal = Wal::open(&path, dim, 0).unwrap();

        assert_eq!(wal.append_insert(&sample_rec(1, dim)).unwrap(), 0);
        assert_eq!(wal.append_insert(&sample_rec(2, dim)).unwrap(), 1);
        assert_eq!(wal.append_delete(1).unwrap(), 2);
        assert_eq!(wal.append_purge_subject("subj_2").unwrap(), 3);

        let replayed: Vec<WalEntry> = wal.replay().unwrap().collect();
        assert_eq!(
            replayed,
            vec![
                WalEntry::Insert(sample_rec(1, dim)),
                WalEntry::Insert(sample_rec(2, dim)),
                WalEntry::Delete(1),
                WalEntry::PurgeSubject("subj_2".into()),
            ]
        );
    }

    #[test]
    fn torn_tail_is_auto_truncated_and_subsequent_append_survives() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("crash.wal");
        let dim = 8;
        let intact_len = {
            let mut wal = Wal::open(&path, dim, 0).unwrap();
            for i in 0..4 {
                wal.append_insert(&sample_rec(i, dim)).unwrap();
            }
            std::fs::metadata(&path).unwrap().len()
        };

        // Simulate crash mid-write (partial garbage bytes at tail).
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(&[0x10, 0x00, 0x00, 0x00, 0xDE, 0xAD, 0xBE]).unwrap();
        }
        assert!(std::fs::metadata(&path).unwrap().len() > intact_len);

        // Reopen must truncate back to exact intact_len and recover next_lsn == 4.
        {
            let mut wal = Wal::open(&path, dim, 0).unwrap();
            assert_eq!(std::fs::metadata(&path).unwrap().len(), intact_len);
            assert_eq!(wal.next_lsn(), 4);
            assert_eq!(wal.append_insert(&sample_rec(99, dim)).unwrap(), 4);
        }

        // Reopen again and confirm post-recovery append survived cleanly.
        let wal = Wal::open(&path, dim, 0).unwrap();
        let replayed: Vec<WalEntry> = wal.replay().unwrap().collect();
        assert_eq!(replayed.len(), 5);
        assert_eq!(replayed[4], WalEntry::Insert(sample_rec(99, dim)));
    }

    #[test]
    fn truncate_all_clears_entries_and_preserves_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trunc.wal");
        let mut wal = Wal::open(&path, 4, 0).unwrap();
        wal.append_delete(42).unwrap();
        assert_eq!(wal.next_lsn(), 1);
        wal.truncate_all().unwrap();
        assert_eq!(wal.next_lsn(), 0);
        assert_eq!(wal.replay().unwrap().count(), 0);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), HEADER_LEN);
    }
}
