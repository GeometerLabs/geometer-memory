// Purpose: Unified error and result types for `memory-storage` (superset of `geometerdb-storage::StorageError`).
// Architectural layer: crates/memory-storage (pure-Rust storage engine).
// Provenance: Ported from `semantic/storage/crates/geometer-storage/src/error.rs` on 2026-12-07.

use thiserror::Error;

/// Errors surfaced by the `memory-storage` crate.
#[derive(Debug, Error)]
pub enum StorageError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("corrupt storage data: {0}")]
    Corrupt(String),

    #[error("WAL record failed CRC check at offset {offset}")]
    WalChecksum { offset: u64 },

    #[error("dimension mismatch: expected {expected}, got {got}")]
    Dimension { expected: usize, got: usize },

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("crypto error: {0}")]
    Crypto(#[from] crate::crypto::CryptoError),

    #[error("tenant isolation violation: {0}")]
    TenantIsolation(String),

    #[error("manifest error: {0}")]
    Manifest(String),

    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}

impl From<geometerdb_storage::StorageError> for StorageError {
    fn from(err: geometerdb_storage::StorageError) -> Self {
        match err {
            geometerdb_storage::StorageError::Crypto(e) => Self::Crypto(e),
            geometerdb_storage::StorageError::Io(e) => Self::Io(e),
            geometerdb_storage::StorageError::InvalidArgument(m) => Self::InvalidArgument(m),
            geometerdb_storage::StorageError::Serialization(e) => Self::Serialization(e),
        }
    }
}

/// Convenience result alias for `memory-storage`.
pub type Result<T> = std::result::Result<T, StorageError>;
