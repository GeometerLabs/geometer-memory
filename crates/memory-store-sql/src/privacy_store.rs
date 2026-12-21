// Purpose: Proprietary Geometer Trust privacy-mode and Trust Vault blind-index SQL persistence
//          (`tenant_privacy_modes`, `vault_blind_indexes`) layered over the open 17-table
//          `geometerdb-sql` engine.
// Architectural layer: crates/memory-store-sql.

use std::collections::BTreeSet;
use std::ops::Deref;
use std::path::Path;

use geometerdb_sql::{
    ActionCommitTxOutcome, ActionReconcileTxOutcome, AuditChainEntry, FactQueryFilter,
    GeometerSqlStore, PostgresPoolStats, PreparedActionStatus, PromotionOutcome, QuarantineItem,
    QuarantineStatus, ScopedFactQuery, SnapshotState, StoreError, StoredAclGrant,
    StoredActionCommit, StoredAgentTask, StoredEdge, StoredEntity, StoredEpisode, StoredExperience,
    StoredFact, StoredPreparedAction, StoredTaskProposal, StoredTaxonomy, SubjectKeyRecord,
    SubjectResidualCounts, TaskMergeItemWrite, TenantFreshnessToken,
};
use memory_core::privacy::PrivacyMode;
use memory_core::task::{MergeDisposition, TaskStatus};
use memory_core::taxonomy::TaxonomySkeleton;
use rusqlite::{params, OptionalExtension, Row, ToSql};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum number of SQL `IN (?, ...)` bind variables per chunk (stays safely below
/// `SQLITE_MAX_VARIABLE_NUMBER = 999` on all SQLite builds).
const SQLITE_IN_CHUNK_SIZE: usize = 500;

/// SQLite DDL for the 2 proprietary Geometer Trust tables (`tenant_privacy_modes` and
/// `vault_blind_indexes`) layered on top of GeometerDB's 17 open tables.
pub const MEMORY_PRIVACY_SQLITE_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS tenant_privacy_modes (
  tenant_id TEXT PRIMARY KEY,
  privacy_mode TEXT NOT NULL CHECK (privacy_mode IN ('standard-vpc', 'trust-vault', 'trust-sealed')),
  sealed_measurement_hex TEXT,
  sealed_attestation_digest TEXT,
  created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS vault_blind_indexes (
  tenant_id TEXT NOT NULL,
  fact_id TEXT NOT NULL,
  blind_token TEXT NOT NULL,
  subject_id TEXT,
  recorded_at INTEGER NOT NULL,
  erased INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (tenant_id, fact_id, blind_token)
);

CREATE INDEX IF NOT EXISTS idx_vault_blind_indexes_tenant_token
  ON vault_blind_indexes (tenant_id, blind_token);

CREATE INDEX IF NOT EXISTS idx_vault_blind_indexes_subject
  ON vault_blind_indexes (tenant_id, subject_id);
"#;

/// PostgreSQL DDL + mandatory `FORCE ROW LEVEL SECURITY` for the 2 proprietary Geometer Trust
/// tables (`tenant_privacy_modes` and `vault_blind_indexes`).
pub const MEMORY_PRIVACY_POSTGRES_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS tenant_privacy_modes (
  tenant_id TEXT PRIMARY KEY,
  privacy_mode TEXT NOT NULL CHECK (privacy_mode IN ('standard-vpc', 'trust-vault', 'trust-sealed')),
  sealed_measurement_hex TEXT,
  sealed_attestation_digest TEXT,
  created_at BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS vault_blind_indexes (
  tenant_id TEXT NOT NULL,
  fact_id TEXT NOT NULL,
  blind_token TEXT NOT NULL,
  subject_id TEXT,
  recorded_at BIGINT NOT NULL,
  erased BOOLEAN NOT NULL DEFAULT FALSE,
  PRIMARY KEY (tenant_id, fact_id, blind_token)
);

CREATE INDEX IF NOT EXISTS idx_vault_blind_indexes_tenant_token
  ON vault_blind_indexes (tenant_id, blind_token);

CREATE INDEX IF NOT EXISTS idx_vault_blind_indexes_subject
  ON vault_blind_indexes (tenant_id, subject_id);

ALTER TABLE tenant_privacy_modes ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_privacy_modes FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON tenant_privacy_modes;
CREATE POLICY tenant_isolation ON tenant_privacy_modes
  USING (tenant_id = current_setting('memory.tenant_id'))
  WITH CHECK (tenant_id = current_setting('memory.tenant_id'));
GRANT SELECT, INSERT ON tenant_privacy_modes TO memory_app;

ALTER TABLE vault_blind_indexes ENABLE ROW LEVEL SECURITY;
ALTER TABLE vault_blind_indexes FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON vault_blind_indexes;
CREATE POLICY tenant_isolation ON vault_blind_indexes
  USING (tenant_id = current_setting('memory.tenant_id'))
  WITH CHECK (tenant_id = current_setting('memory.tenant_id'));
GRANT SELECT, INSERT, UPDATE, DELETE ON vault_blind_indexes TO memory_app;
"#;

/// Stored immutable tenant privacy mode record (`tenant_privacy_modes` table, ADR 0007).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenantPrivacyRecord {
    pub tenant_id: String,
    pub privacy_mode: PrivacyMode,
    pub sealed_measurement_hex: Option<String>,
    pub sealed_attestation_digest: Option<String>,
    pub created_at: i64,
}

/// Proprietary Geometer Trust SQL persistence trait for immutable privacy modes and
/// client-encrypted Trust Vault keyed HMAC blind indexes.
pub trait MemoryPrivacySqlStore: Send + Sync {
    fn set_tenant_privacy_mode(
        &self,
        tenant_id: &str,
        mode: PrivacyMode,
        sealed_measurement_hex: Option<&str>,
        sealed_attestation_digest: Option<&str>,
        now: i64,
    ) -> Result<TenantPrivacyRecord, StoreError>;

    fn get_tenant_privacy_mode(
        &self,
        tenant_id: &str,
    ) -> Result<Option<TenantPrivacyRecord>, StoreError>;

    fn insert_vault_blind_tokens(
        &self,
        tenant_id: &str,
        fact_id: &str,
        subject_id: Option<&str>,
        tokens: &[String],
        now: i64,
    ) -> Result<(), StoreError>;

    fn find_fact_ids_by_blind_tokens(
        &self,
        tenant_id: &str,
        tokens: &[String],
    ) -> Result<Vec<String>, StoreError>;

    fn count_vault_blind_tokens_for_facts(
        &self,
        tenant_id: &str,
        fact_ids: &[String],
    ) -> Result<usize, StoreError>;

    fn count_vault_blind_tokens_for_subject(
        &self,
        tenant_id: &str,
        subject_id: &str,
    ) -> Result<u64, StoreError>;
}

/// Thin Geometer Memory wrapper around [`geometerdb_sql::SqliteStore`] adding the 2 proprietary
/// Geometer Trust tables (`tenant_privacy_modes`, `vault_blind_indexes`) on the same SQLite
/// connection while keeping the open 16-table `geometerdb-sql` store as the single source of truth.
#[derive(Clone, Debug)]
pub struct SqliteStore(geometerdb_sql::SqliteStore);

impl SqliteStore {
    /// Open (or create) a file-backed WAL SQLite database initialized with all 16 GeometerDB
    /// tables plus the 2 proprietary Geometer Trust privacy tables.
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let inner = geometerdb_sql::SqliteStore::open_file(path)?;
        let store = Self(inner);
        store.ensure_privacy_tables()?;
        Ok(store)
    }

    /// Open an isolated in-memory SQLite database initialized with all 16 GeometerDB tables plus
    /// the 2 proprietary Geometer Trust privacy tables.
    pub fn open_in_memory() -> Result<Self, StoreError> {
        let inner = geometerdb_sql::SqliteStore::open_in_memory()?;
        let store = Self(inner);
        store.ensure_privacy_tables()?;
        Ok(store)
    }

    /// Ensure the 2 proprietary Geometer Trust SQLite tables and indexes exist.
    pub fn ensure_privacy_tables(&self) -> Result<(), StoreError> {
        self.0
            .with_connection(|conn| conn.execute_batch(MEMORY_PRIVACY_SQLITE_DDL))?;
        Ok(())
    }

    /// Borrow the underlying open [`geometerdb_sql::SqliteStore`].
    pub fn inner(&self) -> &geometerdb_sql::SqliteStore {
        &self.0
    }

    /// Persist a tenant's immutable privacy mode (`standard-vpc`, `trust-vault`, or `trust-sealed`).
    /// Idempotent when re-declaring the same mode; fails closed with `StoreError::Conflict`
    /// (`privacy_mode_immutable: ...`) on any attempt to switch modes.
    pub fn set_tenant_privacy_mode(
        &self,
        tenant_id: &str,
        mode: PrivacyMode,
        sealed_measurement_hex: Option<&str>,
        sealed_attestation_digest: Option<&str>,
        now: i64,
    ) -> Result<TenantPrivacyRecord, StoreError> {
        <Self as MemoryPrivacySqlStore>::set_tenant_privacy_mode(
            self,
            tenant_id,
            mode,
            sealed_measurement_hex,
            sealed_attestation_digest,
            now,
        )
    }

    /// Fetch a tenant's persisted privacy mode record, if explicitly declared.
    pub fn get_tenant_privacy_mode(
        &self,
        tenant_id: &str,
    ) -> Result<Option<TenantPrivacyRecord>, StoreError> {
        <Self as MemoryPrivacySqlStore>::get_tenant_privacy_mode(self, tenant_id)
    }

    /// Insert keyed HMAC blind-index tokens (`gts1.` / `gtt1.`) for a `trust-vault` fact.
    pub fn insert_vault_blind_tokens(
        &self,
        tenant_id: &str,
        fact_id: &str,
        subject_id: Option<&str>,
        tokens: &[String],
        now: i64,
    ) -> Result<(), StoreError> {
        <Self as MemoryPrivacySqlStore>::insert_vault_blind_tokens(
            self, tenant_id, fact_id, subject_id, tokens, now,
        )
    }

    /// Find all non-erased `fact_id`s in `tenant_id` matching any of the provided blind tokens.
    pub fn find_fact_ids_by_blind_tokens(
        &self,
        tenant_id: &str,
        tokens: &[String],
    ) -> Result<Vec<String>, StoreError> {
        <Self as MemoryPrivacySqlStore>::find_fact_ids_by_blind_tokens(self, tenant_id, tokens)
    }

    /// Count non-erased vault blind tokens associated with any of `fact_ids` in `tenant_id`.
    pub fn count_vault_blind_tokens_for_facts(
        &self,
        tenant_id: &str,
        fact_ids: &[String],
    ) -> Result<usize, StoreError> {
        <Self as MemoryPrivacySqlStore>::count_vault_blind_tokens_for_facts(
            self, tenant_id, fact_ids,
        )
    }

    /// Count non-erased vault blind tokens still present for `(tenant_id, subject_id)`.
    pub fn count_vault_blind_tokens_for_subject(
        &self,
        tenant_id: &str,
        subject_id: &str,
    ) -> Result<u64, StoreError> {
        <Self as MemoryPrivacySqlStore>::count_vault_blind_tokens_for_subject(
            self, tenant_id, subject_id,
        )
    }
}

impl Deref for SqliteStore {
    type Target = geometerdb_sql::SqliteStore;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl MemoryPrivacySqlStore for SqliteStore {
    fn set_tenant_privacy_mode(
        &self,
        tenant_id: &str,
        mode: PrivacyMode,
        sealed_measurement_hex: Option<&str>,
        sealed_attestation_digest: Option<&str>,
        now: i64,
    ) -> Result<TenantPrivacyRecord, StoreError> {
        self.0.with_connection(|conn| {
            let tx = conn.unchecked_transaction()?;

            let existing = {
                let mut stmt = tx.prepare(
                    "SELECT tenant_id, privacy_mode, sealed_measurement_hex, sealed_attestation_digest, created_at
                     FROM tenant_privacy_modes
                     WHERE tenant_id = ?1",
                )?;
                match stmt
                    .query_row(params![tenant_id], decode_privacy_mode_row)
                    .optional()?
                {
                    None => None,
                    Some(res) => Some(res?),
                }
            };

            if let Some(rec) = existing {
                tx.commit()?;
                if rec.privacy_mode == mode {
                    return Ok(rec);
                }
                return Err(StoreError::Conflict(format!(
                    "privacy_mode_immutable: current='{}', requested='{}'",
                    rec.privacy_mode.as_str(),
                    mode.as_str(),
                )));
            }

            tx.execute(
                "INSERT INTO tenant_privacy_modes (
                    tenant_id, privacy_mode, sealed_measurement_hex, sealed_attestation_digest, created_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    tenant_id,
                    mode.as_str(),
                    sealed_measurement_hex,
                    sealed_attestation_digest,
                    now,
                ],
            )?;
            tx.commit()?;

            Ok(TenantPrivacyRecord {
                tenant_id: tenant_id.to_string(),
                privacy_mode: mode,
                sealed_measurement_hex: sealed_measurement_hex.map(str::to_string),
                sealed_attestation_digest: sealed_attestation_digest.map(str::to_string),
                created_at: now,
            })
        })
    }

    fn get_tenant_privacy_mode(
        &self,
        tenant_id: &str,
    ) -> Result<Option<TenantPrivacyRecord>, StoreError> {
        self.0.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT tenant_id, privacy_mode, sealed_measurement_hex, sealed_attestation_digest, created_at
                 FROM tenant_privacy_modes
                 WHERE tenant_id = ?1",
            )?;
            match stmt
                .query_row(params![tenant_id], decode_privacy_mode_row)
                .optional()?
            {
                None => Ok(None),
                Some(res) => Ok(Some(res?)),
            }
        })
    }

    fn insert_vault_blind_tokens(
        &self,
        tenant_id: &str,
        fact_id: &str,
        subject_id: Option<&str>,
        tokens: &[String],
        now: i64,
    ) -> Result<(), StoreError> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.0.with_connection(|conn| {
            let tx = conn.unchecked_transaction()?;
            for token in tokens {
                tx.execute(
                    "INSERT OR IGNORE INTO vault_blind_indexes (
                        tenant_id, fact_id, blind_token, subject_id, recorded_at, erased
                     ) VALUES (?1, ?2, ?3, ?4, ?5, 0)",
                    params![tenant_id, fact_id, token, subject_id, now],
                )?;
            }
            tx.commit()?;
            Ok(())
        })
    }

    fn find_fact_ids_by_blind_tokens(
        &self,
        tenant_id: &str,
        tokens: &[String],
    ) -> Result<Vec<String>, StoreError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.0.with_connection(|conn| {
            let mut out: BTreeSet<String> = BTreeSet::new();
            for chunk in tokens.chunks(SQLITE_IN_CHUNK_SIZE) {
                let placeholders = vec!["?"; chunk.len()].join(", ");
                let sql = format!(
                    "SELECT DISTINCT fact_id
                     FROM vault_blind_indexes
                     WHERE tenant_id = ? AND erased = 0 AND blind_token IN ({placeholders})"
                );
                let mut bind: Vec<Box<dyn ToSql>> = Vec::with_capacity(chunk.len() + 1);
                bind.push(Box::new(tenant_id.to_string()));
                for tok in chunk {
                    bind.push(Box::new(tok.clone()));
                }
                let refs: Vec<&dyn ToSql> = bind.iter().map(|b| b.as_ref()).collect();
                let mut stmt = conn.prepare(&sql)?;
                let rows = stmt.query_map(refs.as_slice(), |r| r.get::<_, String>(0))?;
                for item in rows {
                    out.insert(item?);
                }
            }
            Ok(out.into_iter().collect())
        })
    }

    fn count_vault_blind_tokens_for_facts(
        &self,
        tenant_id: &str,
        fact_ids: &[String],
    ) -> Result<usize, StoreError> {
        if fact_ids.is_empty() {
            return Ok(0);
        }
        let unique_ids: Vec<&str> = fact_ids
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        self.0.with_connection(|conn| {
            let mut total = 0usize;
            for chunk in unique_ids.chunks(SQLITE_IN_CHUNK_SIZE) {
                let placeholders = vec!["?"; chunk.len()].join(", ");
                let sql = format!(
                    "SELECT COUNT(*)
                     FROM vault_blind_indexes
                     WHERE tenant_id = ? AND erased = 0 AND fact_id IN ({placeholders})"
                );
                let mut bind: Vec<Box<dyn ToSql>> = Vec::with_capacity(chunk.len() + 1);
                bind.push(Box::new(tenant_id.to_string()));
                for &fid in chunk {
                    bind.push(Box::new(fid.to_string()));
                }
                let refs: Vec<&dyn ToSql> = bind.iter().map(|b| b.as_ref()).collect();
                let count: i64 = conn.query_row(&sql, refs.as_slice(), |r| r.get(0))?;
                let chunk_count = usize::try_from(count).map_err(|_| {
                    StoreError::InvalidData(format!("negative blind token count: {count}"))
                })?;
                total = total.saturating_add(chunk_count);
            }
            Ok(total)
        })
    }

    fn count_vault_blind_tokens_for_subject(
        &self,
        tenant_id: &str,
        subject_id: &str,
    ) -> Result<u64, StoreError> {
        self.0.with_connection(|conn| {
            let count: i64 = conn.query_row(
                "SELECT COUNT(*)
                 FROM vault_blind_indexes
                 WHERE tenant_id = ?1 AND subject_id = ?2 AND erased = 0",
                params![tenant_id, subject_id],
                |r| r.get(0),
            )?;
            u64::try_from(count).map_err(|_| {
                StoreError::InvalidData(format!("negative blind_token_count: {count}"))
            })
        })
    }
}

impl GeometerSqlStore for SqliteStore {
    fn save_taxonomy(&self, record: &StoredTaxonomy) -> Result<(), StoreError> {
        self.0.save_taxonomy(record)
    }

    fn get_latest_taxonomy(&self, tenant_id: &str) -> Result<Option<StoredTaxonomy>, StoreError> {
        self.0.get_latest_taxonomy(tenant_id)
    }

    fn upsert_acl_grant(&self, grant: &StoredAclGrant) -> Result<(), StoreError> {
        self.0.upsert_acl_grant(grant)
    }

    fn revoke_acl_grant(
        &self,
        tenant_id: &str,
        rule_id: &str,
        revoked_at: i64,
    ) -> Result<bool, StoreError> {
        self.0.revoke_acl_grant(tenant_id, rule_id, revoked_at)
    }

    fn list_acl_grants(
        &self,
        tenant_id: &str,
        principal_id: Option<&str>,
        include_revoked: bool,
    ) -> Result<Vec<StoredAclGrant>, StoreError> {
        self.0
            .list_acl_grants(tenant_id, principal_id, include_revoked)
    }

    fn upsert_entity(&self, entity: &StoredEntity) -> Result<(), StoreError> {
        self.0.upsert_entity(entity)
    }

    fn get_entity(&self, tenant_id: &str, entity_id: &str) -> Result<Option<StoredEntity>, StoreError> {
        self.0.get_entity(tenant_id, entity_id)
    }

    fn list_entities(&self, tenant_id: &str) -> Result<Vec<StoredEntity>, StoreError> {
        self.0.list_entities(tenant_id)
    }

    fn find_entity_by_alias(
        &self,
        tenant_id: &str,
        alias_or_name: &str,
    ) -> Result<Option<StoredEntity>, StoreError> {
        self.0.find_entity_by_alias(tenant_id, alias_or_name)
    }

    fn insert_fact(&self, fact: &StoredFact) -> Result<(), StoreError> {
        self.0.insert_fact(fact)
    }

    fn supersede_fact(
        &self,
        tenant_id: &str,
        fact_id: &str,
        superseded_at: i64,
    ) -> Result<bool, StoreError> {
        self.0.supersede_fact(tenant_id, fact_id, superseded_at)
    }

    fn get_active_world_fact(
        &self,
        tenant_id: &str,
        entity_id: &str,
        predicate: &str,
        as_of: i64,
    ) -> Result<Option<StoredFact>, StoreError> {
        self.0
            .get_active_world_fact(tenant_id, entity_id, predicate, as_of)
    }

    fn query_facts(
        &self,
        tenant_id: &str,
        filter: &FactQueryFilter,
    ) -> Result<Vec<StoredFact>, StoreError> {
        self.0.query_facts(tenant_id, filter)
    }

    fn insert_edge(&self, edge: &StoredEdge) -> Result<(), StoreError> {
        self.0.insert_edge(edge)
    }

    fn list_edges(
        &self,
        tenant_id: &str,
        as_of: i64,
        recorded_as_of: Option<i64>,
    ) -> Result<Vec<StoredEdge>, StoreError> {
        self.0.list_edges(tenant_id, as_of, recorded_as_of)
    }

    fn append_experience(&self, exp: &StoredExperience) -> Result<(), StoreError> {
        self.0.append_experience(exp)
    }

    fn list_experience(
        &self,
        tenant_id: &str,
        session_or_agent: Option<&str>,
        limit: usize,
    ) -> Result<Vec<StoredExperience>, StoreError> {
        self.0.list_experience(tenant_id, session_or_agent, limit)
    }

    fn insert_episode(&self, ep: &StoredEpisode) -> Result<(), StoreError> {
        self.0.insert_episode(ep)
    }

    fn get_episode(
        &self,
        tenant_id: &str,
        episode_id: &str,
    ) -> Result<Option<StoredEpisode>, StoreError> {
        self.0.get_episode(tenant_id, episode_id)
    }

    fn list_episodes(&self, tenant_id: &str) -> Result<Vec<StoredEpisode>, StoreError> {
        self.0.list_episodes(tenant_id)
    }

    fn insert_quarantine(&self, item: &QuarantineItem) -> Result<(), StoreError> {
        self.0.insert_quarantine(item)
    }

    fn list_quarantine(
        &self,
        tenant_id: &str,
        status: Option<QuarantineStatus>,
    ) -> Result<Vec<QuarantineItem>, StoreError> {
        self.0.list_quarantine(tenant_id, status)
    }

    fn get_quarantine(
        &self,
        tenant_id: &str,
        quarantine_id: &str,
    ) -> Result<Option<QuarantineItem>, StoreError> {
        self.0.get_quarantine(tenant_id, quarantine_id)
    }

    fn update_quarantine_decision(
        &self,
        tenant_id: &str,
        quarantine_id: &str,
        new_status: QuarantineStatus,
        decided_by: &str,
        decided_at: i64,
        decision_note: Option<&str>,
    ) -> Result<bool, StoreError> {
        self.0.update_quarantine_decision(
            tenant_id,
            quarantine_id,
            new_status,
            decided_by,
            decided_at,
            decision_note,
        )
    }

    fn upsert_subject_key(&self, record: &SubjectKeyRecord) -> Result<(), StoreError> {
        self.0.upsert_subject_key(record)
    }

    fn get_active_subject_key(
        &self,
        tenant_id: &str,
        subject_id: &str,
    ) -> Result<Option<SubjectKeyRecord>, StoreError> {
        self.0.get_active_subject_key(tenant_id, subject_id)
    }

    fn destroy_subject_key(
        &self,
        tenant_id: &str,
        subject_id: &str,
        destroyed_at: i64,
    ) -> Result<Option<u64>, StoreError> {
        self.0
            .destroy_subject_key(tenant_id, subject_id, destroyed_at)
    }

    fn list_destroyed_subjects(&self, tenant_id: &str) -> Result<Vec<String>, StoreError> {
        self.0.list_destroyed_subjects(tenant_id)
    }

    fn purge_subject_records(&self, tenant_id: &str, subject_id: &str) -> Result<u64, StoreError> {
        let mut total = self.0.purge_subject_records(tenant_id, subject_id)?;
        // Also delete Trust Vault blind-index rows for the erased subject so erased vault
        // subjects have zero blind-index recall and zero residual token rows in SQLite.
        let n_blind = self.0.with_connection(|conn| {
            conn.execute(
                "DELETE FROM vault_blind_indexes
                 WHERE tenant_id = ?1 AND subject_id = ?2",
                params![tenant_id, subject_id],
            )
        })?;
        total += n_blind as u64;
        Ok(total)
    }

    fn count_subject_residual_payloads(
        &self,
        tenant_id: &str,
        subject_id: &str,
    ) -> Result<SubjectResidualCounts, StoreError> {
        self.0.count_subject_residual_payloads(tenant_id, subject_id)
    }

    fn append_audit_receipt(
        &self,
        tenant_id: &str,
        receipt_id: &str,
        kind: &str,
        envelope_json: &Value,
        recorded_at: i64,
    ) -> Result<AuditChainEntry, StoreError> {
        self.0
            .append_audit_receipt(tenant_id, receipt_id, kind, envelope_json, recorded_at)
    }

    fn latest_audit_hash(&self, tenant_id: &str) -> Result<Option<String>, StoreError> {
        self.0.latest_audit_hash(tenant_id)
    }

    fn list_audit_chain(&self, tenant_id: &str) -> Result<Vec<AuditChainEntry>, StoreError> {
        self.0.list_audit_chain(tenant_id)
    }

    fn get_receipt_by_id(
        &self,
        tenant_id: &str,
        receipt_id: &str,
    ) -> Result<Option<AuditChainEntry>, StoreError> {
        self.0.get_receipt_by_id(tenant_id, receipt_id)
    }

    fn get_fact_by_id(
        &self,
        tenant_id: &str,
        fact_id: &str,
    ) -> Result<Option<StoredFact>, StoreError> {
        self.0.get_fact_by_id(tenant_id, fact_id)
    }

    fn query_facts_scoped(
        &self,
        tenant_id: &str,
        filter: &ScopedFactQuery,
    ) -> Result<Vec<StoredFact>, StoreError> {
        self.0.query_facts_scoped(tenant_id, filter)
    }

    fn get_entities_by_ids(
        &self,
        tenant_id: &str,
        entity_ids: &[String],
    ) -> Result<Vec<StoredEntity>, StoreError> {
        self.0.get_entities_by_ids(tenant_id, entity_ids)
    }

    fn list_entities_in_branch_ranges(
        &self,
        tenant_id: &str,
        ranges: &[(String, String)],
        include_unbranched: bool,
    ) -> Result<Vec<StoredEntity>, StoreError> {
        self.0
            .list_entities_in_branch_ranges(tenant_id, ranges, include_unbranched)
    }

    fn list_edges_for_entities(
        &self,
        tenant_id: &str,
        seed_entity_ids: &[String],
        as_of: i64,
        recorded_as_of: Option<i64>,
    ) -> Result<Vec<StoredEdge>, StoreError> {
        self.0
            .list_edges_for_entities(tenant_id, seed_entity_ids, as_of, recorded_as_of)
    }

    fn get_acl_revision(&self, tenant_id: &str) -> Result<u64, StoreError> {
        self.0.get_acl_revision(tenant_id)
    }

    fn get_current_snapshot(&self, tenant_id: &str) -> Result<Option<SnapshotState>, StoreError> {
        self.0.get_current_snapshot(tenant_id)
    }

    fn get_snapshot_as_of(
        &self,
        tenant_id: &str,
        recorded_as_of: i64,
    ) -> Result<Option<SnapshotState>, StoreError> {
        self.0.get_snapshot_as_of(tenant_id, recorded_as_of)
    }

    fn insert_action_commit(&self, commit: &StoredActionCommit) -> Result<(), StoreError> {
        self.0.insert_action_commit(commit)
    }

    fn get_action_commit(
        &self,
        tenant_id: &str,
        receipt_id: &str,
    ) -> Result<Option<StoredActionCommit>, StoreError> {
        self.0.get_action_commit(tenant_id, receipt_id)
    }

    fn list_action_commits(
        &self,
        tenant_id: &str,
        limit: usize,
    ) -> Result<Vec<StoredActionCommit>, StoreError> {
        self.0.list_action_commits(tenant_id, limit)
    }

    fn insert_prepared_action(
        &self,
        prepared: &StoredPreparedAction,
    ) -> Result<StoredPreparedAction, StoreError> {
        self.0.insert_prepared_action(prepared)
    }

    fn get_prepared_action(
        &self,
        tenant_id: &str,
        prepared_action_id: &str,
    ) -> Result<Option<StoredPreparedAction>, StoreError> {
        self.0.get_prepared_action(tenant_id, prepared_action_id)
    }

    fn get_prepared_action_by_idempotency(
        &self,
        tenant_id: &str,
        idempotency_key: &str,
    ) -> Result<Option<StoredPreparedAction>, StoreError> {
        self.0
            .get_prepared_action_by_idempotency(tenant_id, idempotency_key)
    }

    fn commit_action_atomic(
        &self,
        tenant_id: &str,
        prepared_action_id: &str,
        final_status: PreparedActionStatus,
        audit_envelope_json: &Value,
        commit: &StoredActionCommit,
    ) -> Result<ActionCommitTxOutcome, StoreError> {
        self.0.commit_action_atomic(
            tenant_id,
            prepared_action_id,
            final_status,
            audit_envelope_json,
            commit,
        )
    }

    fn reconcile_action_atomic(
        &self,
        tenant_id: &str,
        prepared_action_id: &str,
        final_status: PreparedActionStatus,
        audit_envelope_json: &Value,
        commit: &StoredActionCommit,
    ) -> Result<ActionReconcileTxOutcome, StoreError> {
        self.0.reconcile_action_atomic(
            tenant_id,
            prepared_action_id,
            final_status,
            audit_envelope_json,
            commit,
        )
    }

    fn list_action_commits_for_prepared_action(
        &self,
        tenant_id: &str,
        prepared_action_id: &str,
    ) -> Result<Vec<StoredActionCommit>, StoreError> {
        self.0
            .list_action_commits_for_prepared_action(tenant_id, prepared_action_id)
    }

    fn create_task(&self, task: &StoredAgentTask) -> Result<(), StoreError> {
        self.0.create_task(task)
    }

    fn get_task(
        &self,
        tenant_id: &str,
        task_id: &str,
    ) -> Result<Option<StoredAgentTask>, StoreError> {
        self.0.get_task(tenant_id, task_id)
    }

    fn update_task_status(
        &self,
        tenant_id: &str,
        task_id: &str,
        status: TaskStatus,
        closed_at: Option<i64>,
    ) -> Result<bool, StoreError> {
        self.0
            .update_task_status(tenant_id, task_id, status, closed_at)
    }

    fn insert_task_proposal(&self, proposal: &StoredTaskProposal) -> Result<(), StoreError> {
        self.0.insert_task_proposal(proposal)
    }

    fn list_task_proposals(
        &self,
        tenant_id: &str,
        task_id: &str,
    ) -> Result<Vec<StoredTaskProposal>, StoreError> {
        self.0.list_task_proposals(tenant_id, task_id)
    }

    fn update_task_proposal_disposition(
        &self,
        tenant_id: &str,
        proposal_id: &str,
        disposition: MergeDisposition,
        reason_code: Option<&str>,
    ) -> Result<bool, StoreError> {
        self.0.update_task_proposal_disposition(
            tenant_id,
            proposal_id,
            disposition,
            reason_code,
        )
    }

    fn merge_task_atomic(
        &self,
        tenant_id: &str,
        task_id: &str,
        final_status: TaskStatus,
        closed_at: i64,
        items: &[TaskMergeItemWrite],
    ) -> Result<Vec<StoredTaskProposal>, StoreError> {
        self.0
            .merge_task_atomic(tenant_id, task_id, final_status, closed_at, items)
    }

    fn list_tenants(&self) -> Result<Vec<String>, StoreError> {
        self.0.list_tenants()
    }

    fn current_schema_version(&self) -> Result<i32, StoreError> {
        self.0.current_schema_version()
    }

    fn tenant_freshness_token(&self, tenant_id: &str) -> Result<TenantFreshnessToken, StoreError> {
        self.0.tenant_freshness_token(tenant_id)
    }

    fn list_fact_deltas_since(
        &self,
        tenant_id: &str,
        min_recorded_at: i64,
        min_superseded_at: i64,
    ) -> Result<Option<Vec<StoredFact>>, StoreError> {
        self.0
            .list_fact_deltas_since(tenant_id, min_recorded_at, min_superseded_at)
    }

    fn insert_facts_batch_tx(&self, facts: &[StoredFact]) -> Result<(), StoreError> {
        self.0.insert_facts_batch_tx(facts)
    }

    fn pool_stats(&self) -> Option<PostgresPoolStats> {
        self.0.pool_stats()
    }
}

/// Atomically promote a pending quarantine item using the underlying `geometerdb-sql` engine.
pub fn promote_quarantine_item(
    store: &SqliteStore,
    tenant_id: &str,
    quarantine_id: &str,
    curator_id: &str,
    now: i64,
    skeleton: Option<&TaxonomySkeleton>,
) -> Result<PromotionOutcome, StoreError> {
    geometerdb_sql::promote_quarantine_item(
        store.inner(),
        tenant_id,
        quarantine_id,
        curator_id,
        now,
        skeleton,
    )
}

/// Atomically reject a pending quarantine item using the underlying `geometerdb-sql` engine.
pub fn reject_quarantine_item(
    store: &SqliteStore,
    tenant_id: &str,
    quarantine_id: &str,
    curator_id: &str,
    now: i64,
    decision_note: Option<&str>,
) -> Result<QuarantineItem, StoreError> {
    geometerdb_sql::reject_quarantine_item(
        store.inner(),
        tenant_id,
        quarantine_id,
        curator_id,
        now,
        decision_note,
    )
}

fn decode_privacy_mode_row(
    row: &Row<'_>,
) -> rusqlite::Result<Result<TenantPrivacyRecord, StoreError>> {
    let tenant_id: String = row.get(0)?;
    let privacy_mode_str: String = row.get(1)?;
    let sealed_measurement_hex: Option<String> = row.get(2)?;
    let sealed_attestation_digest: Option<String> = row.get(3)?;
    let created_at: i64 = row.get(4)?;

    let parsed = (|| -> Result<TenantPrivacyRecord, StoreError> {
        let privacy_mode = PrivacyMode::from_str(&privacy_mode_str)
            .map_err(|e| StoreError::InvalidData(e.to_string()))?;
        Ok(TenantPrivacyRecord {
            tenant_id,
            privacy_mode,
            sealed_measurement_hex,
            sealed_attestation_digest,
            created_at,
        })
    })();
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn privacy_mode_immutability_and_blind_token_erasure() {
        let store = SqliteStore::open_in_memory().expect("open in-memory");
        assert!(store.get_tenant_privacy_mode("t_vault").unwrap().is_none());

        let rec = store
            .set_tenant_privacy_mode("t_vault", PrivacyMode::TrustVault, None, None, 100)
            .expect("set trust-vault");
        assert_eq!(rec.privacy_mode, PrivacyMode::TrustVault);

        // Idempotent repeat succeeds.
        let repeat = store
            .set_tenant_privacy_mode("t_vault", PrivacyMode::TrustVault, None, None, 200)
            .expect("idempotent repeat");
        assert_eq!(repeat.created_at, 100);

        // Switching mode fails closed with Conflict(privacy_mode_immutable).
        let err = store
            .set_tenant_privacy_mode("t_vault", PrivacyMode::StandardVpc, None, None, 300)
            .expect_err("mode switch must fail");
        assert!(matches!(
            err,
            StoreError::Conflict(ref msg) if msg.starts_with("privacy_mode_immutable")
        ));

        // Vault blind index insert, lookup, count, and erasure purge.
        store
            .insert_vault_blind_tokens(
                "t_vault",
                "f1",
                Some("subj_1"),
                &["gts1.abc".into(), "gtt1.def".into()],
                100,
            )
            .unwrap();
        assert_eq!(
            store
                .find_fact_ids_by_blind_tokens("t_vault", &["gts1.abc".into()])
                .unwrap(),
            vec!["f1".to_string()]
        );
        assert_eq!(
            store
                .count_vault_blind_tokens_for_facts("t_vault", &["f1".into()])
                .unwrap(),
            2
        );
        assert_eq!(
            store
                .count_vault_blind_tokens_for_subject("t_vault", "subj_1")
                .unwrap(),
            2
        );

        let purged = store.purge_subject_records("t_vault", "subj_1").unwrap();
        assert!(purged >= 2);
        assert_eq!(
            store
                .count_vault_blind_tokens_for_subject("t_vault", "subj_1")
                .unwrap(),
            0
        );
        assert!(store
            .find_fact_ids_by_blind_tokens("t_vault", &["gts1.abc".into()])
            .unwrap()
            .is_empty());
    }
}
