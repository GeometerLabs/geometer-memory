// Purpose: Public exports for `memory-store-sql` — open 17-table `geometerdb-sql` engine plus
//          proprietary 2-table Geometer Trust privacy & blind-index persistence (`privacy_store`).
// Architectural layer: crates/memory-store-sql.

pub mod privacy_store;

pub use geometerdb_sql::{
    apply_postgres_migrations, bind_tenant_local, models, pg, prefix_hex_range, quarantine,
    schema, store, validate_taxonomy_promotion, ActionCommitTxOutcome, ActionReconcileTxOutcome,
    AuditChainEntry, FactQueryFilter, GeometerSqlStore, GeometerSqlStore as MemorySqlStore,
    PostgresPoolConfig, PostgresPoolStats, PostgresSslMode, PostgresStore, PreparedActionStatus,
    PromotionOutcome, ProposedFactSpec, QuarantineError, QuarantineItem, QuarantineKind,
    QuarantineStatus, ScopedFactQuery, SnapshotState, StoreError, StoredAclGrant,
    StoredActionCommit, StoredAgentTask, StoredEdge, StoredEntity, StoredEpisode, StoredExperience,
    StoredFact, StoredPreparedAction, StoredTaskProposal, StoredTaxonomy, SubjectKeyRecord,
    SubjectKeyStatus, SubjectResidualCounts, SyncPostgresStore, TaskMergeItemWrite,
    TenantFreshnessToken, LATEST_SCHEMA_VERSION, POSTGRES_MIGRATIONS, SQLITE_SCHEMA_SQL,
};

pub use privacy_store::{
    promote_quarantine_item, reject_quarantine_item, MemoryPrivacySqlStore, SqliteStore,
    TenantPrivacyRecord, MEMORY_PRIVACY_POSTGRES_DDL, MEMORY_PRIVACY_SQLITE_DDL,
};

/// Canonical list of all 19 tenant-scoped tables in Geometer Memory (17 open GeometerDB tables
/// + 2 proprietary Geometer Trust tables: `tenant_privacy_modes` and `vault_blind_indexes`).
pub const ALL_TENANT_TABLES: [&str; 19] = [
    "taxonomies",
    "acl_grants",
    "entities",
    "facts_eavt",
    "associative_edges",
    "experience_log",
    "episodes",
    "quarantine",
    "subject_keys",
    "audit_chain",
    "tenant_privacy_modes",
    "vault_blind_indexes",
    "acl_revisions",
    "snapshot_buckets",
    "snapshot_log",
    "action_commits",
    "prepared_actions",
    "agent_tasks",
    "task_proposals",
];

/// Full 19-table PostgreSQL schema + mandatory `FORCE ROW LEVEL SECURITY` migration SQL
/// (loaded verbatim from `migrations/0001_init_postgres_rls.sql`).
pub const POSTGRES_SCHEMA_SQL: &str = include_str!("../migrations/0001_init_postgres_rls.sql");
