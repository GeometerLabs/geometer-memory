// Purpose: Shared library target for `geometerdb-cli` binaries (`geometerdb` and `geomem-mcp`),
//          exporting the MCP server, HTTP Studio server, demos, starters, and session openers.
// Why:     Allows the standalone `geomem-mcp` binary and the full `geometerdb` CLI binary to
//          share identical fail-closed storage, ACL, and MCP logic without duplicate compilation.
// Architectural layer: crates/geometerdb-cli (shared binary support library).

pub mod bench_scoped;
pub mod demo;
pub mod mcp;
pub mod scenarios;
pub mod serve;
pub mod showcase;
pub mod starters;
pub mod workbench;

use std::path::Path;

/// Open a tenant-scoped `GeometerDb` backed by SQLite (default) or PostgreSQL when
/// `postgres_url` is provided.
pub fn open_facade_db(
    db_path: &Path,
    postgres_url: Option<&str>,
    tenant: &str,
) -> Result<(geometerdb::GeometerDb, String), String> {
    let (base, backend) = match postgres_url {
        Some(url) => (
            geometerdb::GeometerDb::open_postgres(url).map_err(|e| e.to_string())?,
            "postgres".to_string(),
        ),
        None => (
            geometerdb::GeometerDb::open(db_path).map_err(|e| e.to_string())?,
            "sqlite".to_string(),
        ),
    };
    let scoped = if tenant == base.tenant_id() {
        base
    } else {
        base.tenant(tenant).map_err(|e| e.to_string())?
    };
    Ok((scoped, backend))
}

/// Open a session database for `geometerdb serve`, `geometerdb mcp`, or standalone `geomem-mcp`.
/// When `demo` is true, creates a disposable in-memory database pre-seeded with the showcase.
pub fn open_session_db(
    path: &Path,
    postgres_url: Option<&str>,
    tenant: &str,
    demo: bool,
) -> Result<(geometerdb::GeometerDb, String), String> {
    if !demo {
        return open_facade_db(path, postgres_url, tenant);
    }
    let db = geometerdb::GeometerDb::in_memory().map_err(|e| e.to_string())?;
    eprintln!("{}", showcase::seed_interactive_showcase(&db)?);
    db.allow("support_418")
        .in_branch("india_retail")
        .for_customer("cust_418")
        .save()
        .map_err(|e| e.to_string())?;
    db.put_fact("finance", "margin_target", serde_json::json!(15))
        .in_branch("finance")
        .save()
        .map_err(|e| e.to_string())?;
    db.allow("finance_bot")
        .in_branch("finance")
        .save()
        .map_err(|e| e.to_string())?;
    Ok((db, "sqlite".into()))
}
