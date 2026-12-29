// Purpose: Standalone `geomem-mcp` stdio MCP (Model Context Protocol) binary entrypoint.
// Why:     Allows developers to configure Claude Desktop, Claude Code, Cursor, or Antigravity
//          directly with `geomem-mcp --db <path> --agent <id>` without passing subcommands.
// Architectural layer: crates/geometerdb-cli (standalone MCP binary entry point).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use geometerdb_cli::{mcp, open_session_db};

/// Standalone Geometer Memory MCP server (`geomem-mcp`).
#[derive(Debug, Parser)]
#[command(
    name = "geomem-mcp",
    version,
    about = "Standalone stdio MCP server for Geometer Memory — epistemic agent memory, policy-pinned actions, procedural memory, and signed receipts."
)]
struct GeomemMcpCli {
    /// Path to the local SQLite WAL database file (ignored when `--postgres-url` is set).
    #[arg(long, default_value = "./geometer.db")]
    db: PathBuf,
    /// Optional PostgreSQL connection URL (overrides `--db` SQLite path when set).
    #[arg(long = "postgres-url", env = "GEOMETERDB_POSTGRES_URL")]
    postgres_url: Option<String>,
    /// Active tenant identifier.
    #[arg(long, default_value = "default")]
    tenant: String,
    /// Bind agent calls strictly to this principal identity (unforgeable by MCP tool arguments).
    #[arg(long, default_value = "support_bot")]
    agent: String,
    /// Seed an isolated disposable in-memory showcase database on startup.
    #[arg(long, default_value_t = false)]
    demo: bool,
    /// Expose trusted administrative tools (world fact writes, ACL grants, procedure approvals, erasure).
    /// Never give this profile to an untrusted agent.
    #[arg(long, default_value_t = false)]
    admin: bool,
}

fn main() -> ExitCode {
    let cli = GeomemMcpCli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: GeomemMcpCli) -> Result<(), String> {
    let (db, _) = open_session_db(&cli.db, cli.postgres_url.as_deref(), &cli.tenant, cli.demo)?;
    mcp::run_mcp_stdio(db, &cli.agent, cli.admin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geomem_mcp_cli_parses_standard_flags() {
        let cli = GeomemMcpCli::try_parse_from([
            "geomem-mcp",
            "--db",
            "local.db",
            "--agent",
            "billing_agent",
            "--tenant",
            "acme",
        ])
        .expect("parse geomem-mcp args");
        assert_eq!(cli.db, PathBuf::from("local.db"));
        assert_eq!(cli.agent, "billing_agent");
        assert_eq!(cli.tenant, "acme");
        assert!(!cli.admin);
        assert!(!cli.demo);
    }
}
