# Provenance

This document records the exact upstream source repositories and Git commits from which `geometer-memory` (Apache-2.0) was assembled.

## Source Commits

| Upstream Repository | Exact Source Commit | Extracted Artifacts |
| :--- | :--- | :--- |
| `geometerdb` | `736f85fce6` | `crates/geometerdb-*` (all 8 crates: `geometerdb-core`, `geometerdb-verify`, `geometerdb-storage`, `geometerdb-sql`, `geometerdb-index`, `geometerdb-query`, `geometerdb`, `geometerdb-cli`)<br>`sdk/python/`, `sdk/typescript/`, `examples/`, `bench/db/` (from `geometerdb/bench/`)<br>`Dockerfile`, `action.yml`, `Makefile`<br>`scripts/check-open-source-boundary.sh`, `scripts/check-core-purity.sh`, `scripts/check-verify-isolation.sh`, `scripts/test-clients.sh`<br>`docs/`, `deny.toml`, `LICENSE`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md` |
| `memory` | `ea9102b4f8` | `crates/memory-core`, `crates/memory-verify`, `crates/memory-storage`, `crates/memory-store-sql`, `crates/memory-index`, `crates/memory-query`<br>`python/geomem/` (taxonomy compiler, extractor, 5-tier grounder, validators, importers, and tests)<br>`scenarios/` (end-to-end poisoning, crash, isolation, erasure & privacy verification harness)<br>`bench/memory/` (from `memory/bench/`, including `poison-suite/` fixtures and runner)<br>`vectors/` (superset including `taxonomy-prefix/`, `vault-gtv1/`, and signed receipt/manifest/chain test vectors) |

## Intentional Exclusions

- **`geometerdb/explore-tests/`:** Excluded from the standalone workspace because it depends on sibling `../../monorepo` exploration crates; integration instructions are documented in [docs/EXPLORE_INTEGRATION.md](docs/EXPLORE_INTEGRATION.md).
- **`memory/crates/memory-server`, `memory/crates/memory-cli`, `memory/tools/` (commercial licence tooling), `memory/deploy/`, `memory/web/`:** Enterprise-only operational server, OIDC/SAML SSO, admin console, and licence tooling remain outside this Apache-2.0 module in `geometer-enterprise`.
- **Build artifacts:** Zero `target/`, `node_modules/`, `.venv/`, `dist/`, or `__pycache__/` directories were carried over.

## Modifications Made During Unification

1. Created a unified Apache-2.0 root `Cargo.toml` combining all 14 `geometerdb-*` and `memory-*` crates with local workspace path dependencies (`crates/*`) and zero sibling path dependencies.
2. Renamed `crates/memory-verify/examples/gen_vectors.rs` to `gen_memory_vectors.rs` to eliminate a Cargo example output filename collision with `crates/geometerdb-verify/examples/gen_vectors.rs`.
3. Updated doc comments in `crates/memory-core/src/privacy.rs` and `python/geomem/src/geomem/{etc,ground}/*.py` to remove relative sibling-repository paths, and set `python/geomem/pyproject.toml` license metadata to `Apache-2.0`.
4. Adapted `Dockerfile`, `action.yml`, and `Makefile` from `geometerdb` to target the unified `geometer-memory` workspace paths and available scripts/benchmarks.
5. Authored `geometer.charter.json` (`geometer.charter/1`), `README.md`, `ARCHITECTURE.md`, `NOTICE`, `PROVENANCE.md`, `docs/EXPLORE_INTEGRATION.md`, and `.gitignore`.

## Test Fixture & Key Safety Notice

All test keys, seeds (e.g., Ed25519 `[0x42u8; 32]`), and fixtures under `vectors/` and crate tests are synthetic constants for deterministic offline verification and must never be used in production.
