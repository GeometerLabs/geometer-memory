# Architecture

Geometer Memory unifies the low-level **GeometerDB** verifiable database primitives (`geometerdb-*`) and the higher-level **Geometer Memory** epistemic, geometric, and privacy-aware engine crates (`memory-*`) inside a single self-contained Apache-2.0 Rust workspace with **zero external graph databases** and **zero sibling repository path dependencies**.

## Layered Crate Composition

Dependencies flow strictly upward. Lower kernels (`geometerdb-core`, `memory-core`) and standalone offline verifiers (`geometerdb-verify`, `memory-verify`) perform zero network, clock, or database I/O.

```text
                        ┌───────────────────────────────────────────────┐
                        │  Developer Surfaces: geometerdb,              │
                        │  geometerdb-cli, sdk/python, sdk/typescript   │
                        └───────────────────────┬───────────────────────┘
                                                │
           ┌────────────────────────────────────┴───────────────────────────────────┐
           │                       Query & Guard Orchestration                      │
           │   geometerdb-query  ◄───────────────────────────  memory-query         │
           │   (scoped recall, action prepare/commit/          (4-stage planner,    │
           │    reconcile, task merge, 7-table erasure)         Guarded Blocks,     │
           │                                                    ETC + RLNG hybrid)  │
           └───────────────┬──────────────────────┬────────────────────┬────────────┘
                           │                      │                    │
       ┌───────────────────▼──────────┐ ┌─────────▼──────────┐ ┌───────▼────────────┐
       │   SQL Persistence Layer      │ │   Indexing Layer   │ │   Storage & Crypto │
       │ geometerdb-sql               │ │ geometerdb-index   │ │ geometerdb-storage │
       │   (SQLite WAL / Postgres RLS)│ │   (BM25, AliasFst, │ │   (HKDF-SHA256 +   │
       │ memory-store-sql             │ │    ErasedSubjects) │ │    AES-256-GCM)    │
       │   (privacy modes & vault     │ │ memory-index       │ │ memory-storage     │
       │    blind-index tables)       │ │   (RLNG graph &    │ │   (Lorentz WAL,    │
       └───────────────┬──────────────┘ │    filter search)  │ │    mmap segments,  │
                       │                └─────────┬──────────┘ │    compaction)     │
                       │                          │            └───────┬────────────┘
                       └──────────────────────────┼────────────────────┘
                                                  │
                       ┌──────────────────────────▼──────────────────────────┐
                       │           Pure Deterministic Kernels                │
                       │  geometerdb-core  ◄──────────────  memory-core      │
                       │  (bitemporal EAVT, taxonomy cones, (guard, poison   │
                       │   agent ∩ user ACLs, authority,     detector, gtv1. │
                       │   PPR, O(1) snapshots, receipts)    & sealed rules) │
                       └─────────────────────────────────────────────────────┘

                       ┌─────────────────────────────────────────────────────┐
                       │      Isolated Zero-I/O Offline Verifiers            │
                       │  geometerdb-verify  ◄────────────  memory-verify    │
                       │  (JCS, Merkle roots, Ed25519,       (privacy-mode   │
                       │   CLI + WASM; zero DB/net deps)      enforcement)   │
                       └─────────────────────────────────────────────────────┘
```

## Zero External Graph-Database Dependencies

Traditional agent memory stacks depend on external graph databases with copyleft or source-available licences (e.g., Neo4j GPL, FalkorDB SSPL-1.0, SurrealDB BSL, XTDB/CozoDB MPL-2.0) and split authorization across disconnected stores. Geometer Memory eliminates external graph servers entirely:

1. **Vertical Hierarchy Spine (Exact Ultrametric Prefix Cones):** Supplied taxonomies (org charts, RBAC trees, product catalogs, policy hierarchies) compile into canonical byte-prefix codes (`taxonomy-prefix/v1`). Ancestry (`is_ancestor`, `within_branch`, `lca`) executes in $O(\text{depth})$ with zero false-positive permission inheritance.
2. **Horizontal Associative Recall (Pure-Rust PPR + BM25 + RLNG):** Multi-hop episodic associations run via deterministic pure-Rust Personalized PageRank (`geometerdb-core::ppr`), restart-hydrated Okapi BM25 and `AliasFst` (`geometerdb-index`), and optional Lorentz/RLNG radial-layered navigable graph traversal (`memory-storage`, `memory-index`) — all over embedded SQLite WAL or PostgreSQL with `FORCE ROW LEVEL SECURITY`.
3. **Permissive-Only Dependency Tree:** Enforced by [deny.toml](deny.toml) — only MIT, Apache-2.0, BSD-2/3-Clause, ISC, Zlib, BSL-1.0, CC0-1.0, Unicode, Unlicense, and 0BSD crates are permitted. Pure-Rust cryptography (`ed25519-dalek`, `sha2`, `hmac`, `hkdf`, `aes-gcm`, `zeroize`, `rustls`) avoids OpenSSL/C crypto bindings.

## Epistemic Planes, Guarded Actions, and Erasure

- **Four Planes (`world`, `experience`, `observation`, `opinion`):** Every fact carries its plane, authority rank, bitemporal intervals, and provenance hash. Writes pass through `memory-core::guard` and `memory-core::poison` before reaching storage.
- **Action Preconditions & Reconciliation:** Before a tool executes side effects, `prepare_action` pins the exact versions of required `world` facts and checks typed comparison rules. `commit_action` records whether the external tool performed an atomic version check (`cas_enforced`) or ran in advisory mode, and `reconcile_action` resolves timed-out dispatches fail-closed (`on_unknown_outcome: "reconcile_first"`).
- **Cryptographic + Physical Erasure:** Per-subject `HKDF-SHA256` / `AES-256-GCM` keys are shredded in `geometerdb-storage`, `ErasedSubjects` immediately masks live queries in `geometerdb-index` / `memory-index`, and compaction in `memory-storage` + SQL deletion in `geometerdb-sql` physically strips subject data before signing an `ErasureReceipt` with a zero-recall probe.

## Privacy Mode Interoperability & `geometer.envelope/1`

- **`standard-vpc`:** Full server-side SQL/BM25/RLNG/PPR with per-subject envelope encryption.
- **`trust-vault`:** Validates client-encrypted `gtv1.` envelopes and blind indexes originating from `geometer-privacy` (`@geometer/trust/vault`) so plaintext never touches the memory store.
- **`trust-sealed`:** Binds `ContextReceipt` records to hardware TEE attestation digests verified by `geometer-privacy`'s `trust-verify` (AMD SEV-SNP / Intel TDX).
- **Offline Proof Envelopes:** Signed receipts (`geometer-memory-attest/1`) embed cleanly into `geometer.envelope/1` (`profile: "memory"`) and are verified offline by `geometerdb-verify` and `memory-verify` without trusting the server that generated them.

## Boundary with `geometer-enterprise`

This Apache-2.0 repository contains the complete embedded engine, epistemic/geometric crates, SDKs, CLI, and offline verifiers. Enterprise-only operational layers — multi-tenant OIDC/SAML SSO, HTTP/gRPC control-plane server (`memory-server`), enterprise admin console, connector fleet, and commercial licence issuance — remain outside this repository in `geometer-enterprise`.
