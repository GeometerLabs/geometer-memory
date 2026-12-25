# Geometer Memory

**Give AI agents epistemic memory they can safely act on — with policy pinning, four isolated truth planes, verifiable DPDP/GDPR erasure, and offline-verifiable proofs.**

Geometer Memory unifies **GeometerDB** (the developer-ergonomic embedded database, tool-guard SDKs, and CLI) with **Geometer Memory's open epistemic, geometric indexing, and offline verification crates** inside one pure-Rust, Apache-2.0 workspace — with **zero external graph-database dependencies** and **zero copyleft/source-available traps**.

- **License:** [Apache-2.0](LICENSE)
- **Charter:** [geometer.charter.json](geometer.charter.json) (`geometer.charter/1`)
- **Architecture:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Provenance:** [PROVENANCE.md](PROVENANCE.md)

---

## 10-Line Tool Guard Quickstart

Keep authoritative business rules separate from chat history. Pin policy versions before a tool executes, refuse stale or unauthorized actions before side effects happen, and emit an `Ed25519`-signed receipt for every recall and action.

### Python (`sdk/python`)

```python
from geometerdb import GeometerDB, GeometerDBError

with GeometerDB.local() as db:
    db.set("refund_limit", 5000)
    db.allow("support_bot")

    @db.guard(agent="support_bot", require="amount <= refund_limit")
    def refund(amount):
        return "simulated_transaction_1"

    print(refund(2500).verdict)   # ALLOW + signed ActionReceipt
    refund(5001)                  # raises GeometerDBError (RULE_DENIED before refund runs)
```

Run directly from a checkout: `PYTHONPATH=sdk/python python3 examples/python_agent.py`.

### TypeScript / JavaScript (`@geometer/memory` — `sdk/typescript`)

Install via npm (`npm install @geometer/memory`; see [sdk/typescript/README.md](sdk/typescript/README.md) including migration from legacy unscoped `geometerdb`), or import directly from a checkout:

```ts
import { GeometerDB } from "@geometer/memory";

const db = await GeometerDB.local();
try {
  await db.set("refund_limit", 5000);
  await db.allow({ agent: "support_bot" });
  const refund = db.guard(
    { agent: "support_bot", action: "refund", require: "amount <= refund_limit" },
    () => "simulated_transaction_1",
  );
  console.log((await refund({ amount: 2500 })).verdict);
} finally {
  await db.close();
}
```

Run directly from a checkout: `node --experimental-strip-types examples/ts_agent.ts`.

### Embedded Rust (`crates/geometerdb` & `crates/memory-query`)

```rust
use geometerdb::prelude::*;

let db = GeometerDb::open_in_memory()?;
db.put_fact("billing", "customer_418", "refund_limit", "5000")?;
db.grant_branch("support_bot", "billing")?;
let recall = db.recall_scoped("support_bot", "refund limit", 10)?;
assert!(recall.receipt.verify_offline(&db.public_key()).is_ok());
```

Or run the bundled examples and CLI:

```sh
cargo run -p geometerdb --example quickstart
cargo run -p geometerdb --example stale_policy_guard
cargo run -p geometerdb-cli -- demo
```

---

## Four Epistemic Planes & Authority Lattice

Instead of collapsing policies, chat transcripts, and agent hypotheses into one mutable vector store, Geometer Memory partitions every bitemporal EAVT fact (`[valid_from, valid_to) × [recorded_at, superseded_at)`) across four explicit epistemic planes:

| Plane | What Lives Here | Who May Write |
| --- | --- | --- |
| **`world`** | Authoritative business rules, policies, system-of-record facts | Supplied systems & human-approved promotions only (`authority >= 3`) |
| **`experience`** | Immutable log of agent actions, tool outcomes, approvals, Guard refusals | Deterministic runtime logger |
| **`observation`** | Provenance-bound entity and episode rollups recomputable from `world` + `experience` | Deterministic compilers / rollups |
| **`opinion`** | Confidence-scored hypotheses, user preferences, agent working notes | Agents & untrusted extractors (strictly isolated from `world`) |

- **Authority lattice:** `supplied (4) > human_approved (3) > deterministic_rule (2) > extracted_proposed (1) > user_claim / agent_note (0)`. Untrusted inputs can never overwrite `world` facts or mutate protected namespaces (`pricing.*`, `billing.*`, `rbac.*`, `taxonomy.*`).
- **`agent ∩ user` intersection ACLs:** Hierarchical taxonomy prefix cones (`explicit Deny > inherited Allow > default Deny`) combined with mandatory intersection delegation ensure an agent acting on behalf of a user never exceeds either party's permissions.
- **Pre-walk Read Guard:** Enforces tenant isolation, branch ACLs, subject scoping, bitemporal `as_of` windows, and atomic erasure masks *before* SQL, BM25, RLNG, or Personalized PageRank (PPR) traversal executes.

---

## Verifiable DPDP / GDPR Erasure

Right-to-erasure requests (`forget`) execute a two-phase cryptographic and physical purge rather than soft-delete flags:

1. **Cryptographic key-shredding (`geometerdb-storage`):** Destroys the subject's per-subject `HKDF-SHA256` / `AES-256-GCM` key material so ciphertext is permanently unreadable.
2. **Physical compaction & tombstone mask (`memory-storage`, `geometerdb-sql`, `geometerdb-index`, `memory-index`):** Immediately masks the subject via the atomic `ErasedSubjects` tombstone bitset, purges hot buffers/BM25/SQL tables, and rewrites columnar/LSM segments to physically strip tombstoned rows.
3. **Signed `ErasureReceipt` + zero-recall probe:** Emits an `Ed25519`-signed attestation (`geometer-memory-attest/1`) paired with a post-erasure zero-recall probe (`residual_payload_count == 0`) verifiable completely offline.

> **Honest boundary:** Local key-shredding and compaction cannot erase cold offline backups or external downstream replicas unless those backups are wrapped under the same KMS key lifecycle.

---

## `geometer.envelope/1` Proof Emission & Offline Verification

Every `recall`, guarded `action`, `snapshot`, and `erasure` operation emits canonical JCS-encoded, `Ed25519`-signed receipts (`geometer-memory-attest/1`) containing the deterministic `memory_snapshot_id` Merkle root, active privacy mode (`standard-vpc`, `trust-vault`, `trust-sealed`), exact fact digests, validity windows, and provenance hashes.

Receipts compose directly with the Geometer Open Standard **`geometer.envelope/1`** (`profile: "memory"`):

```json
{
  "spec": "geometer.envelope/1",
  "profile": "memory",
  "assurance_level": "G4",
  "charter": {
    "id": "geometer.memory/epistemic-policy-and-erasure",
    "version": "0.1.0",
    "digest": "sha256:..."
  },
  "signature_suite": "ed25519",
  "extensions": {
    "schema_version": "geometer-memory-attest/1",
    "receipt_kind": "context_receipt | action_receipt | erasure_receipt | snapshot_manifest",
    "memory_snapshot_id": "sha256:..."
  }
}
```

Verify any receipt, snapshot manifest, erasure attestation, or receipt chain completely offline with zero network, storage, or database dependencies:

```sh
cargo run -p geometerdb-verify -- --help
cargo run -p memory-verify -- --help
```

---

## Workspace Layout

| Path | Role |
| --- | --- |
| `crates/geometerdb-core` | Pure deterministic kernel: bitemporal EAVT, taxonomy prefix cones, `agent ∩ user` ACLs, authority lattice, O(1) incremental snapshots, Ed25519 receipts |
| `crates/geometerdb-verify` | Standalone zero-I/O offline verifier (CLI + WASM-ready) |
| `crates/geometerdb-storage` | Pure-Rust per-subject `HKDF-SHA256` + `AES-256-GCM` envelope encryption & key-shredding |
| `crates/geometerdb-sql` | Interchangeable SQLite WAL and PostgreSQL (`FORCE ROW LEVEL SECURITY`, `rustls` TLS) store with ordered `v1 -> v4` migrations |
| `crates/geometerdb-index` | Pure-Rust Okapi BM25 inverted index, `AliasFst`, and atomic `ErasedSubjects` tombstone mask |
| `crates/geometerdb-query` | Scoped recall planner, durable `prepare_action` / `commit_action` / `reconcile_action`, task proposals, and 7-table erasure |
| `crates/geometerdb` | Ergonomic top-level Rust facade (`geometerdb::prelude::*`) |
| `crates/geometerdb-cli` | `geometerdb` developer CLI (`demo`, `serve`, `mcp`, `test`, `bench`) |
| `crates/memory-core` | Epistemic memory kernel re-exporting `geometerdb-core` + `guard`, `poison` detector, `bracket` (phenomenological bracketing & outlier-preserving lived-friction extractor), `privacy` (`gtv1.` / sealed attestation validation), and `setup_draft` |
| `crates/memory-verify` | Standalone zero-I/O offline verifier wrapping `geometerdb-verify` with privacy-mode policy checks (CLI + WASM) |
| `crates/memory-storage` | Pure-Rust Lorentz `c=1.0` storage engine, WAL, mmap segments, physical erasure compaction, and columnar snapshot manifests |
| `crates/memory-store-sql` | Privacy-mode and Vault blind-index SQL tables layered over `geometerdb-sql` |
| `crates/memory-index` | RLNG radial-layered navigable graph index & filter-aware hyperbolic traversal layered over `geometerdb-index` |
| `crates/memory-query` | Unified 4-stage retrieval planner, Guarded Memory Blocks, hyperbolic/ETC hierarchy operators, and `MemoryEngine` |
| `sdk/python` | Python SDK with `@db.guard(...)` decorator and local process lifecycle |
| `sdk/typescript` | `@geometer/memory` TypeScript / Node.js ESM SDK with `db.guard(...)` wrapper ([README](sdk/typescript/README.md)) |
| `python/geomem` | Clean-room Python 3.12+ taxonomy compiler (Sarkar/Lorentz ETC), single-pass extractor, 5-tier grounder, structural validators, and migration importers (`geomem`) |
| `scenarios/` | Headless zero-dependency Python 3 end-to-end verification suite (`run_scenarios.py`) covering poisoning, self-edit attacks, PPR isolation, bitemporal replay, erasure, and privacy-mode checks |
| `bench/` | Reproducible benchmarks: `bench/db/scoped-read/` (SQLite WAL & PostgreSQL RLS scoped-read results) and `bench/memory/poison-suite/` (poisoning, multi-hop PPR, bitemporal & erasure suite) |
| `examples/` | Runnable Python/TypeScript agents, MCP config, CSV/JSON fixtures, and tool-guard recipes |
| `vectors/` | Shared cross-language golden vectors (`taxonomy-prefix/v1`, `vault-gtv1`, and signed receipts) |
| `Dockerfile`, `action.yml`, `Makefile` | Reproducible non-root container build for `geometerdb`, composite GitHub Action for CI policy checks, and workspace task runner |

---

## Verification & Testing

Run the full workspace test suite offline:

```sh
CARGO_NET_OFFLINE=true cargo test --workspace
```

Check open-source boundary hygiene and offline benchmark fixture schema:

```sh
./scripts/check-open-source-boundary.sh
python3 bench/memory/poison-suite/run_bench.py --validate-fixtures
```

Run workspace gates via `Makefile`, build the container via `Dockerfile`, or run disposable CI policy checks with `action.yml`:

```sh
make gates
docker build -t geometer-memory .
```

For controlled concurrency, erasure, and action-lifecycle exploration (`geo-search` / `geo-replay`), see [docs/EXPLORE_INTEGRATION.md](docs/EXPLORE_INTEGRATION.md).
