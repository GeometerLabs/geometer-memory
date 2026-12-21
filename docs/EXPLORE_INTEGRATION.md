# Controlled Exploration Integration (`geo-search` / `geo-replay`)

In the upstream `geometerdb` repository, `explore-tests/` provided a standalone verification crate running deterministic concurrency, erasure, and action-lifecycle exploration against in-memory SQLite `GeometerDb` instances using `geo-search` (DPOR / SleepSets) and `geo-replay` (witness minimization).

## Why `explore-tests` Is Not Inside This Workspace

`explore-tests` depended on private sibling path crates (`../../monorepo/crates/geo-contracts`, `geo-search`, `geo-replay`, `geo-workloads`). To keep `geometer-memory` 100% self-contained with **zero sibling path dependencies**, `explore-tests/` is intentionally omitted from this workspace.

## Scenarios Covered by Controlled Exploration

When integrating `geometer-memory` with an external `geometer-explore` / `geo-search` harness (such as `geometer-core`), exercise these fault and interleaving classes declared in [geometer.charter.json](../geometer.charter.json):

1. **Action Lifecycle Interleavings (`action_scenario`):**
   - Concurrent `prepare_action` followed by a live policy mutation (`put_fact` lowering a cap) before `commit_action`.
   - Duplicate dispatch and `timeout_after_effect` followed by fail-closed `reconcile_action` (`reconcile_first`).
   - Advisory vs. CAS-enforced external tool honesty verification via `geometerdb-verify`.
2. **Concurrent Erasure & Recall (`erasure_scenario`):**
   - Interleaved `recall`, `ingest`, and `forget` on the same subject verifying that once key-shredding and `ErasedSubjects` tombstoning commit, zero subject payloads leak through SQL, BM25, RLNG, or PPR paths.
   - Crash-restart recovery ensuring compacted segments and SQL tables preserve erasure invariants.
3. **Witness Minimization (`shrink_harness`):**
   - Any failing interleaving is minimized to a minimal deterministic seed and step trace replayable against `GeometerDb::open_in_memory()`.

## Running External Exploration Against `geometer-memory`

Create an out-of-tree workspace that references `geometer-memory` crates by path or Git dependency alongside `geo-search` and `geo-replay`:

```toml
[dependencies]
geometerdb-core = { path = "../geometer-memory/crates/geometerdb-core" }
geometerdb-verify = { path = "../geometer-memory/crates/geometerdb-verify", default-features = false }
geometerdb-storage = { path = "../geometer-memory/crates/geometerdb-storage" }
geometerdb-sql = { path = "../geometer-memory/crates/geometerdb-sql" }
geometerdb-index = { path = "../geometer-memory/crates/geometerdb-index" }
geometerdb-query = { path = "../geometer-memory/crates/geometerdb-query" }
memory-core = { path = "../geometer-memory/crates/memory-core" }
memory-query = { path = "../geometer-memory/crates/memory-query" }
```

This preserves strict offline reproducibility inside `geometer-memory` while enabling full G2 DPOR exploration in external test harnesses.
