# `@geometer/memory`

Zero-dependency TypeScript & Node.js ESM SDK for **Geometer Memory** and **GeometerDB** — epistemic agent memory, policy-pinned tool guards, Vercel AI SDK tools & middleware, standalone `geomem-mcp` shim, verifiable DPDP/GDPR erasure, and offline-verifiable `Ed25519` receipts.

- **Homepage:** <https://memory.geometer.dev>
- **Repository:** <https://github.com/GeometerLabs/geometer-memory>
- **License:** Apache-2.0

---

## Installation

```sh
npm install @geometer/memory
```

Requires **Node.js >= 18** (uses native `fetch` with zero runtime dependencies; also works in Deno, Bun, and modern browsers when connecting to a remote `geometerdb serve` endpoint).

---

## Quickstart

### Guarded Local Mode (`GeometerDB.local()`)

Spawns an isolated local `geometerdb serve` process (requires the native `geometerdb` CLI binary on `PATH` or via `GEOMETER_MEMORY_BIN` / `GEOMETERDB_BIN`):

```ts
import { GeometerDB } from "@geometer/memory";

const db = await GeometerDB.local();
try {
  await db.set("refund_limit", 5000);
  await db.allow({ agent: "support_bot" });

  const refund = db.guard(
    { agent: "support_bot", action: "refund", require: "amount <= refund_limit" },
    ({ amount }) => `tx_refund_${amount}`,
  );

  const receipt = await refund({ amount: 2500 });
  console.log(receipt.verdict); // ALLOW + signed ActionReceipt
} finally {
  await db.close();
}
```

### Vercel AI SDK Integration (`@geometer/memory/vercel-ai`)

Zero-dependency tools and `LanguageModelV1`/`V2` middleware enforcing **remembering ≠ permission to act**, epistemic write guards, bounded provenance-tagged injection, cross-user / expired fact filtering, and signed `ContextReceipt` callbacks:

```ts
import { GeometerDB } from "@geometer/memory";
import {
  createGeometerMemoryMiddleware,
  createGeometerMemoryTools,
} from "@geometer/memory/vercel-ai";

const db = new GeometerDB({
  url: "http://127.0.0.1:7432",
  token: process.env.GEOMETERDB_TOKEN,
});

const memoryTools = createGeometerMemoryTools(db, {
  agentId: "support_bot",
  userId: "cust_418",
  namespace: "india_retail",
  onContextReceipt: (receipt, meta) => {
    console.log("Signed recall receipt:", meta.tool, receipt);
  },
});

const memoryMiddleware = createGeometerMemoryMiddleware(db, {
  agentId: "support_bot",
  userId: "cust_418",
  namespace: "india_retail",
  maxContextChars: 4000,
  onContextReceipt: (receipt, meta) => {
    console.log("Injected facts:", meta.injectedFactIds, receipt);
  },
});
```

### Standalone MCP Server (`geomem-mcp`)

Configure Claude Desktop, Claude Code, Cursor, or Antigravity to spawn `geomem-mcp` directly:

```json
{
  "mcpServers": {
    "geometer-memory": {
      "command": "geomem-mcp",
      "args": ["--db", "./geometer.db", "--agent", "support_bot"]
    }
  }
}
```

### Remote HTTP Mode

Connect to any running `geometerdb serve` instance without needing a local binary:

```ts
import { GeometerDB } from "@geometer/memory";

const db = new GeometerDB({
  url: "http://127.0.0.1:7432",
  token: process.env.GEOMETERDB_TOKEN,
});

const status = await db.status();
console.log(status.active_facts, status.snapshot_root);
```

---

## Exports & CLI Shims

| Entry Point | Purpose |
| --- | --- |
| `@geometer/memory` | `GeometerDB`, `GeometerDBError`, `ToolAborted`, `ToolUncertain`, and full TypeScript definitions |
| `@geometer/memory/local` | Node-only local process launcher (`start`, `binary`, `mcpCommand`) |
| `@geometer/memory/vercel-ai` | Zero-dependency Vercel AI SDK tools (`createGeometerMemoryTools`) and middleware (`createGeometerMemoryMiddleware`) |

This package exposes `geomem-mcp`, `geometer-memory`, and the backwards-compatible `geometerdb` CLI shims (`bin`), which delegate to your installed native `geomem-mcp` / `geometerdb` binary:

- Install from GitHub Releases: <https://github.com/GeometerLabs/geometer-memory/releases>
- Or build from source: `cargo install --locked --path crates/geometerdb-cli`
- Or override explicitly with `GEOMEM_MCP_BIN`, `GEOMETER_MEMORY_BIN`, or `GEOMETERDB_BIN`

---

## Migrating from Unscoped `geometerdb` (`0.1.x`) to `@geometer/memory` (`0.2.0`)

In `0.2.0`, the legacy unscoped `geometerdb` npm package was unified under the scoped `@geometer/memory` package to align with Geometer Memory's Apache-2.0 workspace.

All exported symbols (`GeometerDB`, `GeometerDBError`, `ToolAborted`, `ToolUncertain`), REST endpoints, `geometerdb` CLI alias, and `GEOMETERDB_BIN` environment variable remain backwards-compatible:

```sh
npm uninstall geometerdb
npm install @geometer/memory
```

```diff
- import { GeometerDB, GeometerDBError } from "geometerdb";
+ import { GeometerDB, GeometerDBError } from "@geometer/memory";
```

---

## Development & Offline Testing

```sh
npm test
```

To include the live local-process guard test (`test_local.mjs`), build the CLI binary from the workspace root and pass `GEOMETERDB_BIN` (or `GEOMETER_MEMORY_BIN`):

```sh
cargo build --offline -p geometerdb-cli
GEOMETERDB_BIN=../../target/debug/geometerdb npm test
```
