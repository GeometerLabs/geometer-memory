#!/usr/bin/env node
// Purpose: Node CLI shim forwarding `geometer-memory`, `geometerdb`, and `geomem-mcp` npm bin
//          invocations to the native Rust binary without recursion or extra dependencies.
// Why:     Allows developers to launch `npx geomem-mcp --db <path> --agent <id>` or `geometerdb`
//          directly from Claude Desktop, Claude Code, Cursor, and Antigravity configs.

import { spawn } from "node:child_process";
import { basename } from "node:path";
import { binary, mcpCommand } from "./local.mjs";

const invokedAs = basename(process.argv[1] ?? "").toLowerCase();
const isMcpAlias = invokedAs.startsWith("geomem-mcp");

let command;
let prefixArgs = [];
try {
  if (isMcpAlias) {
    ({ command, prefixArgs } = mcpCommand(false));
  } else {
    command = binary(false);
  }
} catch (err) {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
}

const child = spawn(command, [...prefixArgs, ...process.argv.slice(2)], { stdio: "inherit" });
for (const signal of ["SIGTERM", "SIGINT"]) process.on(signal, () => child.kill(signal));
child.on("error", (e) => {
  console.error(e.message);
  process.exitCode = 1;
});
child.on("exit", (code) => {
  process.exitCode = code ?? 1;
});
