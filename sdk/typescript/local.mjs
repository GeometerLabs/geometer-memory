// Loaded only by GeometerDB.local() and the CLI shim, never by the browser client.
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { accessSync, constants, mkdtempSync, realpathSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";

const CLI_SHIM_REALPATH = (() => {
  try {
    return realpathSync(fileURLToPath(new URL("./cli.mjs", import.meta.url)));
  } catch {
    return fileURLToPath(new URL("./cli.mjs", import.meta.url));
  }
})();

function findNativeOnPath(binBaseName = "geometerdb") {
  const pathEnv = process.env.PATH ?? "";
  const candidates =
    process.platform === "win32" ? [`${binBaseName}.exe`, binBaseName] : [binBaseName];
  for (const dir of pathEnv.split(delimiter)) {
    if (!dir) continue;
    for (const name of candidates) {
      const full = join(dir, name);
      try {
        accessSync(full, constants.X_OK);
        if (realpathSync(full) === CLI_SHIM_REALPATH) continue;
        return full;
      } catch {
        // Not executable or does not exist in this PATH entry.
      }
    }
  }
  return null;
}

/**
 * Resolve the native `geomem-mcp` command invocation (`{ command, prefixArgs }`).
 * Prefers a dedicated `geomem-mcp` binary when available, falling back cleanly to
 * `<geometerdb> mcp` so MCP clients work with either single-binary or split installs.
 */
export function mcpCommand(allowPath = true) {
  const mcpOverride = process.env.GEOMEM_MCP_BIN;
  if (mcpOverride) return { command: mcpOverride, prefixArgs: [] };

  const fromPathMcp = findNativeOnPath("geomem-mcp");
  if (fromPathMcp) return { command: fromPathMcp, prefixArgs: [] };

  const dbBin = binary(allowPath);
  return { command: dbBin, prefixArgs: ["mcp"] };
}

/**
 * Resolve the native `geometerdb` CLI binary path.
 *
 * Resolution order:
 * 1. `GEOMETER_MEMORY_BIN` or `GEOMETERDB_BIN` environment variable.
 * 2. Optional prebuilt platform binary package (`@geometer/memory-cli-*` or legacy `@geometer/geometerdb-cli-*`) if installed.
 * 3. A native `geometerdb` binary on `PATH` (skipping this package's own `cli.mjs` shim to prevent recursion).
 * 4. If `allowPath` is true (used by `GeometerDB.local()`), fall back to `"geometerdb"`.
 */
export function binary(allowPath = true) {
  const override = process.env.GEOMETER_MEMORY_BIN || process.env.GEOMETERDB_BIN;
  if (override) return override;

  const require = createRequire(import.meta.url);
  const platformPkgSuffix = `${process.platform}-${process.arch}/geometerdb`;
  for (const prefix of ["@geometer/memory-cli-", "@geometer/geometerdb-cli-"]) {
    try {
      return require.resolve(`${prefix}${platformPkgSuffix}`);
    } catch {
      // Optional native binary package not installed; continue resolution.
    }
  }

  const fromPath = findNativeOnPath();
  if (fromPath) return fromPath;
  if (allowPath) return "geometerdb";

  throw new Error(
    "Missing native Geometer Memory (`geometerdb`) CLI binary. " +
      "Install it from https://github.com/GeometerLabs/geometer-memory/releases " +
      "(or `cargo install --locked --path crates/geometerdb-cli`) and ensure `geometerdb` is on PATH, " +
      "or set GEOMETER_MEMORY_BIN / GEOMETERDB_BIN.",
  );
}

export async function start(path, command = binary()) {
  const token = randomBytes(32).toString("hex");
  const env = Object.fromEntries(Object.entries(process.env).filter(([k]) => !k.startsWith("GEOMETERDB_")));
  env.GEOMETERDB_TOKEN = token;
  const directory = path == null ? mkdtempSync(join(tmpdir(), "geometerdb-")) : null;
  const cleanup = () => {
    if (directory) rmSync(directory, { recursive: true, force: true });
  };
  let child;
  try {
    child = spawn(command, ["serve", "--db", path ?? join(directory, "local.db"), "--port", "0"],
                  { env, stdio: ["ignore", "pipe", "inherit"] });
  } catch (e) {
    cleanup();
    throw e;
  }
  const stop = () => { child.kill(); };
  process.once("exit", stop);
  const closed = new Promise(resolve => child.once("close", () => {
    process.off("exit", stop);
    cleanup();
    resolve();
  }));
  const close = async () => {
    if (child.exitCode === null && !child.killed) stop();
    await closed;
  };
  let timer;
  try {
    const url = await new Promise((resolve, reject) => {
      let output = "";
      timer = setTimeout(() => reject(new Error("GeometerDB startup timed out")), 15000);
      child.once("error", reject);
      child.once("exit", () => reject(new Error("GeometerDB stopped during startup")));
      child.stdout.on("data", chunk => {
        output = (output + chunk).slice(-4096);
        const match = /HTTP API:\s+(http:\/\/127\.0\.0\.1:\d+)\/v1\/health/.exec(output);
        if (match) resolve(match[1]);
      });
    });
    return { url, token, close };
  } catch (e) {
    await close();
    throw e;
  } finally {
    clearTimeout(timer);
  }
}
