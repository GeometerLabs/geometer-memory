// Purpose: TypeScript declarations for `@geometer/memory/local` process and CLI launchers.
// Why:     Provides static typing for native binary resolution (`binary`, `mcpCommand`) and local `geometerdb serve` startup.

/** Resolve the native `geometerdb` CLI binary path. */
export function binary(allowPath?: boolean): string;

/** Resolve the native `geomem-mcp` command invocation (`command` + `prefixArgs`). */
export function mcpCommand(allowPath?: boolean): {
  command: string;
  prefixArgs: string[];
};

/** Spawn a local `geometerdb serve` process on an ephemeral localhost port. */
export function start(path?: string, command?: string): Promise<{
  url: string;
  token: string;
  close: () => Promise<void>;
}>;
