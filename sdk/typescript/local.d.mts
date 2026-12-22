/** Resolve the native `geometerdb` CLI binary path. */
export function binary(allowPath?: boolean): string;

/** Spawn a local `geometerdb serve` process on an ephemeral localhost port. */
export function start(path?: string, command?: string): Promise<{
  url: string;
  token: string;
  close: () => Promise<void>;
}>;
