import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { GeometerDB, ToolAborted, ToolUncertain } from "./geometerdb.mjs";
import { binary } from "./local.mjs";

test("binary() honors GEOMETER_MEMORY_BIN and GEOMETERDB_BIN and avoids self-shim recursion", () => {
  const savedMem = process.env.GEOMETER_MEMORY_BIN;
  const savedDb = process.env.GEOMETERDB_BIN;
  const savedPath = process.env.PATH;
  try {
    process.env.GEOMETER_MEMORY_BIN = "/opt/custom/geometer-memory-bin";
    process.env.GEOMETERDB_BIN = "/opt/custom/geometerdb-bin";
    assert.equal(binary(false), "/opt/custom/geometer-memory-bin");

    delete process.env.GEOMETER_MEMORY_BIN;
    assert.equal(binary(false), "/opt/custom/geometerdb-bin");

    delete process.env.GEOMETERDB_BIN;
    process.env.PATH = "";
    assert.equal(binary(true), "geometerdb");
    assert.throws(() => binary(false), /GEOMETER_MEMORY_BIN/);
  } finally {
    if (savedMem === undefined) delete process.env.GEOMETER_MEMORY_BIN;
    else process.env.GEOMETER_MEMORY_BIN = savedMem;
    if (savedDb === undefined) delete process.env.GEOMETERDB_BIN;
    else process.env.GEOMETERDB_BIN = savedDb;
    if (savedPath === undefined) delete process.env.PATH;
    else process.env.PATH = savedPath;
  }
});

test("cli.mjs reports a clean error when no native binary is installed", () => {
  const cliPath = fileURLToPath(new URL("./cli.mjs", import.meta.url));
  const env = { ...process.env, PATH: "" };
  delete env.GEOMETER_MEMORY_BIN;
  delete env.GEOMETERDB_BIN;
  const res = spawnSync(process.execPath, [cliPath, "--version"], { env, encoding: "utf8" });
  assert.equal(res.status, 1);
  assert.match(res.stderr, /Missing native Geometer Memory/);
});

test("local guard checks values, refuses retries and records timeouts", {skip: !process.env.GEOMETERDB_BIN && !process.env.GEOMETER_MEMORY_BIN}, async () => {
  const db = await GeometerDB.local();
  try {
    await db.set("limit",5000);
    await db.allow({agent:"support"});
    let calls=0;
    const write = () => String(++calls);
    const refund = db.guard({agent:"support", action:"refund", require:"amount <= limit"},write);
    for (const amount of [5001,"1",null,true,0.4]) await assert.rejects(refund({amount}), /RULE_DENIED/);
    assert.equal(calls,0);
    assert.equal((await refund({amount:5000})).outcome, "committed_unconditional_warning");
    const input={agent:"support",action:"refund",args:{amount:100},rules:[{arg:"amount",op:"lte",entity:"policy",predicate:"limit"}]};
    const once = {...input,idempotency_key:"transaction-1"};
    await db.execute(once,write);
    await assert.rejects(db.execute(once,write));
    assert.equal(calls,2);
    assert.equal((await db.execute(input,()=>{throw new ToolAborted("Known rejection")})).committed,false);
    await assert.rejects(db.execute(input,()=>{throw new Error("Network timeout")}), ToolUncertain);
  } finally { await db.close(); }
});
