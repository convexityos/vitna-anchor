// Native C JSON Schema constrained decoding end-to-end tests.
//
// Exercises response_format.type = "json_schema" (Chat and Completions) and
// text.format.type = "json_schema" (Responses API), verifying strict schema
// adherence, $ref/$defs, nullable anyOf, streaming parity, mask-cache parity,
// and fail-closed 400 validation on unsupported or unsatisfiable schemas.

import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { keepStderr } from "./server-stderr.mjs";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const EXE = process.platform === "win32" ? ".exe" : "";
const engine = [
  process.env.VITNA_ENGINE,
  here(`../engine/vitna-anchor${EXE}`),
  here(`../engine/build/Release/vitna-anchor${EXE}`),
  here(`../engine/build/vitna-anchor${EXE}`),
].filter(Boolean).find((p) => existsSync(p));
const modelDir = process.env.ANCHOR_MODEL_DIR || here("../models/smollm2-135m/");
const missing = !engine
  ? "no built engine found"
  : !existsSync(join(modelDir, "model.safetensors"))
    ? `no model in ${modelDir}; run node scripts/fetch-model.mjs`
    : null;
const JS = { skip: process.env.VITNA_REQUIRE_REFERENCE === "1" ? false : missing ?? false };
const DEVICE = process.env.VITNA_DEVICE ?? "";
assert.ok(["", "cpu", "cuda"].includes(DEVICE), `VITNA_DEVICE must be cpu or cuda, not ${DEVICE}`);
const onDevice = DEVICE ? ["--device", DEVICE] : [];

const servers = {};

function start(args, env = {}) {
  const child = spawn(engine, ["serve", "--model", modelDir, "--port", "0", "--ctx", "1024", ...onDevice, ...args], {
    stdio: ["ignore", "pipe", "pipe"],
    env: { ...process.env, ...env },
  });
  const server = { child, stdout: "", stderr: "" };
  child.stderr.on("data", (chunk) => (server.stderr += chunk));
  keepStderr(child, env);
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error(`the server did not start: ${server.stdout}${server.stderr}`));
    }, 30_000);
    child.stdout.on("data", (chunk) => {
      server.stdout += chunk;
      const m = server.stdout.match(/listening on (http:\/\/127\.0\.0\.1:\d+)/);
      if (m && !server.base) {
        clearTimeout(timer);
        server.base = m[1];
        resolve(server);
      }
    });
    child.on("close", (code) => reject(new Error(`the server exited with ${code}: ${server.stdout}${server.stderr}`)));
  });
}

async function post(name, path, body) {
  const res = await fetch(servers[name].base + path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  const text = await res.text();
  return { status: res.status, text, json: JSON.parse(text) };
}

before(async () => {
  if (JS.skip) return;
  assert.ok(!missing, missing ?? "");
  servers.cached = await start(["--parallel", "2"]);
  servers.anew = await start(["--parallel", "1"], { VITNA_TEST_NO_MASK_CACHE: "1" });
});

after(() => {
  for (const s of Object.values(servers)) s.child.kill();
});

test("json_schema constrains Chat output to exact schema with required keys, enum, integer, and bounded array", JS, async () => {
  const schema = {
    type: "object",
    properties: {
      city: { type: "string", minLength: 1, maxLength: 16 },
      score: { type: "integer" },
      tier: { enum: ["gold", "silver", "bronze"] },
      active: { type: "boolean" },
      tags: { type: "array", items: { type: "string", minLength: 1, maxLength: 8 }, minItems: 1, maxItems: 2 },
    },
    required: ["city", "score", "tier", "active", "tags"],
    additionalProperties: false,
  };

  const r = await post("cached", "/v1/chat/completions", {
    messages: [{ role: "user", content: "Return a JSON object describing Paris with city, score, tier, active, and tags." }],
    response_format: { type: "json_schema", json_schema: { name: "city_card", strict: true, schema } },
    max_tokens: 160,
    temperature: 0,
  });
  assert.equal(r.status, 200, r.text);
  const content = r.json.choices[0].message.content;
  assert.equal(r.json.choices[0].finish_reason, "stop", `schema object should close within 160 tokens, got: ${content}`);
  const obj = JSON.parse(content);
  assert.deepEqual(Object.keys(obj).sort(), ["active", "city", "score", "tags", "tier"]);
  assert.equal(typeof obj.city, "string");
  assert.ok(obj.city.length >= 1 && obj.city.length <= 16, `city length out of range: ${obj.city}`);
  assert.equal(typeof obj.score, "number");
  assert.ok(Number.isInteger(obj.score), `score must be integer, got: ${obj.score}`);
  assert.ok(["gold", "silver", "bronze"].includes(obj.tier), `unexpected tier: ${obj.tier}`);
  assert.equal(typeof obj.active, "boolean");
  assert.ok(Array.isArray(obj.tags) && obj.tags.length >= 1 && obj.tags.length <= 2, `bad tags: ${JSON.stringify(obj.tags)}`);
  for (const tag of obj.tags) {
    assert.equal(typeof tag, "string");
    assert.ok(tag.length >= 1 && tag.length <= 8, `bad tag length: ${tag}`);
  }
});

test("json_schema supports $defs/$ref, nullable anyOf, and OpenAI Responses text.format", JS, async () => {
  const schema = {
    $defs: {
      Status: { enum: ["ok", "error"] },
    },
    type: "object",
    properties: {
      status: { $ref: "#/$defs/Status" },
      note: { anyOf: [{ type: "string", minLength: 1, maxLength: 12 }, { type: "null" }] },
    },
    required: ["status", "note"],
    additionalProperties: false,
  };

  const r = await post("cached", "/v1/responses", {
    input: "Return status and note.",
    text: { format: { type: "json_schema", name: "status_reply", strict: true, schema } },
    max_output_tokens: 96,
    temperature: 0,
  });
  assert.equal(r.status, 200, r.text);
  assert.equal(r.json.status, "completed", r.text);
  const textOut = r.json.output[0].content[0].text;
  const obj = JSON.parse(textOut);
  assert.deepEqual(Object.keys(obj).sort(), ["note", "status"]);
  assert.ok(["ok", "error"].includes(obj.status));
  assert.ok(obj.note === null || (typeof obj.note === "string" && obj.note.length >= 1 && obj.note.length <= 12));
});

test("json_schema streaming and mask-cache match uncached non-streaming output exactly", JS, async () => {
  const schema = {
    type: "object",
    properties: {
      answer: { enum: ["yes", "no"] },
      count: { type: "integer" },
    },
    required: ["answer", "count"],
    additionalProperties: false,
  };
  const body = {
    prompt: "Result JSON:",
    response_format: { type: "json_schema", json_schema: { name: "yn", strict: true, schema } },
    max_tokens: 64,
    temperature: 0,
  };

  const wholeCached = await post("cached", "/v1/completions", body);
  const wholeAnew = await post("anew", "/v1/completions", body);
  assert.equal(wholeCached.status, 200, wholeCached.text);
  assert.equal(wholeAnew.status, 200, wholeAnew.text);
  assert.equal(wholeCached.json.choices[0].text, wholeAnew.json.choices[0].text);

  const res = await fetch(servers.cached.base + "/v1/completions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ ...body, stream: true }),
  });
  assert.equal(res.status, 200);
  const events = (await res.text())
    .split("\n\n")
    .map((e) => e.trim())
    .filter((e) => e.startsWith("data: ") && !e.includes("[DONE]"))
    .map((e) => JSON.parse(e.slice(6)));
  assert.equal(events.map((e) => e.choices[0].text).join(""), wholeCached.json.choices[0].text);
  const parsed = JSON.parse(wholeCached.json.choices[0].text);
  assert.ok(["yes", "no"].includes(parsed.answer));
  assert.ok(Number.isInteger(parsed.count));
});

test("json_schema fails closed with 400 on unsupported keywords or invalid schemas", JS, async () => {
  const badCases = [
    { type: "string", pattern: "^[a-z]+$" },
    { type: "integer", minimum: 10 },
    { type: "array", minItems: 3, maxItems: 1 },
    { type: "object", required: ["missing"], additionalProperties: false },
    { anyOf: [{ type: "object" }, { type: "object" }] },
  ];
  for (const schema of badCases) {
    const r = await post("cached", "/v1/chat/completions", {
      messages: [{ role: "user", content: "hi" }],
      response_format: { type: "json_schema", json_schema: { name: "bad", schema } },
      max_tokens: 16,
    });
    assert.equal(r.status, 400, `expected 400 for ${JSON.stringify(schema)}, got ${r.text}`);
    assert.equal(r.json.error.param, "response_format");
  }
  const missingSchema = await post("cached", "/v1/responses", {
    input: "hi",
    text: { format: { type: "json_schema", name: "missing" } },
    max_output_tokens: 16,
  });
  assert.equal(missingSchema.status, 400);
  assert.equal(missingSchema.json.error.param, "text");
});
