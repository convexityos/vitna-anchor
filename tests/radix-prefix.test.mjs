// Cross-sequence Radix prefix KV sharing tests.
//
// Starts a --parallel 4 server with Radix prefix caching enabled alongside a
// --no-prefix-cache baseline (with VITNA_TEST_LOGITS=1). Fires concurrent
// requests sharing a long system prompt on a cold server and verifies that
// concurrent fresh sequences reuse the shared prefix KV states via
// vitna_llama_copy_prefix while preserving exact outputs (and bit-exact
// logits hashes on CPU).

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
const RADIX = { skip: process.env.VITNA_REQUIRE_REFERENCE === "1" ? false : missing ?? false };
const DEVICE = process.env.VITNA_DEVICE ?? "";
assert.ok(["", "cpu", "cuda"].includes(DEVICE), `VITNA_DEVICE must be cpu or cuda, not ${DEVICE}`);
const onDevice = DEVICE ? ["--device", DEVICE] : [];

const servers = {};

function start(args) {
  const child = spawn(engine, ["serve", "--model", modelDir, "--port", "0", "--ctx", "1024", ...onDevice, ...args], {
    stdio: ["ignore", "pipe", "pipe"],
    env: { ...process.env, VITNA_TEST_LOGITS: "1" },
  });
  const server = { child, stdout: "", stderr: "" };
  child.stderr.on("data", (chunk) => (server.stderr += chunk));
  keepStderr(child);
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

async function post(name, body) {
  const res = await fetch(servers[name].base + "/v1/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  const text = await res.text();
  return {
    status: res.status,
    headers: res.headers,
    text,
    json: JSON.parse(text),
  };
}

before(async () => {
  if (RADIX.skip) return;
  assert.ok(!missing, missing ?? "");
  servers.radix = await start(["--parallel", "4"]);
  servers.plain = await start(["--parallel", "4", "--no-prefix-cache"]);
});

after(() => {
  for (const s of Object.values(servers)) s.child.kill();
});

const SHARED_SYSTEM =
  "You are a precise technical assistant reviewing deterministic inference systems. " +
  "Always answer concisely in plain English without speculation. " +
  "Background notes: Paged KV caches store key and value tensors in fixed-size blocks; " +
  "Radix trees index shared token prefixes across concurrent requests so common system prompts " +
  "and tool definitions are computed once and reused across multiple active sequences without " +
  "recomputing prefill attention for the shared prefix tokens.";

test("concurrent --parallel 4 burst shares system prompt KV across fresh sequences", RADIX, async (t) => {
  const questions = [
    "What is the capital of France?",
    "What is the capital of Japan?",
    "What is the capital of Brazil?",
    "What is the capital of Canada?",
  ];

  const makeBody = (q) => ({
    messages: [
      { role: "system", content: SHARED_SYSTEM },
      { role: "user", content: q },
    ],
    max_tokens: 16,
    temperature: 0,
  });

  // Fire all 4 simultaneously on both servers from a cold start.
  const [radixRes, plainRes] = await Promise.all([
    Promise.all(questions.map((q) => post("radix", makeBody(q)))),
    Promise.all(questions.map((q) => post("plain", makeBody(q)))),
  ]);

  let hits = 0;
  for (let i = 0; i < questions.length; i++) {
    assert.equal(radixRes[i].status, 200, radixRes[i].text);
    assert.equal(plainRes[i].status, 200, plainRes[i].text);
    const cached = radixRes[i].json.usage.prompt_tokens_details.cached_tokens;
    const plainCached = plainRes[i].json.usage.prompt_tokens_details.cached_tokens;
    assert.equal(plainCached, 0, "baseline --no-prefix-cache must report 0 cached_tokens");
    if (cached >= 60) hits++;

    // Replies must match baseline; on CPU, logits hashes must match bit-for-bit.
    assert.equal(
      radixRes[i].json.choices[0].message.content,
      plainRes[i].json.choices[0].message.content,
      `reply mismatch for question ${i}`,
    );
    if (DEVICE !== "cuda") {
      assert.equal(
        radixRes[i].headers.get("x-vitna-test-logits"),
        plainRes[i].headers.get("x-vitna-test-logits"),
        `CPU logits hash mismatch for question ${i}`,
      );
    }
  }
  assert.ok(hits >= 3, `expected at least 3 of 4 concurrent requests to share prefix KV (>=60 cached tokens), got ${hits}`);
  t.diagnostic(`cold concurrent burst: ${hits}/4 requests reused >=60 prefix tokens across sequences`);

  // Second concurrent wave with a deeper shared branch: all 4 must hit the Radix tree.
  const wave2 = [
    "Name one river in Europe.",
    "Name one mountain in Asia.",
    "Name one ocean on Earth.",
    "Name one desert in Africa.",
  ];
  const [radix2, plain2] = await Promise.all([
    Promise.all(wave2.map((q) => post("radix", makeBody(q)))),
    Promise.all(wave2.map((q) => post("plain", makeBody(q)))),
  ]);
  for (let i = 0; i < wave2.length; i++) {
    assert.equal(radix2[i].status, 200, radix2[i].text);
    const cached = radix2[i].json.usage.prompt_tokens_details.cached_tokens;
    assert.ok(cached >= 60, `wave 2 request ${i} expected >=60 cached tokens, got ${cached}`);
    assert.equal(radix2[i].json.choices[0].message.content, plain2[i].json.choices[0].message.content);
    if (DEVICE !== "cuda") {
      assert.equal(radix2[i].headers.get("x-vitna-test-logits"), plain2[i].headers.get("x-vitna-test-logits"));
    }
  }
});
