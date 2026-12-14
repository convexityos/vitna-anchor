// CUDA/HIP GPU encoder tests: bge-small-en-v1.5 embeddings and serving on GPU
// compared against the pinned PyTorch reference fixture (EMBED_ATOL = 1e-5).

import assert from "node:assert/strict";
import test from "node:test";
import { spawn, spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { EMBED_ATOL, compareEmbeddings } from "../reference/compare.mjs";
import { keepStderr } from "./server-stderr.mjs";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const fixture = JSON.parse(readFileSync(here("../reference/bge-small-en-v1.5/fixture.json"), "utf8"));
const EXE = process.platform === "win32" ? ".exe" : "";
const engine = [
  process.env.VITNA_ENGINE,
  here(`../engine/vitna-anchor${EXE}`),
  here(`../engine/build/Release/vitna-anchor${EXE}`),
  here(`../engine/build/vitna-anchor${EXE}`),
].filter(Boolean).find((p) => existsSync(p));
const modelDir = process.env.ANCHOR_EMBED_MODEL_DIR || here("../models/bge-small-en-v1.5/");

function detectCuda() {
  if (!engine) return "no built engine found";
  if (!existsSync(join(modelDir, "model.safetensors"))) return `no model in ${modelDir}`;
  const hw = spawnSync(engine, ["hardware", "--dir", "."], { encoding: "utf8", timeout: 15_000 });
  if (hw.status !== 0) return `hardware probe failed: ${hw.stderr}`;
  const parsed = JSON.parse(hw.stdout);
  if (!parsed.cuda_built) return "engine built without CUDA";
  if (!parsed.gpus || parsed.gpus.length < 1) return "no GPU present";
  return null;
}

const skipReason = detectCuda();
const CUDA_OPT = { skip: skipReason ?? false };
const asInput = (texts) => texts.map((t) => JSON.stringify(t)).join("\n") + "\n";
const lines = (text) => text.trim().split("\n").map((l) => JSON.parse(l));

test("CUDA embeddings for bge-small-en-v1.5 match the pinned reference within EMBED_ATOL", CUDA_OPT, (t) => {
  const texts = fixture.inputs.map((i) => i.text);
  const run = (extra) => {
    const r = spawnSync(engine, ["embed", "--model", modelDir, "--device", "cuda", ...extra], {
      input: asInput(texts),
      encoding: "utf8",
      maxBuffer: 1 << 26,
      timeout: 120_000,
    });
    assert.equal(r.status, 0, r.stderr);
    return lines(r.stdout);
  };
  const cls = run([]);
  const mean = run(["--pooling", "mean"]).map((o) => o.embedding);
  const result = compareEmbeddings(fixture, cls, mean);
  assert.deepEqual(result.failures.slice(0, 10), []);
  t.diagnostic(
    `CUDA worst |gpu - ref|: ${result.worst.embedding.toExponential(2)} [CLS], ${result.worst.mean.toExponential(2)} mean, ` +
      `norm ${result.worst.norm.toExponential(2)} relative; tolerance ${EMBED_ATOL}`,
  );
});

test("serve --device cuda serves /v1/embeddings and /v1/rerank matching CLI embeddings", CUDA_OPT, async () => {
  const child = spawn(engine, ["serve", "--model", modelDir, "--model-id", "bge-small-gpu", "--device", "cuda", "--port", "0"], {
    stdio: ["ignore", "pipe", "pipe"],
  });
  const stderr = keepStderr(child);
  try {
    const base = await new Promise((resolve, reject) => {
      let out = "";
      const timer = setTimeout(() => {
        child.kill();
        reject(new Error(`server did not start: ${out}${stderr.text}`));
      }, 30_000);
      child.stdout.on("data", (chunk) => {
        out += chunk;
        const m = out.match(/listening on (http:\/\/127\.0\.0\.1:\d+)/);
        if (m) {
          clearTimeout(timer);
          resolve(m[1]);
        }
      });
      child.on("close", (code) => reject(new Error(`server exited ${code}: ${out}${stderr.text}`)));
    });

    const health = await (await fetch(base + "/v1/health")).json();
    assert.equal(health.ok, true);
    assert.equal(health.embeddings, true);
    assert.equal(typeof health.device, "string");
    assert.ok(health.device.length > 0);

    const texts = fixture.inputs.slice(0, 4).map((i) => i.text);
    const embRes = await fetch(base + "/v1/embeddings", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "bge-small-gpu", input: texts }),
    });
    assert.equal(embRes.status, 200);
    const embJson = await embRes.json();
    assert.equal(embJson.data.length, 4);
    for (let i = 0; i < 4; i++) {
      let worst = 0;
      for (let k = 0; k < 384; k++) worst = Math.max(worst, Math.abs(embJson.data[i].embedding[k] - fixture.inputs[i].embedding[k]));
      assert.ok(worst <= EMBED_ATOL, `input ${i} worst diff ${worst}`);
    }

    const rrRes = await fetch(base + "/v1/rerank", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "bge-small-gpu",
        query: "What is a giant panda?",
        documents: [
          "TypeScript is a typed superset of JavaScript.",
          "The giant panda is a bear species native to China.",
        ],
        return_documents: true,
      }),
    });
    assert.equal(rrRes.status, 200);
    const rrJson = await rrRes.json();
    assert.equal(rrJson.results.length, 2);
    assert.equal(rrJson.results[0].index, 1);
    assert.equal(rrJson.results[0].document.text, "The giant panda is a bear species native to China.");
    assert.ok(rrJson.results[0].relevance_score > rrJson.results[1].relevance_score);
  } finally {
    child.kill();
  }
});
