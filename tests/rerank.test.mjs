// Cross-encoder and bi-encoder reranking tests: CLI `rerank` and HTTP `POST /v1/rerank`.
// Covers BAAI/bge-reranker-v2-m3 (XLM-RoBERTa Unigram cross-encoder) when present,
// and BAAI/bge-small-en-v1.5 (bi-encoder cosine reranking) when present.

import assert from "node:assert/strict";
import test from "node:test";
import { spawn, spawnSync } from "node:child_process";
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

const rerankModelDir = process.env.ANCHOR_RERANK_MODEL_DIR || here("../models/bge-reranker-v2-m3/");
const embedModelDir = process.env.ANCHOR_EMBED_MODEL_DIR || here("../models/bge-small-en-v1.5/");

const hasRerankModel = Boolean(engine && existsSync(join(rerankModelDir, "model.safetensors")));
const hasEmbedModel = Boolean(engine && existsSync(join(embedModelDir, "model.safetensors")));

function hasCudaGpu() {
  if (!engine) return false;
  const hw = spawnSync(engine, ["hardware", "--dir", "."], { encoding: "utf8", timeout: 15_000 });
  if (hw.status !== 0) return false;
  const parsed = JSON.parse(hw.stdout);
  return Boolean(parsed.cuda_built && parsed.gpus && parsed.gpus.length > 0);
}

async function startServer(args) {
  const child = spawn(engine, args, { stdio: ["ignore", "pipe", "pipe"] });
  const stderr = keepStderr(child);
  const base = await new Promise((resolve, reject) => {
    let out = "";
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error(`server did not start: ${out}${stderr.text}`));
    }, 60_000);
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
  return { child, base };
}

async function post(base, path, body) {
  const res = await fetch(base + path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
  const text = await res.text();
  return { status: res.status, headers: res.headers, text, json: res.headers.get("content-type")?.includes("json") ? JSON.parse(text) : null };
}

const QUERY = "what is a panda?";
const DOCS = [
  "TypeScript is a strongly typed programming language.",
  "The giant panda is a bear species endemic to China.",
  "Pandas eat bamboo in Sichuan mountains.",
];

test("bge-small-en-v1.5 supports CLI rerank and POST /v1/rerank via cosine similarity", { skip: hasEmbedModel ? false : "no bge-small-en-v1.5 model" }, async () => {
  const inp = DOCS.map((d) => JSON.stringify(d)).join("\n") + "\n";
  const cli = spawnSync(engine, ["rerank", "--model", embedModelDir, "--query", QUERY, "--top-n", "2"], {
    input: inp,
    encoding: "utf8",
    timeout: 60_000,
  });
  assert.equal(cli.status, 0, cli.stderr);
  const cliJson = JSON.parse(cli.stdout);
  assert.equal(cliJson.results.length, 2);
  assert.equal(cliJson.results[0].index, 1);
  assert.ok(cliJson.results[0].relevance_score > cliJson.results[1].relevance_score);

  const { child, base } = await startServer(["serve", "--model", embedModelDir, "--model-id", "bge-small", "--port", "0", "--threads", "2"]);
  try {
    const r = await post(base, "/v1/rerank", {
      model: "bge-small",
      query: QUERY,
      documents: DOCS.map((text) => ({ text })),
      top_n: 2,
      return_documents: true,
    });
    assert.equal(r.status, 200, r.text);
    assert.equal(r.json.model, "bge-small");
    assert.equal(r.json.results.length, 2);
    assert.equal(r.json.results[0].index, 1);
    assert.equal(r.json.results[0].document.text, DOCS[1]);
    assert.ok(Math.abs(r.json.results[0].relevance_score - cliJson.results[0].relevance_score) < 1e-6);

    const getRes = await fetch(base + "/v1/rerank");
    assert.equal(getRes.status, 405);
    assert.equal(getRes.headers.get("allow"), "POST");

    const bad = await post(base, "/v1/rerank", { query: QUERY, documents: [] });
    assert.equal(bad.status, 400);
    assert.equal(bad.json.error.param, "documents");
  } finally {
    child.kill();
  }
});

test("bge-reranker-v2-m3 cross-encoder ranks documents identically on CPU and CUDA and serves /v1/rerank", { skip: hasRerankModel ? false : "no bge-reranker-v2-m3 model" }, async (t) => {
  const inp = DOCS.map((d) => JSON.stringify(d)).join("\n") + "\n";
  const runCli = (dev, extra = []) => {
    const r = spawnSync(engine, ["rerank", "--model", rerankModelDir, "--query", QUERY, "--device", dev, ...extra], {
      input: inp,
      encoding: "utf8",
      timeout: 120_000,
    });
    assert.equal(r.status, 0, r.stderr);
    return JSON.parse(r.stdout);
  };

  const cpuRaw = runCli("cpu", ["--raw-scores"]);
  const cpuSig = runCli("cpu");
  assert.deepEqual(cpuRaw.results.map((r) => r.index), [1, 2, 0]);
  assert.deepEqual(cpuSig.results.map((r) => r.index), [1, 2, 0]);
  for (let i = 0; i < 3; i++) {
    const expectedSig = 1 / (1 + Math.exp(-cpuRaw.results[i].relevance_score));
    assert.ok(Math.abs(cpuSig.results[i].relevance_score - expectedSig) < 1e-6);
  }

  const useCuda = hasCudaGpu();
  if (useCuda) {
    const gpuRaw = runCli("cuda", ["--raw-scores"]);
    assert.deepEqual(gpuRaw.results.map((r) => r.index), [1, 2, 0]);
    let worst = 0;
    for (let i = 0; i < 3; i++) {
      worst = Math.max(worst, Math.abs(gpuRaw.results[i].relevance_score - cpuRaw.results[i].relevance_score));
    }
    assert.ok(worst < 1e-4, `CPU vs CUDA raw logit diff ${worst}`);
    t.diagnostic(`bge-reranker-v2-m3 CPU vs CUDA worst logit diff: ${worst.toExponential(2)}`);
  }

  const serveArgs = ["serve", "--model", rerankModelDir, "--model-id", "bge-reranker-v2-m3", "--port", "0"];
  if (useCuda) serveArgs.push("--device", "cuda");
  const { child, base } = await startServer(serveArgs);
  try {
    const health = await (await fetch(base + "/v1/health")).json();
    assert.equal(health.ok, true);
    assert.equal(health.generation, false);
    assert.equal(health.embeddings, false);
    assert.equal(health.rerank, true);
    assert.equal(health.max_tokens, 8192);

    const embRefused = await post(base, "/v1/embeddings", { input: "hello" });
    assert.equal(embRefused.status, 404);
    assert.equal(embRefused.json.error.code, "model_not_supported");

    const genRefused = await post(base, "/v1/chat/completions", { messages: [{ role: "user", content: "hi" }] });
    assert.equal(genRefused.status, 404);
    assert.equal(genRefused.json.error.code, "model_not_supported");

    const rr = await post(base, "/v1/rerank", {
      model: "bge-reranker-v2-m3",
      query: QUERY,
      documents: DOCS,
      raw_scores: true,
      return_documents: true,
      custom_ignored_field: 123,
    });
    assert.equal(rr.status, 200, rr.text);
    assert.equal(rr.headers.get("x-vitna-ignored"), "custom_ignored_field");
    assert.deepEqual(rr.json.results.map((r) => r.index), [1, 2, 0]);
    assert.equal(rr.json.results[0].document.text, DOCS[1]);
    assert.ok(Math.abs(rr.json.results[0].relevance_score - cpuRaw.results[0].relevance_score) < 1e-4);
  } finally {
    child.kill();
  }
});
