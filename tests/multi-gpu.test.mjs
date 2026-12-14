// Gate A13 multi-GPU device selection, --gpu-split validation, and bit-exact
// multi-shard pipeline execution tests.
//
// CLI validation checks run anywhere a built engine exists. GPU bit-exact
// pipeline tests run when the engine is built with CUDA and a GPU + model
// are present, using VITNA_TEST_GPU_SHARDS to exercise the exact multi-shard
// pipeline handoff path even on a 1-GPU host.

import assert from "node:assert/strict";
import test from "node:test";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const EXE = process.platform === "win32" ? ".exe" : "";
const CANDIDATES = [
  process.env.VITNA_ENGINE,
  here(`../engine/vitna-anchor${EXE}`),
  here(`../engine/build/Release/vitna-anchor${EXE}`),
  here(`../engine/build/vitna-anchor${EXE}`),
].filter(Boolean);
const engine = CANDIDATES.find((p) => existsSync(p));
const required = process.env.VITNA_REQUIRE_ENGINE === "1";
const skip = !engine && !required && "no built engine found";

function run(args, envExtra = {}) {
  assert.ok(engine, `no built engine found; looked in ${CANDIDATES.join(", ")}`);
  const r = spawnSync(engine, args, {
    encoding: "utf8",
    timeout: 3 * 60_000,
    env: { ...process.env, ...envExtra },
  });
  assert.notEqual(r.error?.code, "ETIMEDOUT", `${engine} ${args.join(" ")} timed out: ${r.stderr}`);
  return r;
}

const cudaBuilt = engine ? !/This build has no CUDA path/.test(run(["--help"]).stdout) : false;
const hasGpu = (() => {
  if (!engine || !cudaBuilt) return false;
  const hw = run(["hardware"]);
  if (hw.status !== 0) return false;
  try {
    const j = JSON.parse(hw.stdout);
    return Array.isArray(j.gpus) && j.gpus.length > 0;
  } catch {
    return false;
  }
})();

const smolDir = here("../models/smollm2-135m");
const olmoeDir = here("../models/olmoe-1b-7b");
const olmoeQ4 = here("../models/olmoe-1b-7b-gguf/olmoe-1b-7b-0924-q4_k_m.gguf");

test("--gpu-split and malformed --device cuda:<ids> fail closed before loading any model", { skip }, () => {
  const dir = mkdtempSync(join(tmpdir(), "vitna-mgpu-"));
  try {
    const base = ["logits", "--model", join(dir, "no-model"), "--ids", "1", "--out", join(dir, "logits.f32")];

    let r = run([...base, "--gpu-split", "1,1"]);
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /--gpu-split needs --device cuda/);
    assert.doesNotMatch(r.stderr, /cannot read/);

    r = run([...base, "--device", "cuda:0,0"]);
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /duplicate GPU device id/);
    assert.doesNotMatch(r.stderr, /cannot read/);

    r = run([...base, "--device", "cuda:abc"]);
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /non-negative integer/);
    assert.doesNotMatch(r.stderr, /cannot read/);

    r = run([...base, "--device", "cuda:0,1", "--gpu-split", "1,2,3"]);
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /more GPU split ratios given than devices/);
    assert.doesNotMatch(r.stderr, /cannot read/);

    r = run([...base, "--device", "cuda:0,1", "--gpu-split", "0,1"]);
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /positive finite number/);
    assert.doesNotMatch(r.stderr, /cannot read/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("out-of-range GPU index fails cleanly on CUDA host", { skip: skip || (!hasGpu && "requires CUDA GPU") || (!existsSync(smolDir) && "requires models/smollm2-135m") }, () => {
  const dir = mkdtempSync(join(tmpdir(), "vitna-mgpu-"));
  try {
    const r = run(["generate", "--model", smolDir, "--prompt", "Hi", "--max-new", "2", "--device", "cuda:15"]);
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /GPU device 15 does not exist/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("dense model (SmolLM2-135M) multi-shard pipeline matches single-GPU logits byte for byte", { skip: skip || (!hasGpu && "requires CUDA GPU") || (!existsSync(smolDir) && "requires models/smollm2-135m") }, () => {
  const dir = mkdtempSync(join(tmpdir(), "vitna-mgpu-dense-"));
  try {
    const refGen = join(dir, "ref-gen.f32");
    const s2Gen = join(dir, "s2-gen.f32");
    const s3Gen = join(dir, "s3-gen.f32");
    const s2Spec = join(dir, "s2-spec.f32");
    const refPrompt = join(dir, "ref-prompt.f32");
    const s2Prompt = join(dir, "s2-prompt.f32");

    // 1. Single-token decode + logits
    let r = run(["generate", "--model", smolDir, "--prompt", "The capital of France is", "--max-new", "8", "--greedy", "--device", "cuda", "--logits-out", refGen]);
    assert.equal(r.status, 0, r.stderr);
    const refOut = JSON.parse(r.stdout);

    r = run(["generate", "--model", smolDir, "--prompt", "The capital of France is", "--max-new", "8", "--greedy", "--device", "cuda", "--logits-out", s2Gen], { VITNA_TEST_GPU_SHARDS: "2" });
    assert.equal(r.status, 0, r.stderr);
    assert.deepEqual(JSON.parse(r.stdout).new_ids, refOut.new_ids);
    assert.equal(Buffer.compare(readFileSync(refGen), readFileSync(s2Gen)), 0, "2-shard dense decode logits must be byte-identical");

    // 2. Asymmetric 3-shard split via --gpu-split 1,2,3
    r = run(["generate", "--model", smolDir, "--prompt", "The capital of France is", "--max-new", "8", "--greedy", "--device", "cuda", "--gpu-split", "1,2,3", "--logits-out", s3Gen], { VITNA_TEST_GPU_SHARDS: "3" });
    assert.equal(r.status, 0, r.stderr);
    assert.deepEqual(JSON.parse(r.stdout).new_ids, refOut.new_ids);
    assert.equal(Buffer.compare(readFileSync(refGen), readFileSync(s3Gen)), 0, "3-shard asymmetric dense decode logits must be byte-identical");

    // 3. Multi-row exact batching (--speculate 4) across 2 shards
    r = run(["generate", "--model", smolDir, "--prompt", "a b c d a b c d a b c", "--max-new", "12", "--greedy", "--speculate", "4", "--device", "cuda", "--logits-out", s2Spec], { VITNA_TEST_GPU_SHARDS: "2" });
    assert.equal(r.status, 0, r.stderr);
    const refSpec = join(dir, "ref-spec.f32");
    r = run(["generate", "--model", smolDir, "--prompt", "a b c d a b c d a b c", "--max-new", "12", "--greedy", "--speculate", "4", "--device", "cuda", "--logits-out", refSpec]);
    assert.equal(r.status, 0, r.stderr);
    assert.equal(Buffer.compare(readFileSync(refSpec), readFileSync(s2Spec)), 0, "2-shard dense multi-row (--speculate) logits must be byte-identical");

    // 4. Batched prompt prefill (vitna_cuda_steps) across 2 shards (prompt >= PROMPT_MIN)
    const longPrompt = "The quick brown fox jumps over the lazy dog. ".repeat(12);
    r = run(["logits", "--model", smolDir, "--prompt", longPrompt, "--device", "cuda", "--out", refPrompt]);
    assert.equal(r.status, 0, r.stderr);
    r = run(["logits", "--model", smolDir, "--prompt", longPrompt, "--device", "cuda", "--out", s2Prompt], { VITNA_TEST_GPU_SHARDS: "2" });
    assert.equal(r.status, 0, r.stderr);
    assert.equal(Buffer.compare(readFileSync(refPrompt), readFileSync(s2Prompt)), 0, "2-shard dense prefill logits must be byte-identical");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("MoE model (OLMoE-1B-7B Q4_K_M) multi-shard static, LRU, and rows paths match single-GPU byte for byte", {
  skip: skip || (!hasGpu && "requires CUDA GPU") || ((!existsSync(olmoeDir) || !existsSync(olmoeQ4)) && "requires models/olmoe-1b-7b and Q4_K_M GGUF"),
}, () => {
  const dir = mkdtempSync(join(tmpdir(), "vitna-mgpu-moe-"));
  try {
    const refStatic = join(dir, "ref-static.f32");
    const s2Static = join(dir, "s2-static.f32");
    const s2Lru = join(dir, "s2-lru.f32");
    const refRows = join(dir, "ref-rows.f32");
    const s2Rows = join(dir, "s2-rows.f32");

    // 1. Static-resident MoE decode
    let r = run(["generate", "--model", olmoeDir, "--weights", olmoeQ4, "--prompt", "The capital of France is", "--max-new", "6", "--greedy", "--device", "cuda", "--gpu-experts-static", "--logits-out", refStatic]);
    assert.equal(r.status, 0, r.stderr);
    const refOut = JSON.parse(r.stdout);

    r = run(["generate", "--model", olmoeDir, "--weights", olmoeQ4, "--prompt", "The capital of France is", "--max-new", "6", "--greedy", "--device", "cuda", "--gpu-experts-static", "--logits-out", s2Static], { VITNA_TEST_GPU_SHARDS: "2" });
    assert.equal(r.status, 0, r.stderr);
    assert.deepEqual(JSON.parse(r.stdout).new_ids, refOut.new_ids);
    assert.equal(Buffer.compare(readFileSync(refStatic), readFileSync(s2Static)), 0, "2-shard MoE static-resident decode logits must be byte-identical");

    // 2. LRU expert cache MoE decode across 2 shards
    r = run(["generate", "--model", olmoeDir, "--weights", olmoeQ4, "--prompt", "The capital of France is", "--max-new", "6", "--greedy", "--device", "cuda", "--gpu-expert-cache", "512", "--logits-out", s2Lru], { VITNA_TEST_GPU_SHARDS: "2" });
    assert.equal(r.status, 0, r.stderr);
    assert.deepEqual(JSON.parse(r.stdout).new_ids, refOut.new_ids);
    assert.equal(Buffer.compare(readFileSync(refStatic), readFileSync(s2Lru)), 0, "2-shard MoE LRU decode logits must be byte-identical");

    // 3. Multi-row prompt prefill across 2 shards (LRU mode)
    r = run(["logits", "--model", olmoeDir, "--weights", olmoeQ4, "--prompt", "The capital of France is Paris, and the capital of Japan is", "--device", "cuda", "--gpu-expert-cache", "512", "--out", refRows]);
    assert.equal(r.status, 0, r.stderr);
    r = run(["logits", "--model", olmoeDir, "--weights", olmoeQ4, "--prompt", "The capital of France is Paris, and the capital of Japan is", "--device", "cuda", "--gpu-expert-cache", "512", "--out", s2Rows], { VITNA_TEST_GPU_SHARDS: "2" });
    assert.equal(r.status, 0, r.stderr);
    assert.equal(Buffer.compare(readFileSync(refRows), readFileSync(s2Rows)), 0, "2-shard MoE rows prefill logits must be byte-identical");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
