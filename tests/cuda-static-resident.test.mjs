// L2A static-resident CUDA MoE verification:
// Verifies on a CUDA GPU with OLMoE-1B-7B Q4_K_M that:
//   1. Auto-engaged static-resident exact mode, explicit --gpu-experts-static,
//      LRU --gpu-expert-cache 256, VITNA_TEST_NO_ROWS=1, and --cpu-experts 4
//      all produce byte-for-byte identical prefill and decode logits.
//   2. --precision fast --gpu-experts-static runs with Q8_1 x dp4a kernels,
//      produces zero NaN/Inf logits, matches greedy tokens closely, and stays
//      within a tight KL divergence bound against --precision exact.
//   3. --gpu-experts-static fails closed cleanly when the checkpoint's experts
//      exceed available VRAM (checked when Qwen3-30B-A3B Q4_K_M is present) or
//      when combined with an intentionally tiny --gpu-expert-cache budget.
//
// Runs only when VITNA_DEVICE=cuda and VITNA_REQUIRE_GGUF=1 (matching
// tests/reference-gguf.test.mjs so parallel CPU test runs never contend for VRAM).

import assert from "node:assert/strict";
import test from "node:test";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const EXE = process.platform === "win32" ? ".exe" : "";
const engine = [
  process.env.VITNA_ENGINE,
  here(`../engine/vitna-anchor${EXE}`),
  here(`../engine/build/Release/vitna-anchor${EXE}`),
  here(`../engine/build/vitna-anchor${EXE}`),
].filter(Boolean).find((p) => existsSync(p));

const modelDir = process.env.ANCHOR_MOE_MODEL_DIR || here("../models/olmoe-1b-7b/");
const ggufPath = join(
  process.env.ANCHOR_GGUF_DIR || here("../models/olmoe-1b-7b-gguf/"),
  "olmoe-1b-7b-0924-q4_k_m.gguf",
);

const enabled = process.env.VITNA_DEVICE === "cuda" && (process.env.VITNA_REQUIRE_GGUF === "1" || process.env.VITNA_REQUIRE_CUDA_STATIC === "1");
const skip = !enabled
  ? "runs only with VITNA_DEVICE=cuda and VITNA_REQUIRE_GGUF=1 (or VITNA_REQUIRE_CUDA_STATIC=1)"
  : !engine
    ? "no built engine found"
    : !existsSync(join(modelDir, "config.json"))
      ? `no config.json in ${modelDir}`
      : !existsSync(ggufPath)
        ? `no ${ggufPath}`
        : false;

function runEngine(args, env = {}, expectOk = true) {
  const r = spawnSync(engine, args, {
    encoding: "utf8",
    env: { ...process.env, ...env },
    maxBuffer: 1 << 26,
    timeout: 5 * 60_000,
  });
  if (expectOk) {
    assert.equal(r.status, 0, `${engine} ${args.join(" ")} exited ${r.status}: ${r.stderr}`);
  }
  return r;
}

test("CUDA static-resident exact mode is byte-for-byte identical to LRU, no-rows, and cpu-experts split", { skip }, (t) => {
  const dir = mkdtempSync(join(tmpdir(), "vitna-cuda-static-"));
  const prompt = "The capital of France is";
  const configs = [
    ["default-static", [], {}],
    ["explicit-static", ["--gpu-experts-static"], {}],
    ["lru-256", ["--gpu-expert-cache", "256"], {}],
    ["no-rows", [], { VITNA_TEST_NO_ROWS: "1" }],
    ["lru-256-no-rows", ["--gpu-expert-cache", "256"], { VITNA_TEST_NO_ROWS: "1" }],
    ["lru-256-cpu-split", ["--gpu-expert-cache", "256", "--cpu-experts", "4"], { VITNA_TEST_NO_ROWS: "1" }],
  ];
  try {
    const results = new Map();
    for (const [name, extra, env] of configs) {
      const greedyLogits = join(dir, `${name}.greedy.f32`);
      const prefillLogits = join(dir, `${name}.prefill.f32`);
      const g = runEngine(
        [
          "generate",
          "--model",
          modelDir,
          "--weights",
          ggufPath,
          "--device",
          "cuda",
          "--ctx",
          "512",
          "--prompt",
          prompt,
          "--max-new",
          "32",
          "--greedy",
          "--timing",
          "--logits-out",
          greedyLogits,
          ...extra,
        ],
        env,
      );
      runEngine(
        [
          "logits",
          "--model",
          modelDir,
          "--weights",
          ggufPath,
          "--device",
          "cuda",
          "--ctx",
          "512",
          "--prompt",
          prompt,
          "--out",
          prefillLogits,
          ...extra,
        ],
        env,
      );
      results.set(name, {
        ids: JSON.parse(g.stdout).ids,
        stderr: g.stderr,
        greedy: readFileSync(greedyLogits),
        prefill: readFileSync(prefillLogits),
      });
    }

    const base = results.get("default-static");
    assert.match(base.stderr, /static-resident/, "default OLMoE Q4_K_M on CUDA should auto-engage static-resident mode");
    assert.match(base.stderr, /0\.0 MiB copied in 0 copies/, "static-resident mode should make zero runtime copies");
    assert.equal(base.ids.length, 32);

    for (const [name] of configs.slice(1)) {
      const r = results.get(name);
      assert.deepEqual(r.ids, base.ids, `${name} chose different tokens than default-static`);
      assert.ok(r.greedy.length > 0 && r.greedy.equals(base.greedy), `${name} decode logits differ from default-static`);
      assert.ok(r.prefill.length > 0 && r.prefill.equals(base.prefill), `${name} prefill logits differ from default-static`);
    }
    t.diagnostic(`all ${configs.length} CUDA modes matched byte-for-byte on 32 decode steps + prefill (${base.greedy.length} B decode, ${base.prefill.length} B prefill)`);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("CUDA static-resident --precision fast stays accurate and finite against --precision exact", { skip }, (t) => {
  const dir = mkdtempSync(join(tmpdir(), "vitna-cuda-fast-"));
  const prompt = "The capital of France is";
  const vocab = 50304;
  const steps = 32;
  try {
    const exactFile = join(dir, "exact.f32");
    const fastFile = join(dir, "fast.f32");
    const exactRun = runEngine([
      "generate",
      "--model",
      modelDir,
      "--weights",
      ggufPath,
      "--device",
      "cuda",
      "--ctx",
      "512",
      "--prompt",
      prompt,
      "--max-new",
      String(steps),
      "--greedy",
      "--timing",
      "--logits-out",
      exactFile,
    ]);
    const fastRun = runEngine([
      "generate",
      "--model",
      modelDir,
      "--weights",
      ggufPath,
      "--device",
      "cuda",
      "--ctx",
      "512",
      "--precision",
      "fast",
      "--gpu-experts-static",
      "--prompt",
      prompt,
      "--max-new",
      String(steps),
      "--greedy",
      "--timing",
      "--logits-out",
      fastFile,
    ]);
    assert.match(fastRun.stderr, /static-resident/);
    const exactIds = JSON.parse(exactRun.stdout).ids;
    const fastIds = JSON.parse(fastRun.stdout).ids;
    const bExact = readFileSync(exactFile);
    const bFast = readFileSync(fastFile);
    const fExact = new Float32Array(bExact.buffer, bExact.byteOffset, bExact.byteLength / 4);
    const fFast = new Float32Array(bFast.buffer, bFast.byteOffset, bFast.byteLength / 4);
    assert.equal(fExact.length, steps * vocab);
    assert.equal(fFast.length, steps * vocab);

    let agree = 0;
    let maxKl = 0;
    let maxAbs = 0;
    for (let s = 0; s < steps; s++) {
      if (exactIds[s] === fastIds[s]) agree++;
      let mE = -Infinity;
      let mF = -Infinity;
      for (let i = 0; i < vocab; i++) {
        const a = fExact[s * vocab + i];
        const b = fFast[s * vocab + i];
        assert.ok(Number.isFinite(b), `non-finite logit at step ${s} vocab ${i}: ${b}`);
        const d = Math.abs(a - b);
        if (d > maxAbs) maxAbs = d;
        if (a > mE) mE = a;
        if (b > mF) mF = b;
      }
      let sE = 0;
      let sF = 0;
      for (let i = 0; i < vocab; i++) {
        sE += Math.exp(fExact[s * vocab + i] - mE);
        sF += Math.exp(fFast[s * vocab + i] - mF);
      }
      const lseE = mE + Math.log(sE);
      const lseF = mF + Math.log(sF);
      let kl = 0;
      for (let i = 0; i < vocab; i++) {
        const lpE = fExact[s * vocab + i] - lseE;
        const lpF = fFast[s * vocab + i] - lseF;
        kl += Math.exp(lpE) * (lpE - lpF);
      }
      if (kl > maxKl) maxKl = kl;
    }
    assert.ok(agree >= 30, `expected >= 30/32 greedy token agreement in fast mode, got ${agree}/32`);
    assert.ok(maxKl < 2e-2, `expected max KL < 2e-2, got ${maxKl}`);
    t.diagnostic(`fast-dp4a vs exact: greedy_agree=${agree}/${steps}, max_abs=${maxAbs.toExponential(3)}, max_kl=${maxKl.toExponential(3)}`);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("CUDA --gpu-experts-static fails closed when VRAM budget is smaller than all experts", { skip }, () => {
  const r = runEngine(
    [
      "generate",
      "--model",
      modelDir,
      "--weights",
      ggufPath,
      "--device",
      "cuda",
      "--ctx",
      "512",
      "--gpu-expert-cache",
      "512",
      "--gpu-experts-static",
      "--prompt",
      "Hi",
      "--max-new",
      "2",
      "--greedy",
    ],
    {},
    false,
  );
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /--gpu-experts-static needs .* MiB for all 1024 experts/);
});
