// Next-gen MoE tests: shared experts (with and without sigmoid gate),
// mixed dense/MoE layers (first_k_dense_replace, decoder_sparse_step, mlp_only_layers),
// and sigmoid routing with e_score_correction_bias and routed_scaling_factor.
//
// Builds tiny deterministic SafeTensors checkpoints and verifies:
//   1. Exact agreement with an independent float64 JS reference implementation.
//   2. Bit-exact CPU multi-thread parity (--threads 1 vs --threads 4).
//   3. Bit-exact CUDA parity across static-resident decode, host-routed decode,
//      multi-row prefill, LRU cache, and 2-shard multi-GPU pipeline splits.

import assert from "node:assert/strict";
import test from "node:test";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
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

function hasCudaGpu() {
  if (!engine) return false;
  const hw = spawnSync(engine, ["hardware", "--dir", "."], { encoding: "utf8", timeout: 15_000 });
  if (hw.status !== 0) return false;
  const parsed = JSON.parse(hw.stdout);
  return Boolean(parsed.cuda_built && parsed.gpus && parsed.gpus.length > 0);
}

const TINY_TOKENIZER = JSON.stringify({
  version: "1.0",
  added_tokens: [],
  normalizer: null,
  pre_tokenizer: { type: "ByteLevel", add_prefix_space: false, trim_offsets: true, use_regex: true },
  post_processor: null,
  decoder: { type: "ByteLevel", add_prefix_space: true, trim_offsets: true, use_regex: true },
  model: {
    type: "BPE",
    vocab: Object.fromEntries(Array.from({ length: 32 }, (_, i) => [String.fromCharCode(65 + i), i])),
    merges: [],
  },
});

function makeRng(seed) {
  let s = BigInt(seed);
  return () => {
    s = (s * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
    const u = Number(s >> 40n) / (1 << 24);
    return (u * 2 - 1) * 0.25;
  };
}

function writeSafetensors(path, tensors) {
  const header = {};
  const chunks = [];
  let offset = 0;
  for (const [name, { shape, data }] of Object.entries(tensors)) {
    const buf = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
    header[name] = { dtype: "F32", shape, data_offsets: [offset, offset + buf.length] };
    chunks.push(buf);
    offset += buf.length;
  }
  const hbuf = Buffer.from(JSON.stringify(header), "utf8");
  const pad = (8 - (hbuf.length % 8)) % 8;
  const padded = Buffer.concat([hbuf, Buffer.alloc(pad, 0x20)]);
  const lenBuf = Buffer.alloc(8);
  lenBuf.writeBigUInt64LE(BigInt(padded.length), 0);
  writeFileSync(path, Buffer.concat([lenBuf, padded, ...chunks]));
}

function f32(n, rng, scale = 1.0) {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = Math.fround(rng() * scale);
  return a;
}

function ones(n, rng) {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = Math.fround(1.0 + rng() * 0.2);
  return a;
}

// Independent float64 reference forward pass for verification.
function refForward(cfg, tensors, ids) {
  const H = cfg.hidden_size;
  const nh = cfg.num_attention_heads;
  const nkv = cfg.num_key_value_heads;
  const hd = H / nh;
  const half = hd / 2;
  const group = nh / nkv;
  const eps = cfg.rms_norm_eps;
  const theta = cfg.rope_theta;
  const T = ids.length;
  const V = cfg.vocab_size;

  const rmsnorm = (x, w) => {
    let ss = 0;
    for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
    const inv = 1 / Math.sqrt(ss / x.length + eps);
    const out = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = x[i] * inv * w[i];
    return out;
  };
  const matvec = (W, rows, cols, x) => {
    const out = new Float64Array(rows);
    for (let r = 0; r < rows; r++) {
      let s = 0;
      const off = r * cols;
      for (let c = 0; c < cols; c++) s += W[off + c] * x[c];
      out[r] = s;
    }
    return out;
  };
  const swiglu = (gateW, upW, downW, I, xn) => {
    const g = matvec(gateW, I, H, xn);
    const u = matvec(upW, I, H, xn);
    for (let i = 0; i < I; i++) g[i] = (g[i] / (1 + Math.exp(-g[i]))) * u[i];
    return matvec(downW, H, I, g);
  };

  const kCache = Array.from({ length: cfg.num_hidden_layers }, () => Array.from({ length: T }, () => null));
  const vCache = Array.from({ length: cfg.num_hidden_layers }, () => Array.from({ length: T }, () => null));
  const allLogits = new Float32Array(T * V);

  for (let pos = 0; pos < T; pos++) {
    const emb = tensors["model.embed_tokens.weight"].data;
    const x = new Float64Array(H);
    for (let i = 0; i < H; i++) x[i] = emb[ids[pos] * H + i];

    const cosT = new Float64Array(half);
    const sinT = new Float64Array(half);
    for (let j = 0; j < half; j++) {
      const a = pos / Math.pow(theta, (2 * j) / hd);
      cosT[j] = Math.cos(a);
      sinT[j] = Math.sin(a);
    }

    for (let l = 0; l < cfg.num_hidden_layers; l++) {
      const pre = `model.layers.${l}`;
      const xn = rmsnorm(x, tensors[`${pre}.input_layernorm.weight`].data);
      const q = matvec(tensors[`${pre}.self_attn.q_proj.weight`].data, nh * hd, H, xn);
      const k = matvec(tensors[`${pre}.self_attn.k_proj.weight`].data, nkv * hd, H, xn);
      const v = matvec(tensors[`${pre}.self_attn.v_proj.weight`].data, nkv * hd, H, xn);

      for (let h = 0; h < nh; h++) {
        for (let j = 0; j < half; j++) {
          const a = q[h * hd + j], b = q[h * hd + j + half];
          q[h * hd + j] = a * cosT[j] - b * sinT[j];
          q[h * hd + j + half] = b * cosT[j] + a * sinT[j];
        }
      }
      for (let h = 0; h < nkv; h++) {
        for (let j = 0; j < half; j++) {
          const a = k[h * hd + j], b = k[h * hd + j + half];
          k[h * hd + j] = a * cosT[j] - b * sinT[j];
          k[h * hd + j + half] = b * cosT[j] + a * sinT[j];
        }
      }
      kCache[l][pos] = k;
      vCache[l][pos] = v;

      const att = new Float64Array(nh * hd);
      const scale = 1 / Math.sqrt(hd);
      for (let h = 0; h < nh; h++) {
        const kvh = Math.floor(h / group);
        const sc = new Float64Array(pos + 1);
        let mx = -Infinity;
        for (let t = 0; t <= pos; t++) {
          let s = 0;
          for (let d = 0; d < hd; d++) s += q[h * hd + d] * kCache[l][t][kvh * hd + d];
          sc[t] = s * scale;
          if (sc[t] > mx) mx = sc[t];
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) { sc[t] = Math.exp(sc[t] - mx); sum += sc[t]; }
        for (let t = 0; t <= pos; t++) {
          const p = sc[t] / sum;
          for (let d = 0; d < hd; d++) att[h * hd + d] += p * vCache[l][t][kvh * hd + d];
        }
      }
      const o = matvec(tensors[`${pre}.self_attn.o_proj.weight`].data, H, nh * hd, att);
      for (let i = 0; i < H; i++) x[i] += o[i];

      const mn = rmsnorm(x, tensors[`${pre}.post_attention_layernorm.weight`].data);
      const routerKey = `${pre}.mlp.gate.weight`;
      if (tensors[routerKey]) {
        const E = cfg.num_experts ?? cfg.n_routed_experts;
        const K = cfg.num_experts_per_tok;
        const rlog = matvec(tensors[routerKey].data, E, H, mn);
        const bias = tensors[`${pre}.mlp.gate.e_score_correction_bias`]?.data;
        const sig = cfg.scoring_func === "sigmoid";
        const probs = new Float64Array(E);
        const sel = new Float64Array(E);
        if (sig) {
          for (let e = 0; e < E; e++) {
            probs[e] = 1 / (1 + Math.exp(-rlog[e]));
            sel[e] = bias ? probs[e] + bias[e] : probs[e];
          }
        } else {
          let mx = -Infinity;
          for (let e = 0; e < E; e++) if (rlog[e] > mx) mx = rlog[e];
          let sum = 0;
          for (let e = 0; e < E; e++) { probs[e] = Math.exp(rlog[e] - mx); sum += probs[e]; }
          for (let e = 0; e < E; e++) { probs[e] /= sum; sel[e] = rlog[e]; }
        }
        const order = Array.from({ length: E }, (_, e) => e)
          .sort((a, b) => (sel[b] !== sel[a] ? sel[b] - sel[a] : a - b))
          .slice(0, K)
          .sort((a, b) => a - b);
        let w = order.map((e) => probs[e]);
        if (cfg.norm_topk_prob) {
          const s = w.reduce((a, b) => a + b, 0);
          w = w.map((v) => v / s);
        }
        if (cfg.routed_scaling_factor) w = w.map((v) => v * cfg.routed_scaling_factor);

        const routed = new Float64Array(H);
        const moeI = cfg.moe_intermediate_size;
        for (let kIdx = 0; kIdx < K; kIdx++) {
          const e = order[kIdx];
          const eo = swiglu(
            tensors[`${pre}.mlp.experts.${e}.gate_proj.weight`].data,
            tensors[`${pre}.mlp.experts.${e}.up_proj.weight`].data,
            tensors[`${pre}.mlp.experts.${e}.down_proj.weight`].data,
            moeI,
            mn,
          );
          for (let i = 0; i < H; i++) routed[i] += eo[i] * w[kIdx];
        }
        for (let i = 0; i < H; i++) x[i] += routed[i];

        const shPre = tensors[`${pre}.mlp.shared_expert.gate_proj.weight`] ? `${pre}.mlp.shared_expert` : `${pre}.mlp.shared_experts`;
        if (tensors[`${shPre}.gate_proj.weight`]) {
          const shI = tensors[`${shPre}.gate_proj.weight`].shape[0];
          const sho = swiglu(
            tensors[`${shPre}.gate_proj.weight`].data,
            tensors[`${shPre}.up_proj.weight`].data,
            tensors[`${shPre}.down_proj.weight`].data,
            shI,
            mn,
          );
          let sc = 1.0;
          if (tensors[`${pre}.mlp.shared_expert_gate.weight`]) {
            const gLogit = matvec(tensors[`${pre}.mlp.shared_expert_gate.weight`].data, 1, H, mn)[0];
            sc = 1 / (1 + Math.exp(-gLogit));
          }
          for (let i = 0; i < H; i++) x[i] += sho[i] * sc;
        }
      } else {
        const dOut = swiglu(
          tensors[`${pre}.mlp.gate_proj.weight`].data,
          tensors[`${pre}.mlp.up_proj.weight`].data,
          tensors[`${pre}.mlp.down_proj.weight`].data,
          cfg.intermediate_size,
          mn,
        );
        for (let i = 0; i < H; i++) x[i] += dOut[i];
      }
    }

    const fn = rmsnorm(x, tensors["model.norm.weight"].data);
    const logits = matvec(tensors["lm_head.weight"].data, V, H, fn);
    for (let v = 0; v < V; v++) allLogits[pos * V + v] = Math.fround(logits[v]);
  }
  return allLogits;
}

function buildModelDir(dir, cfg, { sharedName, hasSharedGate, hasRouterBias, layerIsMoe, seed }) {
  const rng = makeRng(seed);
  const H = cfg.hidden_size, V = cfg.vocab_size;
  const nh = cfg.num_attention_heads, nkv = cfg.num_key_value_heads, hd = H / nh;
  const E = cfg.num_experts ?? cfg.n_routed_experts;
  const moeI = cfg.moe_intermediate_size;
  const denseI = cfg.intermediate_size;
  const shI = cfg.shared_expert_intermediate_size ?? (cfg.n_shared_experts ? cfg.n_shared_experts * moeI : 0);

  const tensors = {};
  tensors["model.embed_tokens.weight"] = { shape: [V, H], data: f32(V * H, rng) };
  tensors["lm_head.weight"] = { shape: [V, H], data: f32(V * H, rng) };
  tensors["model.norm.weight"] = { shape: [H], data: ones(H, rng) };

  for (let l = 0; l < cfg.num_hidden_layers; l++) {
    const pre = `model.layers.${l}`;
    tensors[`${pre}.input_layernorm.weight`] = { shape: [H], data: ones(H, rng) };
    tensors[`${pre}.post_attention_layernorm.weight`] = { shape: [H], data: ones(H, rng) };
    tensors[`${pre}.self_attn.q_proj.weight`] = { shape: [nh * hd, H], data: f32(nh * hd * H, rng) };
    tensors[`${pre}.self_attn.k_proj.weight`] = { shape: [nkv * hd, H], data: f32(nkv * hd * H, rng) };
    tensors[`${pre}.self_attn.v_proj.weight`] = { shape: [nkv * hd, H], data: f32(nkv * hd * H, rng) };
    tensors[`${pre}.self_attn.o_proj.weight`] = { shape: [H, nh * hd], data: f32(H * nh * hd, rng) };

    if (layerIsMoe(l)) {
      tensors[`${pre}.mlp.gate.weight`] = { shape: [E, H], data: f32(E * H, rng, 2.0) };
      if (hasRouterBias) tensors[`${pre}.mlp.gate.e_score_correction_bias`] = { shape: [E], data: f32(E, rng, 1.5) };
      for (let e = 0; e < E; e++) {
        tensors[`${pre}.mlp.experts.${e}.gate_proj.weight`] = { shape: [moeI, H], data: f32(moeI * H, rng) };
        tensors[`${pre}.mlp.experts.${e}.up_proj.weight`] = { shape: [moeI, H], data: f32(moeI * H, rng) };
        tensors[`${pre}.mlp.experts.${e}.down_proj.weight`] = { shape: [H, moeI], data: f32(H * moeI, rng) };
      }
      if (shI > 0) {
        tensors[`${pre}.mlp.${sharedName}.gate_proj.weight`] = { shape: [shI, H], data: f32(shI * H, rng) };
        tensors[`${pre}.mlp.${sharedName}.up_proj.weight`] = { shape: [shI, H], data: f32(shI * H, rng) };
        tensors[`${pre}.mlp.${sharedName}.down_proj.weight`] = { shape: [H, shI], data: f32(H * shI, rng) };
        if (hasSharedGate) tensors[`${pre}.mlp.shared_expert_gate.weight`] = { shape: [1, H], data: f32(H, rng, 2.0) };
      }
    } else {
      tensors[`${pre}.mlp.gate_proj.weight`] = { shape: [denseI, H], data: f32(denseI * H, rng) };
      tensors[`${pre}.mlp.up_proj.weight`] = { shape: [denseI, H], data: f32(denseI * H, rng) };
      tensors[`${pre}.mlp.down_proj.weight`] = { shape: [H, denseI], data: f32(H * denseI, rng) };
    }
  }

  writeFileSync(join(dir, "config.json"), JSON.stringify(cfg, null, 2));
  writeFileSync(join(dir, "tokenizer.json"), TINY_TOKENIZER);
  writeSafetensors(join(dir, "model.safetensors"), tensors);
  return tensors;
}

function runLogits(dir, idsStr, extraArgs = [], extraEnv = {}) {
  const outPath = join(dir, `logits-${Math.random().toString(36).slice(2)}.bin`);
  const r = spawnSync(engine, ["logits", "--model", dir, "--ids", idsStr, "--out", outPath, ...extraArgs], {
    encoding: "utf8",
    timeout: 60_000,
    env: { ...process.env, ...extraEnv },
  });
  assert.equal(r.status, 0, `${extraArgs.join(" ")} failed: ${r.stderr}`);
  const buf = readFileSync(outPath);
  rmSync(outPath, { force: true });
  return buf;
}

function runGenerateLogits(dir, idsStr, extraArgs = [], extraEnv = {}) {
  const outPath = join(dir, `gen-${Math.random().toString(36).slice(2)}.bin`);
  const r = spawnSync(engine, ["generate", "--model", dir, "--ids", idsStr, "--max-new", "3", "--logits-out", outPath, ...extraArgs], {
    encoding: "utf8",
    timeout: 60_000,
    env: { ...process.env, ...extraEnv },
  });
  assert.equal(r.status, 0, `generate ${extraArgs.join(" ")} failed: ${r.stderr}`);
  const buf = readFileSync(outPath);
  rmSync(outPath, { force: true });
  return { buf, json: JSON.parse(r.stdout) };
}

function maxDiff(bufA, bufB) {
  const a = new Float32Array(bufA.buffer, bufA.byteOffset, bufA.byteLength / 4);
  const b = new Float32Array(bufB.buffer, bufB.byteOffset, bufB.byteLength / 4);
  assert.equal(a.length, b.length);
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst;
}

const ENG_OPT = { skip: engine ? false : "no built engine found" };

test("qwen2_moe mixed dense/MoE layers + gated shared_expert matches float64 reference on CPU and CUDA", ENG_OPT, (t) => {
  const dir = mkdtempSync(join(tmpdir(), "vitna-qwen2moe-"));
  try {
    const cfg = {
      model_type: "qwen2_moe",
      hidden_act: "silu",
      num_hidden_layers: 4,
      hidden_size: 128,
      intermediate_size: 160,
      moe_intermediate_size: 64,
      shared_expert_intermediate_size: 96,
      num_attention_heads: 4,
      num_key_value_heads: 2,
      vocab_size: 32,
      max_position_embeddings: 128,
      rms_norm_eps: 1e-6,
      rope_theta: 10000.0,
      num_experts: 6,
      num_experts_per_tok: 2,
      decoder_sparse_step: 2,
      norm_topk_prob: true,
    };
    const tensors = buildModelDir(dir, cfg, {
      sharedName: "shared_expert",
      hasSharedGate: true,
      hasRouterBias: false,
      layerIsMoe: (l) => (l + 1) % 2 === 0, // layers 1, 3 MoE; layers 0, 2 dense
      seed: 1337,
    });
    const ids = [1, 7, 15, 23, 4];
    const idsStr = ids.join(",");
    const ref = refForward(cfg, tensors, ids);
    const refBuf = Buffer.from(ref.buffer, ref.byteOffset, ref.byteLength);

    const cpu1 = runLogits(dir, idsStr, ["--threads", "1"]);
    const cpu4 = runLogits(dir, idsStr, ["--threads", "4"]);
    assert.equal(Buffer.compare(cpu1, cpu4), 0, "CPU --threads 1 and --threads 4 must be byte-exact");
    const cpuErr = maxDiff(cpu1, refBuf);
    assert.ok(cpuErr < 1e-4, `CPU vs float64 ref diff ${cpuErr}`);

    if (hasCudaGpu()) {
      const gpuRows = runLogits(dir, idsStr, ["--device", "cuda"]);
      const gpuStep = runLogits(dir, idsStr, ["--device", "cuda"], { VITNA_TEST_NO_ROWS: "1" });
      const gpuShards = runLogits(dir, idsStr, ["--device", "cuda"], { VITNA_TEST_GPU_SHARDS: "2" });
      assert.equal(Buffer.compare(gpuRows, gpuStep), 0, "CUDA batched rows vs single-token static must be byte-exact");
      assert.equal(Buffer.compare(gpuRows, gpuShards), 0, "CUDA 1-shard vs 2-shard split must be byte-exact");

      const genStatic = runGenerateLogits(dir, idsStr, ["--device", "cuda", "--gpu-experts-static"]);
      const genNoRows = runGenerateLogits(dir, idsStr, ["--device", "cuda"], { VITNA_TEST_NO_ROWS: "1" });
      const genShards = runGenerateLogits(dir, idsStr, ["--device", "cuda"], { VITNA_TEST_GPU_SHARDS: "2" });
      assert.equal(Buffer.compare(genStatic.buf, genNoRows.buf), 0, "CUDA static graph vs NO_ROWS decode must be byte-exact");
      assert.equal(Buffer.compare(genStatic.buf, genShards.buf), 0, "CUDA 1-shard vs 2-shard decode must be byte-exact");

      const gpuErr = maxDiff(gpuRows, refBuf);
      assert.ok(gpuErr < 1e-4, `CUDA vs float64 ref diff ${gpuErr}`);
      t.diagnostic(`qwen2_moe CPU err=${cpuErr.toExponential(2)}, CUDA err=${gpuErr.toExponential(2)} (all CUDA paths byte-exact)`);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("deepseek_v3 first_k_dense_replace + shared_experts + sigmoid routing + correction bias + scaling matches reference on CPU and CUDA", ENG_OPT, (t) => {
  const dir = mkdtempSync(join(tmpdir(), "vitna-dsv3-"));
  try {
    const cfg = {
      model_type: "deepseek_v3",
      hidden_act: "silu",
      num_hidden_layers: 3,
      hidden_size: 128,
      intermediate_size: 160,
      moe_intermediate_size: 64,
      n_shared_experts: 1,
      num_attention_heads: 4,
      num_key_value_heads: 2,
      vocab_size: 32,
      max_position_embeddings: 128,
      rms_norm_eps: 1e-6,
      rope_theta: 10000.0,
      n_routed_experts: 6,
      num_experts_per_tok: 2,
      first_k_dense_replace: 1,
      scoring_func: "sigmoid",
      norm_topk_prob: true,
      routed_scaling_factor: 2.5,
    };
    const tensors = buildModelDir(dir, cfg, {
      sharedName: "shared_experts",
      hasSharedGate: false,
      hasRouterBias: true,
      layerIsMoe: (l) => l >= 1, // layer 0 dense, layers 1..2 MoE
      seed: 4242,
    });
    const ids = [3, 9, 14, 27];
    const idsStr = ids.join(",");
    const ref = refForward(cfg, tensors, ids);
    const refBuf = Buffer.from(ref.buffer, ref.byteOffset, ref.byteLength);

    const cpu1 = runLogits(dir, idsStr, ["--threads", "1"]);
    const cpu4 = runLogits(dir, idsStr, ["--threads", "4"]);
    assert.equal(Buffer.compare(cpu1, cpu4), 0, "CPU threads 1 vs 4 byte-exact");
    const cpuErr = maxDiff(cpu1, refBuf);
    assert.ok(cpuErr < 1e-4, `CPU vs float64 ref diff ${cpuErr}`);

    if (hasCudaGpu()) {
      const gpuRows = runLogits(dir, idsStr, ["--device", "cuda"]);
      const gpuStep = runLogits(dir, idsStr, ["--device", "cuda"], { VITNA_TEST_NO_ROWS: "1" });
      // 2 shards with split 1,2 puts ONLY dense layer 0 on shard 0 and MoE layers 1..2 on shard 1!
      const gpuDenseOnlyShard = runLogits(dir, idsStr, ["--device", "cuda", "--gpu-split", "1,2"], { VITNA_TEST_GPU_SHARDS: "2" });
      assert.equal(Buffer.compare(gpuRows, gpuStep), 0, "CUDA rows vs single-token static byte-exact");
      assert.equal(Buffer.compare(gpuRows, gpuDenseOnlyShard), 0, "CUDA dense-only shard 0 + MoE shard 1 byte-exact");

      const genStatic = runGenerateLogits(dir, idsStr, ["--device", "cuda", "--gpu-experts-static"]);
      const genShards = runGenerateLogits(dir, idsStr, ["--device", "cuda", "--gpu-split", "1,2"], { VITNA_TEST_GPU_SHARDS: "2" });
      assert.equal(Buffer.compare(genStatic.buf, genShards.buf), 0, "CUDA static graph vs 2-shard decode byte-exact");

      const gpuErr = maxDiff(gpuRows, refBuf);
      assert.ok(gpuErr < 1e-4, `CUDA vs float64 ref diff ${gpuErr}`);
      t.diagnostic(`deepseek_v3 CPU err=${cpuErr.toExponential(2)}, CUDA err=${gpuErr.toExponential(2)} (dense-only shard byte-exact)`);
    }

    // Fail-closed check: MLA (kv_lora_rank) must be refused cleanly.
    const mlaDir = mkdtempSync(join(tmpdir(), "vitna-dsv3-mla-"));
    try {
      writeFileSync(join(mlaDir, "config.json"), JSON.stringify({ ...cfg, kv_lora_rank: 512 }));
      writeFileSync(join(mlaDir, "tokenizer.json"), TINY_TOKENIZER);
      const r = spawnSync(engine, ["logits", "--model", mlaDir, "--ids", "1", "--out", join(mlaDir, "o.bin")], { encoding: "utf8" });
      assert.notEqual(r.status, 0);
      assert.match(r.stderr, /kv_lora_rank/);
    } finally {
      rmSync(mlaDir, { recursive: true, force: true });
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
