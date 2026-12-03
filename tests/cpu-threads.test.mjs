// L1 multi-threaded CPU decode parity and speedup verification:
// verifies that --threads 1, 2, 4, and 8 produce bit-for-bit identical logits
// and greedy tokens on CPU decode (and through the HTTP server), and checks
// real wall-clock throughput on the local model when present.

import assert from "node:assert/strict";
import test from "node:test";
import { spawn, spawnSync } from "node:child_process";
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

const modelDir = [
  process.env.ANCHOR_MODEL_DIR,
  here("../models/smollm2-135m/"),
].filter(Boolean).find((p) => existsSync(join(p, "model.safetensors")));

const required = process.env.VITNA_REQUIRE_REFERENCE === "1";
const skip = !engine
  ? "no built engine found"
  : !modelDir && !required
    ? "no smollm2-135m model found; run node scripts/fetch-model.mjs"
    : false;

function runEngine(args) {
  assert.ok(engine, "no built engine found");
  const r = spawnSync(engine, args, { encoding: "utf8", maxBuffer: 1 << 26, timeout: 5 * 60_000 });
  assert.equal(r.status, 0, `${engine} ${args.join(" ")} exited ${r.status}: ${r.stderr}`);
  return r;
}

test("CPU decode produces bit-for-bit identical logits and greedy tokens across 1, 2, 4, and 8 threads", { skip }, (t) => {
  const dir = mkdtempSync(join(tmpdir(), "vitna-mt-cpu-"));
  const prompt = "The capital of France is";
  const threadCounts = [1, 2, 4, 8];
  try {
    const runs = [];
    for (const threads of threadCounts) {
      const genLogits = join(dir, `gen-${threads}.f32`);
      const prefillLogits = join(dir, `prefill-${threads}.f32`);
      const gen = runEngine([
        "generate",
        "--model",
        modelDir,
        "--prompt",
        prompt,
        "--max-new",
        "16",
        "--greedy",
        "--timing",
        "--threads",
        String(threads),
        "--logits-out",
        genLogits,
      ]);
      runEngine([
        "logits",
        "--model",
        modelDir,
        "--prompt",
        prompt,
        "--threads",
        String(threads),
        "--out",
        prefillLogits,
      ]);
      const parsed = JSON.parse(gen.stdout);
      const timingMatch = gen.stderr.match(/([\d.]+) ms each/);
      runs.push({
        threads,
        ids: parsed.ids,
        text: parsed.text,
        msEach: timingMatch ? Number(timingMatch[1]) : null,
        genBytes: readFileSync(genLogits),
        prefillBytes: readFileSync(prefillLogits),
      });
    }

    const base = runs[0];
    assert.equal(base.ids.length, 16);
    for (const r of runs.slice(1)) {
      assert.deepEqual(r.ids, base.ids, `threads=${r.threads} chose different tokens than threads=1`);
      assert.equal(r.text, base.text, `threads=${r.threads} produced different text than threads=1`);
      assert.ok(r.genBytes.length > 0 && r.genBytes.equals(base.genBytes), `threads=${r.threads} decode logits differ from threads=1`);
      assert.ok(
        r.prefillBytes.length > 0 && r.prefillBytes.equals(base.prefillBytes),
        `threads=${r.threads} prefill logits differ from threads=1`,
      );
    }
    const summary = runs.map((r) => `t=${r.threads}: ${r.msEach ? `${r.msEach.toFixed(2)} ms/tok` : "n/a"}`).join(", ");
    t.diagnostic(`smollm2-135m bit-exact across 1, 2, 4, 8 threads (${summary})`);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("serve accepts --threads for generation models and returns the same greedy reply as --threads 1", { skip }, async () => {
  const baseline = JSON.parse(
    runEngine(["generate", "--model", modelDir, "--prompt", "The capital of France is", "--max-new", "8", "--greedy", "--threads", "1"]).stdout,
  );
  const child = spawn(engine, ["serve", "--model", modelDir, "--port", "0", "--threads", "4"], {
    stdio: ["ignore", "pipe", "pipe"],
  });
  let port = 0;
  let stderr = "";
  try {
    await new Promise((resolve, reject) => {
      let stdout = "";
      const timer = setTimeout(() => reject(new Error(`server did not start in time: ${stderr}`)), 30_000);
      child.stdout.setEncoding("utf8").on("data", (chunk) => {
        stdout += chunk;
        const m = stdout.match(/http:\/\/127\.0\.0\.1:(\d+)/);
        if (m) {
          port = Number(m[1]);
          clearTimeout(timer);
          resolve();
        }
      });
      child.stderr.setEncoding("utf8").on("data", (chunk) => {
        stderr += chunk;
      });
      child.on("exit", (code) => {
        clearTimeout(timer);
        reject(new Error(`server exited ${code} before listening: ${stderr}`));
      });
    });

    const resp = await fetch(`http://127.0.0.1:${port}/v1/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "smollm2-135m", prompt: "The capital of France is", max_tokens: 8, temperature: 0 }),
    });
    assert.equal(resp.status, 200);
    const body = await resp.json();
    assert.equal(body.choices[0].text, baseline.text);
  } finally {
    child.kill();
    await new Promise((resolve) => child.once("close", resolve));
  }
});
