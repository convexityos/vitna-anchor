// Unit and CLI contract tests for scripts/bench-llama-head-to-head.mjs:
// verifies engine selection (llama.cpp, ik-llama, ktransformers, all, and
// backwards-compatible binary path), command construction with identical
// prompts and greedy decoding, output parsers, fail-closed missing-runner
// diagnostics, and bench/history.json schema compatibility.

import assert from "node:assert/strict";
import test from "node:test";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { printedDecimals, printedValue, summarize } from "../bench/stats.mjs";
import {
  DEFAULT_PROMPT,
  buildAnchorArgs,
  buildCases,
  buildHistoryEntry,
  buildIkLlamaBenchArgs,
  buildIkLlamaCliArgs,
  buildKtransformersArgs,
  buildLlamaBenchArgs,
  normalizeEngineList,
  parseAnchorTiming,
  parseCliArgs,
  parseKtransformersOutput,
  parseLlamaBenchOutput,
  parseLlamaCliTiming,
} from "../scripts/bench-llama-head-to-head.mjs";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const SCRIPT = here("../scripts/bench-llama-head-to-head.mjs");
const history = JSON.parse(readFileSync(here("../bench/history.json"), "utf8"));

test("normalizeEngineList accepts llama.cpp, ik-llama, ktransformers, aliases, csv, and all", () => {
  assert.deepEqual(normalizeEngineList(""), ["llama.cpp"]);
  assert.deepEqual(normalizeEngineList("llama.cpp"), ["llama.cpp"]);
  assert.deepEqual(normalizeEngineList("ik-llama"), ["ik-llama"]);
  assert.deepEqual(normalizeEngineList("ik_llama.cpp"), ["ik-llama"]);
  assert.deepEqual(normalizeEngineList("ktransformers"), ["ktransformers"]);
  assert.deepEqual(normalizeEngineList("llama.cpp,ik-llama,ktransformers"), ["llama.cpp", "ik-llama", "ktransformers"]);
  assert.deepEqual(normalizeEngineList("all"), ["llama.cpp", "ik-llama", "ktransformers"]);
  assert.throws(() => normalizeEngineList("unknown-engine"), /unknown comparison engine/);
});

test("parseCliArgs distinguishes competitor engine names from backwards-compatible anchor binary paths", () => {
  const kt = parseCliArgs(["node", "script", "--engine", "ktransformers", "--runs", "5", "--threads", "4", "--json"]);
  assert.deepEqual(kt.competitors, ["ktransformers"]);
  assert.equal(kt.anchorBinArg, "");
  assert.equal(kt.runs, 5);
  assert.equal(kt.threads, 4);
  assert.equal(kt.asJson, true);

  const ik = parseCliArgs([
    "node",
    "script",
    "--engine",
    "ik-llama",
    "--ik-llama-args",
    "-fmoe -rtr",
    "--precision",
    "fast",
    "--gpu-experts-static",
  ]);
  assert.deepEqual(ik.competitors, ["ik-llama"]);
  assert.deepEqual(ik.ikLlamaExtraArgs, ["-fmoe", "-rtr"]);
  assert.equal(ik.precision, "fast");
  assert.equal(ik.gpuExpertsStatic, true);

  const legacyPath = parseCliArgs(["node", "script", "--engine", "./engine/build/Release/vitna-anchor.exe", "--runs", "2"]);
  assert.deepEqual(legacyPath.competitors, ["llama.cpp"]);
  assert.equal(legacyPath.anchorBinArg, "./engine/build/Release/vitna-anchor.exe");

  assert.throws(() => parseCliArgs(["node", "script", "--precision", "fp8"]), /--precision must be exact or fast/);
  assert.throws(() => parseCliArgs(["node", "script", "--runs", "0"]), /--runs must be a positive integer/);
  assert.throws(() => parseCliArgs(["node", "script", "--threads", "0"]), /--threads must be a positive integer/);
});

test("command builders pass identical prompt, greedy decode, and thread settings across engines", () => {
  const prompt = "The capital of France is";
  assert.equal(DEFAULT_PROMPT, prompt);

  const anchorCpu = buildAnchorArgs({
    modelDir: "/models/olmoe",
    weights: "/models/olmoe.gguf",
    device: "cpu",
    tokens: 32,
    ctx: 512,
    prompt,
    threads: 8,
  });
  assert.ok(anchorCpu.includes("--greedy"));
  assert.ok(anchorCpu.includes("--threads") && anchorCpu[anchorCpu.indexOf("--threads") + 1] === "8");
  assert.ok(!anchorCpu.includes("--device"));

  const anchorCuda = buildAnchorArgs({
    modelDir: "/models/olmoe",
    weights: "/models/olmoe.gguf",
    device: "cuda",
    tokens: 128,
    ctx: 512,
    prompt,
    threads: 8,
    precision: "fast",
    gpuExpertsStatic: true,
  });
  assert.ok(anchorCuda.includes("--device") && anchorCuda[anchorCuda.indexOf("--device") + 1] === "cuda");
  assert.ok(anchorCuda.includes("--precision") && anchorCuda[anchorCuda.indexOf("--precision") + 1] === "fast");
  assert.ok(anchorCuda.includes("--gpu-experts-static"));

  const llamaArgs = buildLlamaBenchArgs({
    weights: "/models/olmoe.gguf",
    ngl: 99,
    ncm: 30,
    genTokens: 128,
    flashAttn: 1,
    threads: 8,
    runs: 3,
  });
  assert.deepEqual(llamaArgs, ["-m", "/models/olmoe.gguf", "-ngl", "99", "-ncmoe", "30", "-fa", "1", "-t", "8", "-p", "0", "-n", "128", "-r", "3", "-o", "json"]);

  const ikBench = buildIkLlamaBenchArgs({
    weights: "/models/olmoe.gguf",
    ngl: 0,
    ncm: null,
    genTokens: 32,
    flashAttn: null,
    threads: 8,
    runs: 3,
    extraArgs: ["-fmoe"],
  });
  assert.ok(ikBench.includes("-fmoe"));
  assert.ok(ikBench.includes("-o") && ikBench[ikBench.indexOf("-o") + 1] === "json");

  const ikCli = buildIkLlamaCliArgs({
    weights: "/models/olmoe.gguf",
    prompt,
    ngl: 0,
    genTokens: 32,
    threads: 8,
    ctx: 512,
  });
  assert.ok(ikCli.includes("--temp") && ikCli[ikCli.indexOf("--temp") + 1] === "0");
  assert.ok(ikCli.includes("-p") && ikCli[ikCli.indexOf("-p") + 1] === prompt);

  const ktArgs = buildKtransformersArgs({
    modelDir: "/models/olmoe",
    weights: "/models/gguf/olmoe.gguf",
    prompt,
    genTokens: 128,
    threads: 8,
    device: "cuda",
  });
  assert.ok(ktArgs.includes("--temperature") && ktArgs[ktArgs.indexOf("--temperature") + 1] === "0");
  assert.ok(ktArgs.includes("--cpu_infer") && ktArgs[ktArgs.indexOf("--cpu_infer") + 1] === "8");
  assert.ok(ktArgs.includes("--prompt") && ktArgs[ktArgs.indexOf("--prompt") + 1] === prompt);
});

test("output parsers read vitna-anchor, llama-bench, ik_llama cli, and ktransformers outputs", () => {
  const anchor = parseAnchorTiming("timing: 5 prompt tokens in 12.500 ms; 127 tokens after the first new one in 381.000 ms, 3.0000 ms each\n");
  assert.equal(anchor.msEach, 3);
  assert.ok(Math.abs(anchor.toksPerSec - 1000 / 3) < 1e-9);
  assert.throws(() => parseAnchorTiming("no timing line"), /missing timing line/);

  const lb = parseLlamaBenchOutput(
    JSON.stringify([{ build_number: 11433, build_commit: "50569eb87", samples_ts: [293.4, 295.7, 294.3], avg_ts: 294.47 }]),
  );
  assert.equal(lb.buildNumber, 11433);
  assert.deepEqual(lb.samplesTs, [293.4, 295.7, 294.3]);

  const cli = parseLlamaCliTiming(
    "llama_perf_context_print: eval time = 1234.56 ms / 127 runs ( 9.72 ms per token, 102.87 tokens per second)\n",
  );
  assert.equal(cli.msEach, 9.72);
  assert.equal(cli.toksPerSec, 102.87);

  const ktText = parseKtransformersOutput("Eval: 127 tokens in 2.34 s (54.27 tokens/s)\n");
  assert.equal(ktText.toksPerSec, 54.27);
  const ktJson = parseKtransformersOutput(JSON.stringify({ runs_toks_per_sec: [51.2, 54.0, 52.8] }));
  assert.equal(ktJson.toksPerSec, 52.8);
  assert.throws(() => parseKtransformersOutput("no metric here"), /missing decode throughput/);
});

test("buildHistoryEntry emits records compatible with bench/history.json and tests/bench-history.test.mjs", () => {
  const [item] = buildCases("/models");
  const entry = buildHistoryEntry({
    item,
    date: "2026-12-03",
    machine: "3700x-3070",
    command: "node scripts/bench-llama-head-to-head.mjs --engine llama.cpp,ik-llama --only olmoe-cuda --runs 3 --json",
    anchorRunsToks: [312.4, 318.9, 315.2],
    anchorRunsMs: [3.201, 3.1358, 3.1726],
    competitorComparisons: [
      { label: "llama.cpp b11433 (-ngl 99 -t 8)", summaryKind: "mean", summaryValue: 294.47, runs: [293.4, 295.7, 294.3] },
      { label: "ik_llama.cpp (llama-bench, -ngl 99 -t 8)", summaryKind: "median", summaryValue: 301.2, runs: [300.1, 301.2, 302.4] },
    ],
    threads: 8,
    precision: "exact",
    gpuExpertsStatic: true,
  });

  assert.ok(history.machines[entry.machine], "machine exists in bench/history.json");
  assert.match(entry.date, /^\d{4}-\d{2}-\d{2}$/);
  for (const f of [entry.result, ...entry.also, ...entry.compare]) {
    assert.equal(f.runs.length, f.n);
    const s = summarize(f.runs, f.summary);
    const dec = printedDecimals(f.printed);
    assert.equal(Number(s.value.toFixed(dec)), printedValue(f.printed));
  }
  assert.equal(entry.compare.length, 2);
  assert.ok(entry.compare.every((c) => c.kind === "beside"));
});

test("CLI fails closed when ktransformers or ik-llama runner is absent without fabricating numbers", () => {
  for (const eng of ["ktransformers", "ik-llama"]) {
    const r = spawnSync(process.execPath, [SCRIPT, "--engine", eng, "--anchor-bin", SCRIPT, "--only", "olmoe-cpu", "--json"], {
      encoding: "utf8",
      env: { ...process.env, KTRANSFORMERS_CMD: "", KTRANSFORMERS_PYTHON: "", IK_LLAMA_BENCH: "", IK_LLAMA_CLI: "" },
    });
    assert.notEqual(r.status, 0, `${eng} must fail closed when runner is absent`);
    assert.equal(r.stdout.trim(), "", `${eng} must not emit fabricated JSON`);
  }
});
