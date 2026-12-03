#!/usr/bin/env node
// Head-to-head comparison between vitna-anchor and external inference engines
// (llama.cpp, ik_llama.cpp, ktransformers) on identical GGUF checkpoints,
// CPU and CUDA offload, with zero external deps.
//
// Usage:
//   node scripts/bench-llama-head-to-head.mjs [options]
//
// Options:
//   --engine <name|csv|path>   competitor engine(s): llama.cpp, ik-llama, ktransformers, all
//                              (or, for backwards compatibility, a path to vitna-anchor binary)
//   --compare <csv>            explicit alias for competitor engine(s)
//   --anchor-bin <path>        vitna-anchor binary path
//   --llama-bench <path>       llama.cpp llama-bench binary
//   --ik-llama-bench <path>    ik_llama.cpp llama-bench binary
//   --ik-llama-cli <path>      ik_llama.cpp llama-cli binary (prompt-matched greedy decode)
//   --ik-llama-args <str>      extra space-separated flags for ik_llama.cpp (e.g. "-fmoe -rtr")
//   --ktransformers-cmd <path> ktransformers CLI / benchmark script path
//   --ktransformers-python <p> Python interpreter with ktransformers installed
//   --models-dir <dir>         root holding olmoe-1b-7b{,-gguf} and qwen3-30b-a3b{,-gguf}
//   --prompt <text>            prompt used for greedy decode (default "The capital of France is")
//   --runs <n>                 timed runs per configuration (default 3)
//   --threads <n>              CPU thread count passed to anchor and competitors (default 8)
//   --precision <exact|fast>   vitna-anchor CUDA precision mode (default exact)
//   --gpu-experts-static       pass --gpu-experts-static to vitna-anchor CUDA runs
//   --only <csv>               subset of cases: olmoe-cuda,olmoe-cpu,qwen3-cuda,qwen3-cpu
//   --machine <id>             machine id for historyEntries (default 3700x-3070)
//   --json                     emit machine-readable JSON on stdout instead of text

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { cpus, release, type } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { summarize } from "../bench/stats.mjs";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const EXE = process.platform === "win32" ? ".exe" : "";

export const DEFAULT_PROMPT = "The capital of France is";

const ENGINE_ALIASES = new Map([
  ["llama", "llama.cpp"],
  ["llama.cpp", "llama.cpp"],
  ["llama-cpp", "llama.cpp"],
  ["llamacpp", "llama.cpp"],
  ["ik-llama", "ik-llama"],
  ["ik_llama", "ik-llama"],
  ["ik_llama.cpp", "ik-llama"],
  ["ik-llama.cpp", "ik-llama"],
  ["ktransformers", "ktransformers"],
  ["kt", "ktransformers"],
  ["all", "all"],
]);

export function normalizeEngineList(raw) {
  if (!raw) return ["llama.cpp"];
  const tokens = raw
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
  if (tokens.length === 0) return ["llama.cpp"];
  const out = [];
  for (const tok of tokens) {
    const mapped = ENGINE_ALIASES.get(tok);
    if (!mapped) {
      throw new Error(`unknown comparison engine "${tok}"; expected llama.cpp, ik-llama, ktransformers, or all`);
    }
    if (mapped === "all") {
      for (const name of ["llama.cpp", "ik-llama", "ktransformers"]) {
        if (!out.includes(name)) out.push(name);
      }
    } else if (!out.includes(mapped)) {
      out.push(mapped);
    }
  }
  return out;
}

export function isKnownEngineSpec(raw) {
  if (!raw) return false;
  const tokens = raw
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
  return tokens.length > 0 && tokens.every((t) => ENGINE_ALIASES.has(t));
}

export function parseCliArgs(argv) {
  function option(name, fallback) {
    const i = argv.indexOf(name);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1] : fallback;
  }

  const engineArg = option("--engine", "");
  const compareArg = option("--compare", "");
  let anchorBinArg = option("--anchor-bin", "");
  let competitors;
  if (compareArg) {
    competitors = normalizeEngineList(compareArg);
    if (!anchorBinArg && engineArg && !isKnownEngineSpec(engineArg)) {
      anchorBinArg = engineArg;
    }
  } else if (engineArg && isKnownEngineSpec(engineArg)) {
    competitors = normalizeEngineList(engineArg);
  } else {
    competitors = ["llama.cpp"];
    if (!anchorBinArg && engineArg) anchorBinArg = engineArg;
  }

  const precision = option("--precision", "");
  if (precision && precision !== "exact" && precision !== "fast") {
    throw new Error(`--precision must be exact or fast, not ${precision}`);
  }

  const runs = Number(option("--runs", "3"));
  const threads = Number(option("--threads", "8"));
  if (!Number.isInteger(runs) || runs < 1) throw new Error("--runs must be a positive integer");
  if (!Number.isInteger(threads) || threads < 1) throw new Error("--threads must be a positive integer");

  const onlyRaw = option("--only", "");
  const only = onlyRaw ? new Set(onlyRaw.split(",").map((s) => s.trim()).filter(Boolean)) : null;

  return {
    asJson: argv.includes("--json"),
    gpuExpertsStatic: argv.includes("--gpu-experts-static"),
    competitors,
    anchorBinArg,
    llamaBenchArg: option("--llama-bench", ""),
    ikLlamaBenchArg: option("--ik-llama-bench", ""),
    ikLlamaCliArg: option("--ik-llama-cli", ""),
    ikLlamaExtraArgs: option("--ik-llama-args", "")
      .split(/\s+/)
      .map((s) => s.trim())
      .filter(Boolean),
    ktransformersCmdArg: option("--ktransformers-cmd", ""),
    ktransformersPythonArg: option("--ktransformers-python", ""),
    modelsRoot: resolve(option("--models-dir", "D:/vitna-models")),
    prompt: option("--prompt", DEFAULT_PROMPT),
    machineId: option("--machine", "3700x-3070"),
    runs,
    threads,
    precision,
    only,
  };
}

export function buildAnchorArgs({ modelDir, weights, device, tokens, ctx, prompt = DEFAULT_PROMPT, threads = null, precision = "", gpuExpertsStatic = false }) {
  return [
    "generate",
    "--model",
    modelDir,
    "--weights",
    weights,
    "--prompt",
    prompt,
    "--max-new",
    String(tokens),
    "--greedy",
    "--timing",
    "--ctx",
    String(ctx),
    ...(device === "cuda" ? ["--device", "cuda"] : []),
    ...(device === "cpu" && threads ? ["--threads", String(threads)] : []),
    ...(device === "cuda" && precision ? ["--precision", precision] : []),
    ...(device === "cuda" && gpuExpertsStatic ? ["--gpu-experts-static"] : []),
  ];
}

export function parseAnchorTiming(stderr) {
  const m = stderr.match(
    /timing: (\d+) prompt tokens in ([\d.]+) ms; (\d+) tokens after the first new one in ([\d.]+) ms, ([\d.]+) ms each/,
  );
  if (!m) throw new Error(`missing timing line in vitna-anchor stderr: ${stderr}`);
  const msEach = Number(m[5]);
  if (!Number.isFinite(msEach) || msEach <= 0) {
    throw new Error(`invalid vitna-anchor ms/token value: ${m[5]}`);
  }
  return {
    promptTokens: Number(m[1]),
    promptMs: Number(m[2]),
    genTokens: Number(m[3]),
    genMs: Number(m[4]),
    msEach,
    toksPerSec: 1000 / msEach,
  };
}

export function buildLlamaBenchArgs({ weights, ngl, ncm, genTokens, flashAttn, threads, runs }) {
  return [
    "-m",
    weights,
    "-ngl",
    String(ngl),
    ...(ncm !== null && ncm !== undefined ? ["-ncmoe", String(ncm)] : []),
    ...(flashAttn !== null && flashAttn !== undefined ? ["-fa", String(flashAttn)] : []),
    "-t",
    String(threads),
    "-p",
    "0",
    "-n",
    String(genTokens),
    "-r",
    String(runs),
    "-o",
    "json",
  ];
}

export function parseLlamaBenchOutput(stdout) {
  const parsed = JSON.parse(stdout);
  const row = Array.isArray(parsed) ? parsed[0] : parsed;
  if (!row || !Array.isArray(row.samples_ts) || row.samples_ts.length === 0) {
    throw new Error(`unexpected llama-bench JSON output: ${stdout.slice(0, 300)}`);
  }
  return {
    buildNumber: row.build_number ?? null,
    buildCommit: row.build_commit ?? null,
    samplesTs: row.samples_ts.map(Number),
    avgTs: Number(row.avg_ts),
  };
}

export function buildIkLlamaBenchArgs({ weights, ngl, ncm, genTokens, flashAttn, threads, runs, extraArgs = [] }) {
  return [
    "-m",
    weights,
    "-ngl",
    String(ngl),
    ...(ncm !== null && ncm !== undefined ? ["-ot", `blk\\.(?:${ncm}|[0-9]+)\\.ffn_.*_exps\\.=CPU`] : []),
    ...(flashAttn !== null && flashAttn !== undefined ? ["-fa", String(flashAttn)] : []),
    "-t",
    String(threads),
    "-p",
    "0",
    "-n",
    String(genTokens),
    "-r",
    String(runs),
    "-o",
    "json",
    ...extraArgs,
  ];
}

export function buildIkLlamaCliArgs({ weights, prompt = DEFAULT_PROMPT, ngl, genTokens, threads, ctx = 512, extraArgs = [] }) {
  return [
    "-m",
    weights,
    "-p",
    prompt,
    "-n",
    String(genTokens),
    "-c",
    String(ctx),
    "--temp",
    "0",
    "--top-k",
    "1",
    "--top-p",
    "1",
    "-ngl",
    String(ngl),
    "-t",
    String(threads),
    "--no-display-prompt",
    ...extraArgs,
  ];
}

export function parseLlamaCliTiming(text) {
  // Matches llama.cpp / ik_llama.cpp llama-cli eval timing output:
  // "llama_perf_context_print: eval time = 1234.56 ms / 127 runs ( 9.72 ms per token, 102.87 tokens per second)"
  const tps = text.match(/eval time\s*=\s*[\d.]+\s*ms\s*\/\s*\d+\s*(?:runs|tokens)[^(\n]*\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)/i);
  if (tps) {
    const msEach = Number(tps[1]);
    const toksPerSec = Number(tps[2]);
    if (Number.isFinite(toksPerSec) && toksPerSec > 0) {
      return { msEach, toksPerSec };
    }
  }
  const alt = text.match(/eval[^,\n]*?([\d.]+)\s*tokens\s*(?:per second|\/s)/i);
  if (alt) {
    const toksPerSec = Number(alt[1]);
    if (Number.isFinite(toksPerSec) && toksPerSec > 0) {
      return { msEach: 1000 / toksPerSec, toksPerSec };
    }
  }
  throw new Error(`missing eval timing line in llama-cli output: ${text.slice(0, 400)}`);
}

export function buildKtransformersArgs({ modelDir, weights, prompt = DEFAULT_PROMPT, genTokens, threads, device }) {
  return [
    "-m",
    "ktransformers.local_chat",
    "--model_path",
    modelDir,
    "--gguf_path",
    dirname(weights),
    "--cpu_infer",
    String(threads),
    "--max_new_tokens",
    String(genTokens),
    "--temperature",
    "0",
    "--top_p",
    "1",
    "--prompt",
    prompt,
    ...(device === "cpu" ? ["--force_think", "false"] : []),
  ];
}

export function parseKtransformersOutput(output) {
  const trimmed = output.trim();
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed.runs_toks_per_sec) && parsed.runs_toks_per_sec.length > 0) {
        const samples = parsed.runs_toks_per_sec.map(Number);
        const med = summarize(samples, "median").value;
        return { samplesTs: samples, toksPerSec: med, msEach: 1000 / med };
      }
      const val = Number(parsed.toks_per_sec ?? parsed.tokens_per_second ?? parsed.decode_tps);
      if (Number.isFinite(val) && val > 0) {
        return { samplesTs: [val], toksPerSec: val, msEach: 1000 / val };
      }
    } catch {
      // Fall through to text regex matching.
    }
  }
  // Matches ktransformers console output, e.g.:
  // "Eval: 127 tokens in 2.34 s (54.27 tokens/s)" or "decode throughput: 54.27 tokens/s"
  const patterns = [
    /(?:eval|decode|generation)[^\n]*?\(\s*([\d.]+)\s*(?:tokens\/s|tok\/s|tokens per second)\s*\)/i,
    /(?:eval|decode|generation|throughput)[^\n]*?([\d.]+)\s*(?:tokens\/s|tok\/s|tokens per second)/i,
    /([\d.]+)\s*tokens\/s/i,
  ];
  for (const re of patterns) {
    const m = output.match(re);
    if (m) {
      const toksPerSec = Number(m[1]);
      if (Number.isFinite(toksPerSec) && toksPerSec > 0) {
        return { samplesTs: [toksPerSec], toksPerSec, msEach: 1000 / toksPerSec };
      }
    }
  }
  throw new Error(`missing decode throughput figure in ktransformers output: ${output.slice(0, 400)}`);
}

function formatPrinted(value) {
  if (value >= 100) return value.toFixed(1);
  if (value >= 10) return value.toFixed(1);
  return value.toFixed(2);
}

export function buildHistoryEntry({
  item,
  date,
  gate = "head-to-head",
  machine = "3700x-3070",
  command,
  readme = "Speed beside llama.cpp",
  anchorRunsToks,
  anchorRunsMs,
  competitorComparisons,
  threads,
  precision,
  gpuExpertsStatic,
}) {
  const anchorMedian = summarize(anchorRunsToks, "median").value;
  const anchorMsMedian = summarize(anchorRunsMs, "median").value;
  const modeNote =
    item.device === "cuda"
      ? `${gpuExpertsStatic ? "static-resident " : ""}${precision || "exact"} CUDA`
      : `${threads} CPU threads`;
  return {
    id: `${item.id}-${date}`,
    date,
    gate,
    what: `${item.model} ${item.weightsLabel} on ${item.device}: vitna-anchor (${modeNote}) head-to-head`,
    machine,
    model: item.model,
    weights: item.weightsLabel,
    device: item.device,
    command,
    readme,
    result: {
      printed: formatPrinted(anchorMedian),
      unit: item.device === "cpu" ? `tokens a second (${threads} CPU threads)` : "tokens a second",
      summary: "median",
      n: anchorRunsToks.length,
      runs: anchorRunsToks,
    },
    also: [
      {
        printed: anchorMsMedian >= 10 ? anchorMsMedian.toFixed(1) : anchorMsMedian.toFixed(2),
        unit: "ms a token",
        summary: "median",
        n: anchorRunsMs.length,
        runs: anchorRunsMs,
      },
    ],
    compare: competitorComparisons.map((c) => ({
      kind: "beside",
      label: c.label,
      printed: formatPrinted(c.summaryValue),
      unit: "tokens a second",
      summary: c.summaryKind,
      n: c.runs.length,
      runs: c.runs,
    })),
  };
}

export function buildCases(modelsRoot) {
  return [
    {
      id: "olmoe-cuda",
      model: "OLMoE-1B-7B",
      weightsLabel: "Q4_K_M",
      device: "cuda",
      modelDir: join(modelsRoot, "olmoe-1b-7b"),
      weights: join(modelsRoot, "olmoe-1b-7b-gguf", "olmoe-1b-7b-0924-q4_k_m.gguf"),
      tokens: 128,
      ctx: 512,
      llama: { ngl: 99, ncm: null, flashAttn: 1 },
    },
    {
      id: "olmoe-cpu",
      model: "OLMoE-1B-7B",
      weightsLabel: "Q4_K_M",
      device: "cpu",
      modelDir: join(modelsRoot, "olmoe-1b-7b"),
      weights: join(modelsRoot, "olmoe-1b-7b-gguf", "olmoe-1b-7b-0924-q4_k_m.gguf"),
      tokens: 32,
      ctx: 512,
      llama: { ngl: 0, ncm: null, flashAttn: null },
    },
    {
      id: "qwen3-cuda",
      model: "Qwen3-30B-A3B",
      weightsLabel: "Q4_K_M",
      device: "cuda",
      modelDir: join(modelsRoot, "qwen3-30b-a3b"),
      weights: join(modelsRoot, "qwen3-30b-a3b-gguf", "Qwen3-30B-A3B-Q4_K_M.gguf"),
      tokens: 128,
      ctx: 512,
      llama: { ngl: 99, ncm: 30, flashAttn: 1 },
    },
    {
      id: "qwen3-cpu",
      model: "Qwen3-30B-A3B",
      weightsLabel: "Q4_K_M",
      device: "cpu",
      modelDir: join(modelsRoot, "qwen3-30b-a3b"),
      weights: join(modelsRoot, "qwen3-30b-a3b-gguf", "Qwen3-30B-A3B-Q4_K_M.gguf"),
      tokens: 16,
      ctx: 512,
      llama: { ngl: 0, ncm: null, flashAttn: null },
    },
  ];
}

function findExecutable(explicit, envVar, defaults) {
  const candidates = [explicit, process.env[envVar], ...defaults].filter(Boolean);
  for (const c of candidates) {
    if (existsSync(c)) return resolve(c);
  }
  return explicit ? resolve(explicit) : "";
}

function runCommandChecked(bin, args, label) {
  const r = spawnSync(bin, args, { encoding: "utf8", maxBuffer: 1 << 26 });
  if (r.error) {
    throw new Error(`${label} could not start (${bin}): ${r.error.message}`);
  }
  if (r.status !== 0) {
    throw new Error(`${label} failed (${r.status}): ${r.stderr || r.stdout}`);
  }
  return r;
}

function main() {
  const cfg = parseCliArgs(process.argv);

  const anchorBin = findExecutable(cfg.anchorBinArg, "VITNA_ENGINE", [
    join(ROOT, `engine/vitna-anchor${EXE}`),
    join(ROOT, `engine/build/Release/vitna-anchor${EXE}`),
    join(ROOT, `engine/build/vitna-anchor${EXE}`),
  ]);
  if (!anchorBin || !existsSync(anchorBin)) {
    throw new Error(`vitna-anchor binary not found; pass --anchor-bin <path> (checked ${anchorBin || "default build paths"})`);
  }

  const llamaBench = findExecutable(cfg.llamaBenchArg, "LLAMA_BENCH", [
    "D:/vitna-tools/llama-b11433/bin/llama-bench.exe",
    "/usr/local/bin/llama-bench",
  ]);
  const ikLlamaBench = findExecutable(cfg.ikLlamaBenchArg, "IK_LLAMA_BENCH", [
    "D:/vitna-tools/ik_llama.cpp/build/bin/Release/llama-bench.exe",
    "D:/vitna-tools/ik_llama.cpp/build/bin/llama-bench.exe",
    "/usr/local/bin/ik-llama-bench",
  ]);
  const ikLlamaCli = findExecutable(cfg.ikLlamaCliArg, "IK_LLAMA_CLI", [
    "D:/vitna-tools/ik_llama.cpp/build/bin/Release/llama-cli.exe",
    "D:/vitna-tools/ik_llama.cpp/build/bin/llama-cli.exe",
    "/usr/local/bin/ik-llama-cli",
  ]);
  const ktransformersCmd = cfg.ktransformersCmdArg || process.env.KTRANSFORMERS_CMD || "";
  const ktransformersPython = cfg.ktransformersPythonArg || process.env.KTRANSFORMERS_PYTHON || "";

  if (cfg.competitors.includes("llama.cpp") && (!llamaBench || !existsSync(llamaBench))) {
    throw new Error("llama.cpp llama-bench binary not found; pass --llama-bench <path>");
  }
  if (cfg.competitors.includes("ik-llama")) {
    const hasBench = ikLlamaBench && existsSync(ikLlamaBench);
    const hasCli = ikLlamaCli && existsSync(ikLlamaCli);
    if (!hasBench && !hasCli) {
      throw new Error("ik_llama.cpp binary not found; pass --ik-llama-bench <path> or --ik-llama-cli <path>");
    }
  }
  if (cfg.competitors.includes("ktransformers")) {
    if (!ktransformersCmd && !ktransformersPython) {
      throw new Error(
        "ktransformers runner not configured; pass --ktransformers-python <python> (Linux + CUDA with ktransformers installed) or --ktransformers-cmd <path>",
      );
    }
  }

  const cases = buildCases(cfg.modelsRoot);
  const selected = cfg.only ? cases.filter((c) => cfg.only.has(c.id)) : cases;
  if (selected.length === 0) throw new Error("--only matched no benchmark cases");
  for (const c of selected) {
    if (!existsSync(c.modelDir)) throw new Error(`missing model directory: ${c.modelDir}`);
    if (!existsSync(c.weights)) throw new Error(`missing GGUF weights: ${c.weights}`);
  }

  const gpuQuery = spawnSync("nvidia-smi", ["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], {
    encoding: "utf8",
  });
  const measuredAt = new Date().toISOString();
  const dateStr = measuredAt.slice(0, 10);

  const report = {
    measuredAt,
    machine: `${cpus()[0].model.trim()}, ${type()} ${release()}`,
    gpu: gpuQuery.status === 0 ? gpuQuery.stdout.trim().split("\n")[0] : "unavailable",
    engine: anchorBin,
    competitors: cfg.competitors,
    llamaBench: cfg.competitors.includes("llama.cpp") ? llamaBench : null,
    ikLlamaBench: cfg.competitors.includes("ik-llama") ? ikLlamaBench || null : null,
    ikLlamaCli: cfg.competitors.includes("ik-llama") ? ikLlamaCli || null : null,
    ktransformers: cfg.competitors.includes("ktransformers") ? ktransformersCmd || ktransformersPython : null,
    prompt: cfg.prompt,
    runs: cfg.runs,
    threads: cfg.threads,
    precision: cfg.precision || "exact",
    gpuExpertsStatic: cfg.gpuExpertsStatic,
    results: [],
    historyEntries: [],
  };

  function runAnchorOnce(item) {
    const args = buildAnchorArgs({
      ...item,
      prompt: cfg.prompt,
      threads: cfg.threads,
      precision: cfg.precision,
      gpuExpertsStatic: cfg.gpuExpertsStatic,
    });
    const r = runCommandChecked(anchorBin, args, "vitna-anchor");
    return parseAnchorTiming(r.stderr);
  }

  for (const item of selected) {
    if (!cfg.asJson) {
      console.error(
        `Running ${item.id} (${item.model} ${item.weightsLabel}, ${item.device}, n=${item.tokens}, r=${cfg.runs}, engines=${cfg.competitors.join(",")})...`,
      );
    }
    // Warm OS file cache once before timed vitna-anchor runs, matching bench-decode/bench-experts.
    runAnchorOnce(item);
    const anchorRuns = [];
    for (let i = 0; i < cfg.runs; i++) anchorRuns.push(runAnchorOnce(item));
    const anchorToks = anchorRuns.map((r) => Number(r.toksPerSec.toFixed(4)));
    const anchorMs = anchorRuns.map((r) => Number(r.msEach.toFixed(4)));

    const compMap = {};
    const compHistory = [];
    let llamaCppSummary = undefined;

    if (cfg.competitors.includes("llama.cpp")) {
      const args = buildLlamaBenchArgs({
        weights: item.weights,
        ngl: item.llama.ngl,
        ncm: item.llama.ncm,
        genTokens: item.tokens,
        flashAttn: item.llama.flashAttn,
        threads: cfg.threads,
        runs: cfg.runs,
      });
      const r = runCommandChecked(llamaBench, args, "llama-bench");
      const parsed = parseLlamaBenchOutput(r.stdout);
      const meanTs = summarize(parsed.samplesTs, "mean").value;
      const medianTs = summarize(parsed.samplesTs, "median").value;
      llamaCppSummary = {
        buildNumber: parsed.buildNumber,
        buildCommit: parsed.buildCommit,
        runsToksPerSec: parsed.samplesTs,
        meanToksPerSec: meanTs,
        medianToksPerSec: medianTs,
        args,
      };
      compMap["llama.cpp"] = llamaCppSummary;
      compHistory.push({
        label: `llama.cpp b${parsed.buildNumber ?? "unknown"} (-ngl ${item.llama.ngl}${item.llama.ncm !== null ? ` -ncmoe ${item.llama.ncm}` : ""} -t ${cfg.threads})`,
        summaryKind: "mean",
        summaryValue: meanTs,
        runs: parsed.samplesTs,
      });
    }

    if (cfg.competitors.includes("ik-llama")) {
      let ikRes;
      if (ikLlamaBench && existsSync(ikLlamaBench)) {
        const args = buildIkLlamaBenchArgs({
          weights: item.weights,
          ngl: item.llama.ngl,
          ncm: item.llama.ncm,
          genTokens: item.tokens,
          flashAttn: item.llama.flashAttn,
          threads: cfg.threads,
          runs: cfg.runs,
          extraArgs: cfg.ikLlamaExtraArgs,
        });
        const r = runCommandChecked(ikLlamaBench, args, "ik_llama.cpp llama-bench");
        const parsed = parseLlamaBenchOutput(r.stdout);
        ikRes = {
          mode: "llama-bench",
          buildNumber: parsed.buildNumber,
          buildCommit: parsed.buildCommit,
          runsToksPerSec: parsed.samplesTs,
          meanToksPerSec: summarize(parsed.samplesTs, "mean").value,
          medianToksPerSec: summarize(parsed.samplesTs, "median").value,
          args,
        };
      } else {
        const args = buildIkLlamaCliArgs({
          weights: item.weights,
          prompt: cfg.prompt,
          ngl: item.llama.ngl,
          genTokens: item.tokens,
          threads: cfg.threads,
          ctx: item.ctx,
          extraArgs: cfg.ikLlamaExtraArgs,
        });
        runCommandChecked(ikLlamaCli, args, "ik_llama.cpp warmup");
        const samples = [];
        for (let i = 0; i < cfg.runs; i++) {
          const r = runCommandChecked(ikLlamaCli, args, "ik_llama.cpp llama-cli");
          const t = parseLlamaCliTiming(`${r.stdout}\n${r.stderr}`);
          samples.push(Number(t.toksPerSec.toFixed(4)));
        }
        ikRes = {
          mode: "llama-cli",
          runsToksPerSec: samples,
          meanToksPerSec: summarize(samples, "mean").value,
          medianToksPerSec: summarize(samples, "median").value,
          args,
        };
      }
      compMap["ik-llama"] = ikRes;
      compHistory.push({
        label: `ik_llama.cpp (${ikRes.mode}, -ngl ${item.llama.ngl} -t ${cfg.threads})`,
        summaryKind: "median",
        summaryValue: ikRes.medianToksPerSec,
        runs: ikRes.runsToksPerSec,
      });
    }

    if (cfg.competitors.includes("ktransformers")) {
      const bin = ktransformersCmd || ktransformersPython;
      const args = ktransformersCmd
        ? [
            "--model-dir",
            item.modelDir,
            "--weights",
            item.weights,
            "--prompt",
            cfg.prompt,
            "--max-new",
            String(item.tokens),
            "--threads",
            String(cfg.threads),
            "--device",
            item.device,
          ]
        : buildKtransformersArgs({
            modelDir: item.modelDir,
            weights: item.weights,
            prompt: cfg.prompt,
            genTokens: item.tokens,
            threads: cfg.threads,
            device: item.device,
          });
      runCommandChecked(bin, args, "ktransformers warmup");
      const samples = [];
      for (let i = 0; i < cfg.runs; i++) {
        const r = runCommandChecked(bin, args, "ktransformers");
        const parsed = parseKtransformersOutput(`${r.stdout}\n${r.stderr}`);
        samples.push(Number(parsed.toksPerSec.toFixed(4)));
      }
      const ktRes = {
        runsToksPerSec: samples,
        meanToksPerSec: summarize(samples, "mean").value,
        medianToksPerSec: summarize(samples, "median").value,
        args,
      };
      compMap.ktransformers = ktRes;
      compHistory.push({
        label: `ktransformers (--cpu_infer ${cfg.threads})`,
        summaryKind: "median",
        summaryValue: ktRes.medianToksPerSec,
        runs: samples,
      });
    }

    const row = {
      id: item.id,
      model: item.model,
      weights: item.weightsLabel,
      device: item.device,
      tokens: item.tokens,
      anchor: {
        runsToksPerSec: anchorToks,
        runsMsEach: anchorMs,
        medianToksPerSec: summarize(anchorToks, "median").value,
        medianMsEach: summarize(anchorMs, "median").value,
      },
      ...(llamaCppSummary ? { llamaCpp: llamaCppSummary } : {}),
      competitors: compMap,
    };
    report.results.push(row);
    report.historyEntries.push(
      buildHistoryEntry({
        item,
        date: dateStr,
        machine: cfg.machineId,
        command: `node scripts/bench-llama-head-to-head.mjs --engine ${cfg.competitors.join(",")} --only ${item.id} --runs ${cfg.runs} --threads ${cfg.threads}${cfg.precision ? ` --precision ${cfg.precision}` : ""}${cfg.gpuExpertsStatic ? " --gpu-experts-static" : ""} --json`,
        anchorRunsToks: anchorToks,
        anchorRunsMs: anchorMs,
        competitorComparisons: compHistory,
        threads: cfg.threads,
        precision: cfg.precision,
        gpuExpertsStatic: cfg.gpuExpertsStatic,
      }),
    );
  }

  if (cfg.asJson) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    console.log(`machine: ${report.machine}; GPU: ${report.gpu}`);
    for (const r of report.results) {
      const parts = [
        `${r.id}: anchor median=${r.anchor.medianToksPerSec.toFixed(2)} tok/s (${r.anchor.medianMsEach.toFixed(2)} ms/tok, runs=${r.anchor.runsToksPerSec.join(",")})`,
      ];
      for (const [name, c] of Object.entries(r.competitors)) {
        const tag = c.buildNumber ? `${name} b${c.buildNumber}` : name;
        parts.push(
          `${tag} mean=${c.meanToksPerSec.toFixed(2)} tok/s (median=${c.medianToksPerSec.toFixed(2)}, runs=${c.runsToksPerSec.join(",")})`,
        );
      }
      console.log(parts.join(" | "));
    }
  }
}

const isMain = process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url;
if (isMain) {
  main();
}
