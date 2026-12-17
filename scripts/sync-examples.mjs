#!/usr/bin/env node
// Syncs runnable up.ml + up.plot examples into website/public/examples/ and website/src/data/examples.upx.
// Modes:
//   node scripts/sync-examples.mjs          # sync SVGs and examples.upx from current examples/
//   node scripts/sync-examples.mjs --run    # install up.plot dep, run all 11 examples with -O3, then sync
//   node scripts/sync-examples.mjs --check  # verify zero raw <svg> in examples/**/*.up and website sync parity
//   node scripts/sync-examples.mjs --run --check  # verify sync parity, then install & run all 11 examples at -O3

import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const examplesDir = path.join(rootDir, "examples");
const webPublicExamplesDir = path.join(rootDir, "website", "public", "examples");
const webDataPath = path.join(rootDir, "website", "src", "data", "examples.upx");

const EXAMPLES = [
  {
    id: "01_autograd_mlp",
    category: "Autograd MLP",
    name: "Reverse-Mode Tape Training",
    summary: "Train a 2 layer SiLU MLP with Huber loss, gradient clipping, AdamW, and cosine warmup, charted with up.plot.",
    platforms: ["Autograd", "AdamW", "up.plot"],
    chartBase: "loss_curve",
    thumbBase: "loss_curve",
    extraSvgs: [],
  },
  {
    id: "02_cnn_and_rnn",
    category: "CNN & RNN",
    name: "Conv2d, LSTM, GRU, Transformer",
    summary: "Run forward passes across SimpleCnn, LSTM, GRU, and pre-norm TransformerBlock, charted with up.plot.",
    platforms: ["CNN", "LSTM", "GRU", "up.plot"],
    chartBase: "arch_metrics",
    thumbBase: "arch_metrics",
    extraSvgs: [],
  },
  {
    id: "03_llm_architectures",
    category: "LLM Decode",
    name: "Llama 3, Qwen 3, and Gemma 3",
    summary: "Decode with GQA, RoPE, KV-Cache, and Top-K/Top-P nucleus sampling across 3 families, charted with up.plot.",
    platforms: ["Llama", "Qwen", "Gemma", "up.plot"],
    chartBase: "llm_decode",
    thumbBase: "llm_decode",
    extraSvgs: [],
  },
  {
    id: "04_lora_and_rl",
    category: "LoRA & RL",
    name: "LoRA Adapter, DPO, PPO, GRPO",
    summary: "Train and merge a rank 2 LoRA adapter, compute DPO/PPO/GRPO loss, step CartPole, and chart convergence with up.plot.",
    platforms: ["LoRA", "DPO", "RL", "up.plot"],
    chartBase: "lora_rl",
    thumbBase: "lora_rl",
    extraSvgs: [],
  },
  {
    id: "05_classical_ml",
    category: "Classical ML",
    name: "PCA, KMeans, and KNN Metrics",
    summary: "Standardize features, project to 2D via PCA, cluster with KMeans, score F1, and scatter-plot with up.plot.",
    platforms: ["PCA", "KMeans", "KNN", "up.plot"],
    chartBase: "pca_clusters",
    thumbBase: "pca_clusters",
    extraSvgs: [],
  },
  {
    id: "06_edge_serving",
    category: "Edge Serving",
    name: "INT8/INT4 Quant and OpenAI SSE",
    summary: "Quantize a linear layer to INT8 and INT4, stream OpenAI SSE deltas, record p95, and chart ratios with up.plot.",
    platforms: ["INT4", "SSE", "Device", "up.plot"],
    chartBase: "quant_compression",
    thumbBase: "quant_compression",
    extraSvgs: [],
  },
  {
    id: "07_llm_hub_llama_qwen_gemma",
    category: "Model Hub LLMs",
    name: "HuggingFace & Kaggle Hub (Llama / Qwen / Gemma)",
    summary: "Fetch open-weight Llama, Qwen, and Gemma checkpoints externally via up.ml.hub.huggingface and up.ml.hub.kaggle with zero weights in git.",
    platforms: ["HF Hub", "Kaggle", "Safetensors", "up.plot"],
    chartBase: "hub_llm_overview",
    thumbBase: "termrec_llama",
    extraSvgs: ["termrec_llama", "termrec_qwen", "termrec_gemma"],
  },
  {
    id: "08_training_viz_and_progress",
    category: "Viz & Progress",
    name: "Live for-Loop ProgressBar & up.num Interop",
    summary: "Animate in-place training progress with ETA and inline sparkline, render ASCII charts, exchange NdArrayView with up.num, and export SVGs via up.plot.",
    platforms: ["ProgressBar", "up.num", "up.plot"],
    chartBase: "train_val_curve",
    thumbBase: "termrec_progress",
    extraSvgs: ["termrec_progress"],
  },
  {
    id: "09_rl_and_llm_alignment",
    category: "RL & Alignment",
    name: "Full RL Suite & LLM Alignment (DPO/IPO/KTO/ORPO/SimPO)",
    summary: "Run Q-Learning, SARSA, Double DQN, PPO, TD3, SAC alongside DoRA, QLoRA, SFT masking, RM, DPO, IPO, KTO, ORPO, SimPO, CPO, and DAPO.",
    platforms: ["TD3/SAC", "DoRA/QLoRA", "KTO/ORPO", "up.plot"],
    chartBase: "alignment_rl",
    thumbBase: "alignment_rl",
    extraSvgs: ["termrec_rl_align"],
  },
  {
    id: "10_distributed_parallelism",
    category: "Distributed",
    name: "DDP, ZeRO-3 FSDP, Megatron TP, PP 1F1B, Ring CP, MoE EP",
    summary: "Verify Megatron Column/Row TP equivalence, ZeRO-3 sharded AdamW, GPipe vs 1F1B schedules, Ring Attention CP, MoE EP, and 3D DeviceMesh memory.",
    platforms: ["FSDP", "TP/PP", "MoE EP", "up.plot"],
    chartBase: "parallel_memory",
    thumbBase: "parallel_memory",
    extraSvgs: ["termrec_distributed"],
  },
  {
    id: "11_hpo_tuning",
    category: "HPO Tuning",
    name: "TPE Bayesian, GP-UCB, MedianPruner, Hyperband & PBT",
    summary: "Optimize a real neural network using TPE, Gaussian Process Bayesian Optimization, MedianPruner, parameter importance, Hyperband, and PBT.",
    platforms: ["TPE", "GP-UCB", "Hyperband", "up.plot"],
    chartBase: "hpo_convergence",
    thumbBase: "hpo_convergence",
    extraSvgs: ["termrec_hpo"],
  },
  {
    id: "12_checkpointing_and_resume",
    category: "Checkpointing",
    name: "Atomic Checkpoints, Best-K Rotation & Exact Resume",
    summary: "Persist model weights, optimizer state, LR, and RNG seed with FNV-64a verification, keep-last-K rotation, and seamless phase 2 resume.",
    platforms: ["Checkpoint", "Safetensors", "Resume", "up.plot"],
    chartBase: "ckpt_resume",
    thumbBase: "ckpt_resume",
    extraSvgs: [],
  },
  {
    id: "13_inference_and_graph_export",
    category: "Graph & ONNX",
    name: "Native .upgraph Fusion, Compression & ONNX Export",
    summary: "Fuse operators into FusedLinearBiasAct, export .upgraph and ONNX IR v9, run zero-tape GraphInferenceSession, and compare compression ratios.",
    platforms: [".upgraph", "ONNX", "Inference", "up.plot"],
    chartBase: "graph_formats",
    thumbBase: "graph_formats",
    extraSvgs: [],
  },
  {
    id: "14_experiment_tracking_and_report",
    category: "Artifacts & Web Report",
    name: "Remote Telemetry & Interactive HTML Model Report",
    summary: "Track metrics and system telemetry via JSONL/HTTP/MLflow/W&B sinks, publish verified ModelArtifacts, and generate an interactive HTML5 web report.",
    platforms: ["Tracking", "Artifacts", "HTML Report", "up.plot"],
    chartBase: "tracking_report",
    thumbBase: "tracking_report",
    extraSvgs: [],
  },
];

function collectUpFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...collectUpFiles(full));
    } else if (entry.name.endsWith(".up")) {
      out.push(full);
    }
  }
  return out.sort();
}

function cleanStdoutForDisplay(raw) {
  // Strip ANSI escape sequences and carriage-return overwrites for readable output.txt
  return raw
    .replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "")
    .replace(/\r/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trimStart();
}

function allSvgBases(ex) {
  return [...new Set([ex.chartBase, ex.thumbBase, ...ex.extraSvgs])];
}

function buildExpectedUpx() {
  const entries = EXAMPLES.map((ex) => {
    const code = fs.readFileSync(path.join(examplesDir, ex.id, "main.up"), "utf8").trimEnd();
    const output = fs.readFileSync(path.join(examplesDir, ex.id, "output.txt"), "utf8").trimEnd();
    return {
      id: ex.id,
      category: ex.category,
      name: ex.name,
      summary: ex.summary,
      platforms: ex.platforms,
      thumbDark: `/examples/${ex.id}/${ex.thumbBase}_dark.svg`,
      thumbLight: `/examples/${ex.id}/${ex.thumbBase}_light.svg`,
      audioSrc: null,
      runCmd: `up run -O3 examples/${ex.id}/main.up`,
      repoPath: `examples/${ex.id}/main.up`,
      href: `/examples#${ex.id}`,
      githubUrl: `https://github.com/KennethanCeyer/up.ml/tree/main/examples/${ex.id}`,
      code,
      output,
    };
  });

  return (
    "// Auto-generated from runnable examples/*/main.up (rendered with up.plot) and verified stdout outputs.\n\n" +
    "export const SHOWCASE_EXAMPLES = " +
    JSON.stringify(entries, null, 4) +
    "\n"
  );
}

const args = new Set(process.argv.slice(2));
const doRun = args.has("--run");
const doCheck = args.has("--check");
const upBin = process.env.UP_BIN || "up";

// 1. Guard: zero manual <svg> string building anywhere inside examples/**/*.up
for (const upFile of collectUpFiles(examplesDir)) {
  const rel = path.relative(rootDir, upFile);
  const code = fs.readFileSync(upFile, "utf8");
  if (code.includes("<svg")) {
    console.error(`[sync-examples] FAIL: ${rel} contains manual <svg> markup; use up.plot instead.`);
    process.exit(1);
  }
}

for (const ex of EXAMPLES) {
  const srcPath = path.join(examplesDir, ex.id, "main.up");
  const code = fs.readFileSync(srcPath, "utf8");
  if (!code.includes("import up.plot")) {
    console.error(`[sync-examples] FAIL: examples/${ex.id}/main.up must import up.plot for chart rendering.`);
    process.exit(1);
  }
}

// 2. When --check is requested, verify committed examples/ and website/ are in sync BEFORE running
//    (since benchmark examples like 03 and 07 record live tok/s throughput when re-executed).
if (doCheck) {
  const expectedUpx = buildExpectedUpx();
  const currentUpx = fs.readFileSync(webDataPath, "utf8");
  if (currentUpx !== expectedUpx) {
    console.error("[sync-examples] FAIL: website/src/data/examples.upx is out of sync. Run `node scripts/sync-examples.mjs`.");
    process.exit(1);
  }
  for (const ex of EXAMPLES) {
    for (const base of allSvgBases(ex)) {
      for (const variant of ["dark", "light"]) {
        const srcSvg = path.join(examplesDir, ex.id, `${base}_${variant}.svg`);
        const dstSvg = path.join(webPublicExamplesDir, ex.id, `${base}_${variant}.svg`);
        if (!fs.existsSync(srcSvg)) {
          console.error(`[sync-examples] FAIL: missing source SVG ${srcSvg}`);
          process.exit(1);
        }
        const srcBody = fs.readFileSync(srcSvg, "utf8");
        if (!srcBody.startsWith("<svg ") || !srcBody.includes("</svg>")) {
          console.error(`[sync-examples] FAIL: invalid SVG ${srcSvg}`);
          process.exit(1);
        }
        if (!fs.existsSync(dstSvg) || srcBody !== fs.readFileSync(dstSvg, "utf8")) {
          console.error(`[sync-examples] FAIL: ${dstSvg} is out of sync with ${srcSvg}.`);
          process.exit(1);
        }
      }
    }
  }
}

// 3. Optional execution of all 11 examples at -O3
if (doRun) {
  const snapshots = new Map();
  if (doCheck) {
    for (const ex of EXAMPLES) {
      for (const variant of ["dark", "light"]) {
        const svgFile = path.join(examplesDir, ex.id, `${ex.chartBase}_${variant}.svg`);
        if (fs.existsSync(svgFile)) snapshots.set(svgFile, fs.readFileSync(svgFile));
      }
    }
  }
  console.log(`[sync-examples] Installing examples/ dependencies via \`${upBin} pkg install\`...`);
  const pkgRes = spawnSync(upBin, ["pkg", "install"], {
    cwd: examplesDir,
    stdio: "inherit",
  });
  if (pkgRes.status !== 0) {
    process.exit(pkgRes.status || 1);
  }

  try {
    for (const ex of EXAMPLES) {
      const relMain = `examples/${ex.id}/main.up`;
      console.log(`[sync-examples] Running ${upBin} run -O3 ${relMain}...`);
      const res = spawnSync(upBin, ["run", "-O3", relMain], {
        cwd: rootDir,
        env: { ...process.env, UP_ML_OFFLINE_DEMO: "1" },
        encoding: "utf8",
        timeout: 120000,
      });
      if (res.status !== 0) {
        console.error(`[sync-examples] FAIL running ${relMain}:\n${res.stderr || res.stdout}`);
        process.exit(res.status || 1);
      }
      if (!doCheck) {
        const cleaned = ex.id === "08_training_viz_and_progress" ? cleanStdoutForDisplay(res.stdout) : res.stdout;
        fs.writeFileSync(path.join(examplesDir, ex.id, "output.txt"), cleaned, "utf8");
      }
      for (const variant of ["dark", "light"]) {
        const svgFile = path.join(examplesDir, ex.id, `${ex.chartBase}_${variant}.svg`);
        const svg = fs.readFileSync(svgFile, "utf8");
        if (!svg.startsWith("<svg ") || !svg.includes("</svg>")) {
          console.error(`[sync-examples] FAIL invalid SVG generated: ${svgFile}`);
          process.exit(1);
        }
      }
    }
  } finally {
    if (doCheck) {
      for (const [svgFile, buf] of snapshots.entries()) {
        fs.writeFileSync(svgFile, buf);
      }
    }
  }
}

// 4. Write synced assets when not in --check mode
if (doCheck) {
  console.log(
    `[sync-examples] OK: all ${EXAMPLES.length} examples use up.plot (0 raw <svg> in examples/**/*.up) and website assets are in sync.`
  );
} else {
  let svgCount = 0;
  for (const ex of EXAMPLES) {
    const dstDir = path.join(webPublicExamplesDir, ex.id);
    fs.mkdirSync(dstDir, { recursive: true });
    for (const base of allSvgBases(ex)) {
      for (const variant of ["dark", "light"]) {
        const srcSvg = path.join(examplesDir, ex.id, `${base}_${variant}.svg`);
        const dstSvg = path.join(dstDir, `${base}_${variant}.svg`);
        fs.copyFileSync(srcSvg, dstSvg);
        svgCount += 1;
      }
    }
  }
  const expectedUpx = buildExpectedUpx();
  fs.writeFileSync(webDataPath, expectedUpx, "utf8");
  console.log(`[sync-examples] Synced ${EXAMPLES.length} examples (${svgCount} SVGs + website/src/data/examples.upx).`);
}
