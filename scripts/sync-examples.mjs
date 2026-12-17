#!/usr/bin/env node
// Syncs runnable up.ml + up.plot + termrec examples into website/public/examples/ and website/src/data/examples.upx.
// Modes:
//   node scripts/sync-examples.mjs          # sync SVGs and examples.upx from current examples/
//   node scripts/sync-examples.mjs --run    # install up.plot dep, run all 14 examples with -O3, then sync
//   node scripts/sync-examples.mjs --check  # verify zero raw <svg> in examples/**/*.up and website sync parity
//   node scripts/sync-examples.mjs --run --check  # verify sync parity, then install & run all 14 examples at -O3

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
    name: "Reverse-Mode Tape Training & Inference",
    summary: "Trains a 2-layer SiLU MLP with Huber loss, gradient clipping, AdamW, and cosine annealing, then runs inference on trained and unseen vectors.",
    inferenceNote: "Input [1.0, 0.0, 0.5, -0.5] predicts 1.4966 (target 1.5000); unseen [0.5, 0.5, 0.1, -0.1] predicts 0.9811.",
    platforms: ["Autograd", "AdamW", "Inference"],
    chartBase: "loss_curve",
    termrecBase: "termrec",
    thumbBase: "loss_curve",
    extraSvgs: ["termrec"],
    snippet: `eng = AutogradEngine(deviceCpu(), 42)
fc1 = LinearLayer(eng, 4, 16)
fc2 = LinearLayer(eng, 16, 1)
opt = AdamWOptimizer(params, 0.025, 0.9, 0.999, 1e-8, 0.01)
sched = CosineAnnealingScheduler(5, 60, 0.025, 0.002)

for step in range(60) {
    eng.clearTape(); opt.zeroGrad()
    pred = fc2.forward(eng, eng.silu(fc1.forward(eng, xs)))
    loss = eng.huberLoss(pred, ys, 1.0)
    eng.backward(loss)
    _ = clipGradNorm(params, 1.0)
    _ = sched.stepAdamW(opt); opt.step()
}

# Inference on unseen input
q = eng.makeTensor([1, 4], [0.5, 0.5, 0.1, -0.1], false)
y = fc2.forward(eng, eng.silu(fc1.forward(eng, q)))`,
  },
  {
    id: "02_cnn_and_rnn",
    category: "CNN & RNN",
    name: "Conv2d, LSTM, GRU & Transformer Forward",
    summary: "Runs forward inference across a 2D image classifier (SimpleCnn), sequence encoders (LSTM, GRU), and a pre-norm TransformerBlock.",
    inferenceNote: "SimpleCnn([1,6,6]) outputs logits [-0.3575, 0.8714] -> pred_class=1; LSTM/GRU/Transformer emit sequence states.",
    platforms: ["CNN", "LSTM", "GRU", "Transformer"],
    chartBase: "arch_metrics",
    termrecBase: "termrec",
    thumbBase: "arch_metrics",
    extraSvgs: ["termrec"],
    snippet: `eng = AutogradEngine(deviceCpu(), 11)

cnn = SimpleCnn(eng, 1, 6, 6, 2)
cnnOut = cnn.forward(eng, eng.randnTensor([1, 6, 6], 0.5, false))

lstm = LstmLayer(eng, 8, 8)
gru = GruLayer(eng, 8, 8)
lstmOut = lstm.forwardSeq(eng, seq)
gruOut = gru.forwardSeq(eng, seq)

tb = TransformerBlock(eng, 16, 32)
tbOut = tb.forward(eng, eng.randnTensor([4, 16], 0.3, false))`,
  },
  {
    id: "03_llm_architectures",
    category: "LLM Decode",
    name: "Llama 3, Qwen 3 & Gemma 3 KV-Cache Decode",
    summary: "Decodes 24 autoregressive tokens from prompt IDs [1, 17, 42] using GQA, RoPE, KV-Cache, and Top-K/Top-P nucleus sampling across 3 LLM families.",
    inferenceNote: "Prompt [1, 17, 42] decodes 24 tokens with Top-K=32, Top-P=0.90, T=0.7 at 670-890 tok/s on CPU.",
    platforms: ["Llama 3", "Qwen 3", "Gemma 3", "KV-Cache"],
    chartBase: "llm_decode",
    termrecBase: "termrec",
    thumbBase: "llm_decode",
    extraSvgs: ["termrec"],
    snippet: `llamaCfg = llamaConfig(1024, 96, 256, 4, 4, 2)
qwenCfg  = qwenConfig(1024, 96, 256, 4, 4, 2, true)
gemmaCfg = gemmaConfig(1024, 96, 256, 4, 4, 2)

prompt = [1, 17, 42]
outLlama = llmGenerateSampled(LlmModel(llamaCfg, deviceCpu(), 11), prompt, 24, 0.7, 32, 0.90, 2026)
outQwen  = llmGenerateSampled(LlmModel(qwenCfg,  deviceCpu(), 17), prompt, 24, 0.7, 32, 0.90, 2026)
outGemma = llmGenerateSampled(LlmModel(gemmaCfg, deviceCpu(), 23), prompt, 24, 0.7, 32, 0.90, 2026)`,
  },
  {
    id: "04_lora_and_rl",
    category: "LoRA & RL",
    name: "LoRA Adapter Merge, DPO/PPO/GRPO & DQN",
    summary: "Fine-tunes a rank-2 LoRA adapter, verifies bit-exact inference after mergeIntoBase(), computes DPO/PPO/GRPO losses, and steps a CartPole DQN policy.",
    inferenceNote: "Pre-merge and post-merge LoRA outputs match exactly (max_diff=0.000000); DQN selects initial action 1.",
    platforms: ["LoRA", "DPO", "GRPO", "DQN"],
    chartBase: "lora_rl",
    termrecBase: "termrec",
    thumbBase: "lora_rl",
    extraSvgs: ["termrec"],
    snippet: `base = LinearLayer(eng, 8, 4)
lora = LoRALinear(eng, base.weight, 2, 4.0)
opt = AdamWOptimizer(lora.trainableParams(), 0.03, 0.9, 0.999, 1e-8, 0.0)
for step in range(30) {
    eng.clearTape(); opt.zeroGrad()
    loss = eng.mseLoss(lora.forward(eng, x), target)
    eng.backward(loss); opt.step()
}
preMerge = lora.forward(eng, x)
mergedW = lora.mergeIntoBase()
postMerge = eng.matmul(x, mergedW)  # max_diff == 0.000000`,
  },
  {
    id: "05_classical_ml",
    category: "Classical ML",
    name: "StandardScaler, PCA, KMeans & KNN Inference",
    summary: "Standardizes 3D feature vectors, projects them to 2D via PCA, clusters with KMeans, and classifies two unseen 3D queries with KNN.",
    inferenceNote: "Unseen [0.20, 0.15, 0.10] projects to [-1.75, -0.01] -> class 0; [5.10, 4.90, 5.00] -> class 1.",
    platforms: ["PCA", "KMeans", "KNN"],
    chartBase: "pca_clusters",
    termrecBase: "termrec",
    thumbBase: "pca_clusters",
    extraSvgs: ["termrec"],
    snippet: `scaler = StandardScaler(); scaler.fit(raw)
xs = scaler.transform(raw)
pca = Pca(2); pca.fit(xs, 30)
knn = KnnClassifier(3); knn.fit(xs, ys)

# Inference on unseen 3D feature vectors
queries = [[0.2, 0.15, 0.1], [5.1, 4.9, 5.0]]
qScaled = scaler.transform(queries)
qProj = pca.transform(qScaled)
qPreds = knn.predict(qScaled)  # [0, 1]`,
  },
  {
    id: "06_edge_serving",
    category: "Edge Serving",
    name: "INT8/INT4 Quantized Inference & OpenAI SSE",
    summary: "Quantizes a 128x128 layer to INT8 (3.88x) and group-32 INT4 (6.40x), compares FP32/INT8/INT4 matvec inference error, and streams OpenAI SSE deltas.",
    inferenceNote: "y[0]: FP32=-1.4001, INT8=-1.4036 (max_err=0.0064), INT4=-1.4319 (max_err=0.0652) + SSE chunk stream.",
    platforms: ["INT8", "INT4", "SSE", "Device"],
    chartBase: "quant_compression",
    termrecBase: "termrec",
    thumbBase: "quant_compression",
    extraSvgs: ["termrec"],
    snippet: `q8 = QuantizedLinearInt8(w, 128, 128)
q4 = QuantizedLinearInt4(w, 128, 128, 32)
yQ8 = q8.matvec(xIn)
yQ4 = q4.matvec(xIn)

with withDevice(DeviceContext(), deviceAuto()) as dev {
    srv = EdgeServingEngine("llama-3.2-1b-int4", 8192)
    queue = BatchInferenceQueue(4)
    queue.enqueue("req-1", "Summarize KV-Cache decoding")
    resps = queue.flushBatch(srv, 118.4)
    sse = srv.formatSseDelta("req-1", "KV-Cache reuses past keys.")
}`,
  },
  {
    id: "07_llm_hub_llama_qwen_gemma",
    category: "Model Hub LLMs",
    name: "HuggingFace & Kaggle Hub (Llama / Qwen / Gemma)",
    summary: "Resolves and caches external open-weight Safetensors checkpoints via up.ml.hub.huggingface and up.ml.hub.kaggle, then decodes Llama, Qwen, and Gemma 3.",
    inferenceNote: "Resolves HF/Kaggle model URLs, loads cached Safetensors weights, and decodes Llama (12 tok), Qwen (12 tok), Gemma 3.",
    platforms: ["HF Hub", "Kaggle", "Safetensors"],
    chartBase: "hub_llm_overview",
    termrecBase: "termrec_llama",
    thumbBase: "termrec_llama",
    extraSvgs: ["termrec_llama", "termrec_qwen", "termrec_gemma"],
    snippet: `import up.ml.hub.huggingface
import up.ml.hub.kaggle

# Resolve & cache open-weight checkpoints externally (zero weights in git)
llamaUrl = hfResolveUrl("HuggingFaceTB/SmolLM2-135M-Instruct", "model.safetensors")
qwenUrl  = hfResolveUrl("Qwen/Qwen3-0.6B", "model.safetensors")
gemmaUrl = kaggleResolveModelUrl("google", "gemma-3", "transformers", "gemma-3-1b-it", 1)

# Load local cached Safetensors checkpoint and decode with KV-Cache
loaded = loadLlmFromDir(cacheDir, deviceCpu())
outIds = llmGenerateSampled(loaded.model, promptIds, 12, 0.7, 32, 0.90, 42)`,
  },
  {
    id: "08_training_viz_and_progress",
    category: "Viz & Progress",
    name: "Live for-Loop ProgressBar, ASCII Chart & up.num",
    summary: "Animates an in-place ANSI ProgressBar with sparklines, renders terminal ASCII loss curves and confusion matrices, and shares NdArrayView with up.num.",
    inferenceNote: "40 steps drop loss 0.4286 -> 0.0052; prints confusion matrix (5/6 correct) and zero-copy NdArrayView [4, 16].",
    platforms: ["ProgressBar", "ASCII Plot", "up.num"],
    chartBase: "train_val_curve",
    termrecBase: "termrec_progress",
    thumbBase: "termrec_progress",
    extraSvgs: ["termrec_progress"],
    snippet: `bar = ProgressBar("mlp-train", 40)
for step in range(40) {
    # ... forward, backward, AdamW step ...
    bar.update(step + 1, lossVal, "val=" + formatFloat(valLoss, 4))
}
bar.finish()
print(asciiLineChart("Training Huber Loss (40 steps)", losses, 46, 7))
print(confusionMatrixAscii(yTrue, yPred, ["c0", "c1"]))`,
  },
  {
    id: "09_rl_and_llm_alignment",
    category: "RL & Alignment",
    name: "RL Suite (PPO/TD3/SAC) & Alignment (DPO/KTO/ORPO/SimPO)",
    summary: "Steps GridWorld, CartPole, and ContinuousPendulum with PPO/TD3/SAC, then evaluates DoRA, QLoRA (5.33x), SFT, DPO, IPO, KTO, ORPO, SimPO, CPO, DAPO, and Best-of-N.",
    inferenceNote: "QLoRA compresses base weights 5.33x; Best-of-N scorer selects response #1 (score 0.91).",
    platforms: ["PPO/TD3/SAC", "DoRA/QLoRA", "DPO/KTO/ORPO"],
    chartBase: "alignment_rl",
    termrecBase: "termrec_rl_align",
    thumbBase: "alignment_rl",
    extraSvgs: ["termrec_rl_align"],
    snippet: `dora  = DoRALinear(eng, baseW, 4, 8.0)
qlora = QLoRALinear(eng, baseW.data, 16, 16, 4, 8.0, 16)
dpoL   = dpoLossScalar(-1.1, -2.9, -1.5, -2.1, 0.1)
ktoL   = ktoLossScalar(-1.1, -1.5, 0.05, true, 0.1, 1.0, 1.0)
orpoL  = orpoLossScalar(0.9, -0.5, -1.7, 0.1)
simpoL = simpoLossScalar(-0.5, -1.7, 2.0, 0.5)
bestIdx = bestOfNSelect(["resp_A", "resp_B", "resp_C"], [0.42, 0.91, 0.68])`,
  },
  {
    id: "10_distributed_parallelism",
    category: "Distributed",
    name: "DDP, ZeRO-3 FSDP, Megatron TP, 1F1B PP & MoE EP",
    summary: "Verifies exact Megatron Column/Row TP equivalence (max_diff=0.000000000), ZeRO-3 sharded AdamW, 1F1B pipeline scheduling, Ring CP, MoE EP, and 7B per-GPU memory.",
    inferenceNote: "Sharded 2-way Megatron TP forward matches unsharded MLP exactly (max_diff=0.000000000); FSDP cuts 7B RAM 104.3 -> 13.0 GB/GPU.",
    platforms: ["FSDP", "Megatron TP", "1F1B PP", "MoE EP"],
    chartBase: "parallel_memory",
    termrecBase: "termrec_distributed",
    thumbBase: "parallel_memory",
    extraSvgs: ["termrec_distributed"],
    snippet: `colTp = ColumnParallelLinear(w1, 2)
rowTp = RowParallelLinear(w2, 2)
ySharded = rowTp.forwardAllReduce(colTp.forwardSharded(x))  # max_diff == 0.000000000

bubble = pipelineBubbleRatio(4, 16)
sched  = pipelineSchedule1f1b(0, 4, 8)
mesh   = DeviceMesh(2, 4, 2, 2, 1)  # 32 ranks
fsdpGb = estimateParallelMemoryMb(7000.0, 8, 1, 1, 3, true) / 1024.0`,
  },
  {
    id: "11_hpo_tuning",
    category: "HPO Tuning",
    name: "TPE Bayesian, GP-UCB, MedianPruner, Hyperband & PBT",
    summary: "Optimizes lr, weight decay, hidden width, and activation across 18 neural trials with TPE, GP-UCB, MedianPruner, parameter importance, Hyperband, and PBT.",
    inferenceNote: "Trial #6 achieves best_loss=0.00235 (lr=0.08, hid=12, act=silu) while pruning 6 underperforming trials.",
    platforms: ["TPE", "GP-UCB", "MedianPruner", "PBT"],
    chartBase: "hpo_convergence",
    termrecBase: "termrec_hpo",
    thumbBase: "hpo_convergence",
    extraSvgs: ["termrec_hpo"],
    snippet: `tpe = TpeSampler(space, 42)
gp  = BayesianGpSampler(space, 2.0, 42)
pruner = MedianPruner(2, 6)

for t in range(18) {
    cfg = t < 12 ? tpe.suggest(study) : gp.suggest(study, 24)
    res = evaluateMlpTrial(cfg, 24, pruner)
    _ = study.record(cfg, res[0], res[1] > 0.5 ? "pruned" : "completed")
}
best = study.bestTrial()
imp  = study.paramImportance()`,
  },
  {
    id: "12_checkpointing_and_resume",
    category: "Checkpointing",
    name: "Atomic Checkpoints, Best-K Rotation & Exact Resume",
    summary: "Persists weights, optimizer step, LR, and RNG seed with FNV-64a integrity checks and best-K rotation, then verifies bit-exact inference after reload and phase-2 resume.",
    inferenceNote: "Inference on [0.2, 0.5, -0.3, 0.8] matches before/after reload (0.46020, diff=0.000000) and converges at step 50.",
    platforms: ["Checkpoint", "FNV-64a", "Resume"],
    chartBase: "ckpt_resume",
    termrecBase: "termrec",
    thumbBase: "ckpt_resume",
    extraSvgs: ["termrec"],
    snippet: `mgr = CheckpointManager(ckptDir, 2, true)
meta = CheckpointMeta(step, 1, "train/loss", lossVal, 0.025, 42 + step)
bd = CheckpointBundle(meta)
bd.addModelTensor("fc1.w", fc1.params()[0])
bd.addModelTensor("fc2.w", fc2.params()[0])
_ = mgr.save(bd)

verified = mgr.verify(ckptDir + "/latest.json")
resumed  = mgr.loadLatest()
_ = resumed.restoreModelTensor("fc1.w", rFc1.params()[0])
_ = resumed.restoreModelTensor("fc2.w", rFc2.params()[0])`,
  },
  {
    id: "13_inference_and_graph_export",
    category: "Graph & ONNX",
    name: "Native .upgraph Fusion, Compression & ONNX Export",
    summary: "Fuses a 6-node graph into 3 FusedLinearBiasAct/RMSNorm ops, exports .upgraph (up to 7.76x smaller than ONNX) and ONNX IR v9, and runs zero-tape GraphInferenceSession.",
    inferenceNote: "Zero-tape .upgraph session and ONNX round-trip both predict class 0 (parity max_diff=0.000001 for ONNX, 7.76x INT4 compression).",
    platforms: [".upgraph", "ONNX IR9", "Inference"],
    chartBase: "graph_formats",
    termrecBase: "termrec",
    thumbBase: "graph_formats",
    extraSvgs: ["termrec"],
    snippet: `gOpt = optimizeModelGraph(g, "fp16")  # 6 nodes -> 3 fused ops
_ = saveUpGraph(upPath, gOpt)
_ = saveOnnx(onnxPath, gOpt)          # ONNX Protobuf IR v9, Opset 18

# Standalone zero-tape inference on both formats
sUp   = loadInferenceSession(upPath)
sOnnx = GraphInferenceSession(loadOnnx(onnxPath))
yUp   = sUp.run(feed)["logits"]       # class 0 (logit=0.0233)
yOnnx = sOnnx.run(feed)["logits"]     # class 0 (logit=0.0228)`,
  },
  {
    id: "14_experiment_tracking_and_report",
    category: "Artifacts & Web Report",
    name: "Experiment Tracking, Verified Artifacts & HTML Report",
    summary: "Logs metrics and telemetry to JSONL/remote sinks, bundles .upgraph and ONNX files into a FNV-64a verified ModelArtifact with an HTML5 report, and runs inference from the artifact.",
    inferenceNote: "Publishes verified 3-file ModelArtifact + 5,885 B HTML5 report; loaded .upgraph predicts class 1 (logits=[0.200, 0.750, 0.350, 0.500]).",
    platforms: ["Tracking", "Artifacts", "HTML Report"],
    chartBase: "tracking_report",
    termrecBase: "termrec",
    thumbBase: "tracking_report",
    extraSvgs: ["termrec"],
    snippet: `tracker = ExperimentTracker(TrackerConfig("upml-vision-bench", "silu_mlp_v1", logDir))
tracker.logMetrics(ep, m)
tracker.logSystemTelemetry(ep, 0.34, 2940.0, 23.2)

art = ModelArtifact("silu_mlp_v1_0_0", ModelCard("SiLU MLP v1", "v1.0.0", "2L SiLU", "Synth"))
art.populateFromTracker(tracker, "train/loss", "val/loss")
art.attachFile("graph", gPath, "upgraph")
reportPath = ArtifactRegistry(regDir).publish(art)

# Reload published artifact & run standalone inference
logits = loadInferenceSession(gPath).run(feed)["y"]  # pred_class=1`,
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
  return raw
    .replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "")
    .replace(/\r/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trimStart();
}

function compactOutputPreview(id, output) {
  if (id !== "08_training_viz_and_progress") return output;
  const lines = output.split("\n");
  const head = lines.slice(0, 3);
  const doneIdx = lines.findIndex((l) => l.startsWith("✓ "));
  const tail = doneIdx >= 0 ? lines.slice(doneIdx) : lines.slice(-18);
  return [...head, "  ... (steps 4..39 animated in-place) ...", ...tail].join("\n");
}

function allSvgBases(ex) {
  return [...new Set([ex.chartBase, ex.termrecBase, ex.thumbBase, ...ex.extraSvgs])];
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
      inferenceNote: ex.inferenceNote,
      platforms: ex.platforms,
      thumbDark: `/examples/${ex.id}/${ex.thumbBase}_dark.svg`,
      thumbLight: `/examples/${ex.id}/${ex.thumbBase}_light.svg`,
      chartDark: `/examples/${ex.id}/${ex.chartBase}_dark.svg`,
      chartLight: `/examples/${ex.id}/${ex.chartBase}_light.svg`,
      termrecDark: `/examples/${ex.id}/${ex.termrecBase}_dark.svg`,
      termrecLight: `/examples/${ex.id}/${ex.termrecBase}_light.svg`,
      audioSrc: null,
      runCmd: `up run -O3 examples/${ex.id}/main.up`,
      repoPath: `examples/${ex.id}/main.up`,
      href: `/examples#${ex.id}`,
      githubUrl: `https://github.com/KennethanCeyer/up.ml/tree/main/examples/${ex.id}`,
      snippet: ex.snippet,
      code,
      output: compactOutputPreview(ex.id, output),
      fullOutput: output,
    };
  });

  return (
    "// Auto-generated from runnable examples/*/main.up (rendered with up.plot + termrec) and verified stdout outputs.\n\n" +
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

// 3. Optional execution of all 14 examples at -O3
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
    `[sync-examples] OK: all ${EXAMPLES.length} examples use up.plot + termrec (0 raw <svg> in examples/**/*.up) and website assets are in sync.`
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
