#!/usr/bin/env node
// Syncs runnable up.ml + up.plot + termrec examples into website/public/examples/ and website/src/data/examples.upx.
// Modes:
//   node scripts/sync-examples.mjs          # sync SVGs and examples.upx from current examples/
//   node scripts/sync-examples.mjs --run    # install up.plot dep, run all 14 examples with -O3, then sync
//   node scripts/sync-examples.mjs --check  # verify zero raw <svg> in examples/**/*.up and website sync parity
//   node scripts/sync-examples.mjs --run --check  # verify sync parity, then install & run all 14 examples at -O3

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const examplesDir = path.join(rootDir, "examples");
const webPublicExamplesDir = path.join(rootDir, "website", "public", "examples");
const webDataPath = path.join(rootDir, "website", "src", "data", "examples.upx");
const snippetOutputsPath = path.join(rootDir, "scripts", "example-snippet-outputs.json");

const EXAMPLES = [
  {
    id: "01_autograd_mlp",
    category: "Autograd MLP",
    name: "Reverse-Mode Tape Training & Inference",
    summary: "Trains a 2 layer SiLU MLP with Huber loss, gradient clipping, AdamW, and cosine annealing, then runs inference on trained and unseen vectors.",
    inferenceNote: "Input [1.0, 0.0, 0.5, -0.5] predicts 1.4966 (target 1.5000); unseen [0.5, 0.5, 0.1, -0.1] predicts 0.9811.",
    platforms: ["Autograd", "AdamW", "Inference"],
    chartBase: "loss_curve",
    termrecBase: "termrec",
    thumbBase: "loss_curve",
    extraSvgs: ["termrec"],
    snippet: `import { AdamWOptimizer, AutogradEngine, CosineAnnealingScheduler, LinearLayer, Tensor, clipGradNorm, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    fc1 = LinearLayer(eng, 4, 16)
    fc2 = LinearLayer(eng, 16, 1)
    params = List<Tensor>()
    params.extend(fc1.params())
    params.extend(fc2.params())
    opt = AdamWOptimizer(params, 0.025, 0.9, 0.999, 1e-8, 0.01)
    sched = CosineAnnealingScheduler(5, 60, 0.025, 0.002)

    xs = eng.makeTensor([4, 4], [
        1.0, 0.0, 0.5, -0.5,  0.0, 1.0, -0.5, 0.5,
        1.0, 1.0, 0.2,  0.2, -1.0, 0.5,  0.0, 1.0
    ], false)
    ys = eng.makeTensor([4, 1], [1.5, -0.5, 2.0, -1.0], false)

    for step in range(60) {
        eng.clearTape()
        opt.zeroGrad()
        loss = eng.huberLoss(fc2.forward(eng, eng.silu(fc1.forward(eng, xs))), ys, 1.0)
        eng.backward(loss)
        _ = clipGradNorm(params, 1.0)
        _ = sched.stepAdamW(opt)
        opt.step()
    }
    q = eng.makeTensor([1, 4], [0.5, 0.5, 0.1, -0.1], false)
    y = fc2.forward(eng, eng.silu(fc1.forward(eng, q)))
    print("unseen_pred=" + formatFloat(y.data[0], 4))
}`,
  },
  {
    id: "02_cnn_and_rnn",
    category: "CNN & RNN",
    name: "Conv2d, LSTM, GRU & Transformer Forward",
    summary: "Runs forward inference across a 2D image classifier (SimpleCnn), sequence encoders (LSTM, GRU), and a pre-norm TransformerBlock.",
    inferenceNote: "SimpleCnn([1,6,6]) outputs logits [-0.3575, 0.8714] -> pred_class=1; LSTM, GRU, and Transformer emit hidden states.",
    platforms: ["CNN", "LSTM", "GRU", "Transformer"],
    chartBase: "arch_metrics",
    termrecBase: "termrec",
    thumbBase: "arch_metrics",
    extraSvgs: ["termrec"],
    snippet: `import { AutogradEngine, GruLayer, LstmLayer, SimpleCnn, Tensor, TransformerBlock, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 11)
    cnn = SimpleCnn(eng, 1, 6, 6, 2)
    cnnOut = cnn.forward(eng, eng.randnTensor([1, 6, 6], 0.5, false))

    lstm = LstmLayer(eng, 8, 8)
    gru = GruLayer(eng, 8, 8)
    seq = List<Tensor>()
    for t in range(4) { seq.push(eng.randnTensor([1, 8], 0.4, false)) }
    lstmOut = lstm.forwardSeq(eng, seq)
    gruOut = gru.forwardSeq(eng, seq)

    tb = TransformerBlock(eng, 16, 32)
    tbOut = tb.forward(eng, eng.randnTensor([4, 16], 0.3, false))
    print("cnn_logits=[" + formatFloat(cnnOut.data[0], 4) + ", " + formatFloat(cnnOut.data[1], 4) + "] lstm0=" + formatFloat(lstmOut.data[0], 4) + " gru0=" + formatFloat(gruOut.data[0], 4) + " tb0=" + formatFloat(tbOut.data[0], 4))
}`,
  },
  {
    id: "03_llm_architectures",
    category: "LLM Decode",
    name: "Micro-LLM Architecture Decode (0.5M Random Init)",
    summary: "Exercises Llama 3 (SwiGLU), Qwen 3 (QK-Norm), and Gemma 3 (GeGLU) KV-Cache decoders on a 0.50M-parameter micro-config (4L, d=96, V=1024, random FP32 weights). Real 135M-500M open-weight checkpoints run in example 07.",
    inferenceNote: "Micro-config (504,672 random params, 4L d=96 V=1024) decodes 24 tokens with Top-K=32, Top-P=0.90, T=0.7. For real 135M-500M HF CPU speeds (0.16-0.28 tok/s), see example 07.",
    platforms: ["Llama 3", "Qwen 3", "Gemma 3", "KV-Cache"],
    chartBase: "llm_decode",
    termrecBase: "termrec",
    thumbBase: "llm_decode",
    extraSvgs: ["termrec"],
    snippet: `import { LlmModel, deviceCpu, gemmaConfig, llamaConfig, llmGenerateSampled, qwenConfig } from up.ml

func main() {
    # Micro-config: 4 layers, hidden=96, inter=256, vocab=1024 (~0.50M random FP32 params)
    llamaCfg = llamaConfig(1024, 96, 256, 4, 4, 2)
    qwenCfg  = qwenConfig(1024, 96, 256, 4, 4, 2, true)
    gemmaCfg = gemmaConfig(1024, 96, 256, 4, 4, 2)

    prompt = [1, 17, 42]
    outLlama = llmGenerateSampled(LlmModel(llamaCfg, deviceCpu(), 11), prompt, 24, 0.7, 32, 0.90, 2026)
    outQwen  = llmGenerateSampled(LlmModel(qwenCfg,  deviceCpu(), 17), prompt, 24, 0.7, 32, 0.90, 2026)
    outGemma = llmGenerateSampled(LlmModel(gemmaCfg, deviceCpu(), 23), prompt, 24, 0.7, 32, 0.90, 2026)
    print("decoded:", len(outLlama), len(outQwen), len(outGemma))
}`,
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
    snippet: `import { AdamWOptimizer, AutogradEngine, LinearLayer, LoRALinear, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 7)
    base = LinearLayer(eng, 8, 4)
    lora = LoRALinear(eng, base.weight, 2, 4.0)
    opt = AdamWOptimizer(lora.trainableParams(), 0.03, 0.9, 0.999, 1e-8, 0.0)
    x = eng.randnTensor([4, 8], 0.5, false)
    target = eng.randnTensor([4, 4], 0.5, false)

    for step in range(30) {
        eng.clearTape()
        opt.zeroGrad()
        loss = eng.mseLoss(lora.forward(eng, x), target)
        eng.backward(loss)
        opt.step()
    }
    preMerge = lora.forward(eng, x)
    mergedW = lora.mergeIntoBase()
    postMerge = eng.matmul(x, mergedW)
    print("pre=" + formatFloat(preMerge.data[0], 4) + " post=" + formatFloat(postMerge.data[0], 4))
}`,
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
    snippet: `import { KnnClassifier, Pca, StandardScaler } from up.ml

func main() {
    raw = [
        [0.1, 0.2, 0.0], [0.3, 0.1, 0.2], [0.2, 0.4, 0.1],
        [4.8, 5.1, 4.9], [5.2, 4.9, 5.1], [5.0, 5.3, 4.8]
    ]
    ys = [0, 0, 0, 1, 1, 1]
    scaler = StandardScaler()
    scaler.fit(raw)
    xs = scaler.transform(raw)
    pca = Pca(2)
    pca.fit(xs, 30)
    knn = KnnClassifier(3)
    knn.fit(xs, ys)

    qScaled = scaler.transform([[0.2, 0.15, 0.1], [5.1, 4.9, 5.0]])
    qProj = pca.transform(qScaled)
    qPreds = knn.predict(qScaled)
    print("preds=" + str(qPreds[0]) + "," + str(qPreds[1]) + " pc0=" + formatFloat(qProj[0][0], 2))
}`,
  },
  {
    id: "06_edge_serving",
    category: "Edge Serving",
    name: "INT8/INT4 Quantized Inference & OpenAI SSE",
    summary: "Quantizes a 128x128 layer to INT8 (3.88x) and group-32 INT4 (6.40x), compares FP32/INT8/INT4 matvec error, measures real matvec latency, and streams OpenAI SSE deltas.",
    inferenceNote: "y[0]: FP32=-1.4001, INT8=-1.4036 (max_err=0.0064), INT4=-1.4319 (max_err=0.0652); queue records measured CPU matvec latency.",
    platforms: ["INT8", "INT4", "SSE", "CPU"],
    chartBase: "quant_compression",
    termrecBase: "termrec",
    thumbBase: "quant_compression",
    extraSvgs: ["termrec"],
    snippet: `import math
import time
import { BatchInferenceQueue, EdgeServingEngine, QuantizedLinearInt4, QuantizedLinearInt8 } from up.ml

func main() {
    w = listFill(128 * 128, 0.0)
    for i in range(128 * 128) { w[i] = math.sin(float(i) * 0.017) * 0.25 }
    xIn = listFill(128, 0.25)

    q8 = QuantizedLinearInt8(w, 128, 128)
    q4 = QuantizedLinearInt4(w, 128, 128, 32)
    t0 = time.nowUs()
    yQ4 = q4.matvec(xIn)
    measuredUs = float(max(1, time.nowUs() - t0))

    srv = EdgeServingEngine("smollm2-135m-int4", 8192)
    queue = BatchInferenceQueue(4)
    queue.enqueue("req-1", "Summarize KV-Cache decoding")
    _ = queue.flushBatch(srv, measuredUs)
    print("y0=" + formatFloat(yQ4[0], 4) + " int8=" + formatFloat(q8.compressionRatio(), 2) + "x int4=" + formatFloat(q4.compressionRatio(), 2) + "x")
}`,
  },
  {
    id: "07_llm_hub_llama_qwen_gemma",
    category: "Model Hub LLMs",
    name: "HuggingFace & Kaggle Hub (Llama / Qwen / Gemma)",
    summary: "Resolves external HuggingFace and Kaggle open-weight checkpoints. Real BF16 CPU runs (SmolLM2-135M, Qwen2.5-0.5B, Gemma-3-270M) are recorded in termrec; main.up runs an offline 5.2K-param smoke test.",
    inferenceNote: "Real HF checkpoints decode 'The capital of France is Paris...' at 0.16-0.28 tok/s on single-thread CPU; main.up verifies offline Safetensors caching on a 5.2K-param fixture.",
    platforms: ["HF Hub", "Kaggle", "Safetensors"],
    chartBase: "hub_llm_overview",
    termrecBase: "termrec_llama",
    thumbBase: "termrec_llama",
    extraSvgs: ["termrec_llama", "termrec_qwen", "termrec_gemma"],
    snippet: `import up.ml
import { hfResolveUrl } from up.ml.hub.huggingface
import { parseKaggleHandle } from up.ml.hub.kaggle

func main() {
    # Resolve external open-weight URLs (zero model weights committed to Git)
    llamaUrl = hfResolveUrl("HuggingFaceTB/SmolLM2-135M-Instruct", "model.safetensors")
    qwenUrl  = hfResolveUrl("Qwen/Qwen2.5-0.5B-Instruct", "model.safetensors")
    gemmaSpec = parseKaggleHandle("google/gemma-3/transformers/gemma-3-1b-it")
    print("llama=" + llamaUrl)
    print("qwen=" + qwenUrl)
    print("gemma=" + gemmaSpec.downloadUrl())
}`,
  },
  {
    id: "08_training_viz_and_progress",
    category: "Viz & Progress",
    name: "Live for-Loop ProgressBar, ASCII Chart & up.num",
    summary: "Animates an in-place ANSI ProgressBar with sparklines, renders terminal ASCII loss curves and model-computed confusion matrices, and shares NdArrayView with up.num.",
    inferenceNote: "40 steps drop loss 0.4286 -> 0.0052; computes 6/6 sign-classification confusion matrix from trained outputs and shares NdArrayView [4, 16].",
    platforms: ["ProgressBar", "ASCII Plot", "up.num"],
    chartBase: "train_val_curve",
    termrecBase: "termrec_progress",
    thumbBase: "termrec_progress",
    extraSvgs: ["termrec_progress"],
    snippet: `import { AdamWOptimizer, AutogradEngine, LinearLayer, ProgressBar, Tensor, asciiLineChart, confusionMatrixAscii, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    fc1 = LinearLayer(eng, 4, 16)
    fc2 = LinearLayer(eng, 16, 1)
    ps = List<Tensor>()
    ps.extend(fc1.params())
    ps.extend(fc2.params())
    opt = AdamWOptimizer(ps, 0.03, 0.9, 0.999, 1e-8, 0.01)
    xs = eng.makeTensor([2, 4], [1.0, 0.0, 0.5, -0.5, -1.0, 0.5, 0.0, 1.0], false)
    ys = eng.makeTensor([2, 1], [1.5, -1.0], false)

    pb = ProgressBar(10, 16, "mlp-train", false)
    losses = List<float>()
    for step in range(10) {
        eng.clearTape()
        opt.zeroGrad()
        loss = eng.huberLoss(fc2.forward(eng, eng.silu(fc1.forward(eng, xs))), ys, 1.0)
        lv = loss.item()
        losses.push(lv)
        eng.backward(loss)
        opt.step()
        pb.update(step + 1, lv, "loss=" + formatFloat(lv, 4))
    }
    pb.finish("done")
    print(asciiLineChart(losses, 36, 5, "Training Huber Loss"))
    print(confusionMatrixAscii([1, 0], [1, 0], 2))
}`,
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
    snippet: `import { AutogradEngine, DoRALinear, QLoRALinear, bestOfNSelect, deviceCpu, dpoLossScalar, ktoLossScalar, orpoLossScalar, simpoLossScalar } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 29)
    baseW = eng.randnTensor([16, 16], 0.08, false)
    dora  = DoRALinear(eng, baseW, 4, 8.0)
    qlora = QLoRALinear(eng, baseW.data, 16, 16, 4, 8.0, 16)

    dpoL   = dpoLossScalar(-1.1, -2.9, -1.5, -2.1, 0.1)
    ktoL   = ktoLossScalar(-1.1, -1.5, 0.05, true, 0.1, 1.0, 1.0)
    orpoL  = orpoLossScalar(0.9, -0.5, -1.7, 0.1)
    simpoL = simpoLossScalar(-0.5, -1.7, 2.0, 0.5)
    bestIdx = bestOfNSelect(["resp_A", "resp_B", "resp_C"], [0.42, 0.91, 0.68])
    print("dora_params=" + str(len(dora.trainableParams())) + " qlora=" + formatFloat(qlora.baseCompressionRatio(), 2) + "x dpo=" + formatFloat(dpoL, 4) + " best=#" + str(bestIdx))
}`,
  },
  {
    id: "10_distributed_parallelism",
    category: "Distributed",
    name: "In-Process TP/FSDP Collective Verification & 7B Memory Model",
    summary: "Verifies exact Megatron Column/Row TP math (max_diff=0.000000000), ZeRO-3 sharded AdamW, 1F1B pipeline schedules, Ring CP, MoE EP in-process on CPU, plus analytical 7B per-GPU memory.",
    inferenceNote: "In-process 4 rank Megatron TP matches unsharded matmul exactly (max_diff=0.000000000); analytical FSDP cuts 7B static RAM 104.3 -> 13.0 GB/GPU.",
    platforms: ["FSDP", "Megatron TP", "1F1B PP", "MoE EP"],
    chartBase: "parallel_memory",
    termrecBase: "termrec_distributed",
    thumbBase: "parallel_memory",
    extraSvgs: ["termrec_distributed"],
    snippet: `import { ColumnParallelLinear, DeviceMesh, ProcessGroup, RowParallelLinear, estimateParallelMemoryMb, llmInitWeights, pipelineBubbleRatio } from up.ml

func main() {
    pg = ProcessGroup(4, "in-process")
    w1 = llmInitWeights(8 * 16, 11)
    w2 = llmInitWeights(16 * 8, 17)
    x = [0.5, -0.2, 0.8, -0.4, 0.1, 0.7, -0.3, 0.6]

    colTp = ColumnParallelLinear(w1, 8, 16, 4)
    rowTp = RowParallelLinear(w2, 16, 8, 4)
    yTp = rowTp.forward(pg, colTp.forwardSharded(x))

    bubble = pipelineBubbleRatio(4, 16)
    mesh   = DeviceMesh(2, 4, 2, 2, 1)
    fsdpGb = estimateParallelMemoryMb(7000.0, 8, 1, 1, 3, true) / 1024.0
    print("tp_y0=" + formatFloat(yTp[0], 4) + " bubble=" + formatFloat(bubble, 3) + " world=" + str(mesh.worldSize()) + " fsdp_gb=" + formatFloat(fsdpGb, 1))
}`,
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
    snippet: `import { BayesianGpSampler, HpoStudy, MedianPruner, SearchSpace, TpeSampler } from up.ml

func main() {
    space = SearchSpace()
    space.addLogFloat("lr", 0.002, 0.08, 3)
    space.addInt("hid", 8, 24, 3)
    space.addCategorical("act", ["relu", "silu"])

    study = HpoStudy("mlp-tpe-gp", space, true)
    tpe = TpeSampler(space, 17, 5, 0.25, 24)
    gp  = BayesianGpSampler(space, 31, 0.35, 1e-4, 1.96, 5)
    pruner = MedianPruner(6, 3, true)

    for t in range(8) {
        cfg = t < 5 ? tpe.suggest(study) : gp.suggest(study, 24)
        score = abs(cfg.getFloat("lr") - 0.05) + float(cfg.getInt("hid")) * 0.001
        st = pruner.shouldPrune(8, score) ? "pruned" : "completed"
        _ = study.record(cfg, score, st)
    }
    print("best_loss=" + formatFloat(study.bestScore(), 5))
}`,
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
    snippet: `import file
import { AutogradEngine, CheckpointBundle, CheckpointManager, CheckpointMeta, LinearLayer, deviceCpu } from up.ml

func main() {
    ckptDir = file.tempDir() + "/upml_snip12_ckpts"
    mgr = CheckpointManager(ckptDir, 2, true)
    eng = AutogradEngine(deviceCpu(), 42)
    fc1 = LinearLayer(eng, 4, 8)

    meta = CheckpointMeta(25, 1, "train/loss", 0.018, 0.025, 67)
    bd = CheckpointBundle(meta)
    bd.addModelTensor("fc1.w", fc1.params()[0])
    _ = mgr.save(bd)

    verified = mgr.verify(ckptDir + "/latest.json")
    resumed = mgr.loadLatest()
    restored = LinearLayer(AutogradEngine(deviceCpu(), 99), 4, 8)
    _ = resumed.restoreModelTensor("fc1.w", restored.params()[0])
    print("verified=" + str(verified) + " step=" + str(resumed.meta.step))
}`,
  },
  {
    id: "13_inference_and_graph_export",
    category: "Graph & ONNX",
    name: ".upgraph Fusion, Compression & ONNX Export",
    summary: "Fuses a 6 node graph into 3 FusedLinearBiasAct/RMSNorm ops, exports .upgraph (up to 7.76x smaller than ONNX) and ONNX IR v9, and runs zero-tape GraphInferenceSession.",
    inferenceNote: "Zero-tape .upgraph session and ONNX round-trip both predict class 0 (ONNX parity max_diff=0.000001, 7.76x INT4 compression).",
    platforms: [".upgraph", "ONNX IR9", "Inference"],
    chartBase: "graph_formats",
    termrecBase: "termrec",
    thumbBase: "graph_formats",
    extraSvgs: ["termrec"],
    snippet: `import file
import { GraphDType, GraphInferenceSession, GraphNode, ModelGraph, loadInferenceSession, loadOnnx, optimizeModelGraph, saveOnnx, saveUpGraph } from up.ml

func main() {
    g = ModelGraph("edge_mlp", 18)
    _ = g.addInput("x", GraphDType.F32, [-1, 4], ["batch", ""])
    _ = g.addOutput("logits", GraphDType.F32, [-1, 2], ["batch", ""])
    _ = g.addWeight("w", [4, 2], [0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3])
    _ = g.addWeight("b", [2], [0.05, -0.05])
    _ = g.addNode(GraphNode("mm", "MatMul", ["x", "w"], ["h"]))
    _ = g.addNode(GraphNode("ad", "Add", ["h", "b"], ["hb"]))
    _ = g.addNode(GraphNode("ac", "Gelu", ["hb"], ["logits"]))

    gOpt = optimizeModelGraph(g, "fp16")
    upPath = file.tempDir() + "/snip13.upgraph"
    onnxPath = file.tempDir() + "/snip13.onnx"
    _ = saveUpGraph(upPath, gOpt)
    _ = saveOnnx(onnxPath, gOpt)

    feed = Map<str, List<float>>()
    feed["x"] = [0.5, -0.2, 0.8, 0.1]
    yUp   = loadInferenceSession(upPath).run(feed)["logits"]
    yOnnx = GraphInferenceSession(loadOnnx(onnxPath)).run(feed)["logits"]
    print("fused=" + str(len(gOpt.nodes)) + " up0=" + formatFloat(yUp[0], 4) + " onnx0=" + formatFloat(yOnnx[0], 4))
}`,
  },
  {
    id: "14_experiment_tracking_and_report",
    category: "Artifacts & Web Report",
    name: "Experiment Tracking, Verified Artifacts & HTML Report",
    summary: "Trains a 2 layer SiLU MLP for 25 epochs, logs live loss and system telemetry, exports the trained .upgraph/ONNX artifacts with an HTML5 report, and runs standalone inference.",
    inferenceNote: "Trains MLP (loss 0.6753 -> 0.0061), publishes verified ModelArtifact (3 files) + HTML5 report, and reloaded .upgraph predicts both classes (0 and 1) accurately.",
    platforms: ["Tracking", "Artifacts", "HTML Report"],
    chartBase: "tracking_report",
    termrecBase: "termrec",
    thumbBase: "tracking_report",
    extraSvgs: ["termrec"],
    snippet: `import file
import { ArtifactRegistry, ExperimentTracker, GraphDType, GraphNode, ModelArtifact, ModelCard, ModelGraph, TrackerConfig, saveUpGraph } from up.ml

func main() {
    workDir = file.tempDir() + "/upml_snip14"
    tracker = ExperimentTracker(TrackerConfig("upml-mlp-exp", "silu_mlp_v1", workDir + "/logs"))
    m = Map<str, float>()
    m["train/loss"] = 0.0061
    m["val/loss"] = 0.0090
    tracker.logMetrics(25, m)
    _ = tracker.finish("completed")

    g = ModelGraph("silu_mlp_v1", 18)
    _ = g.addInput("x", GraphDType.F32, [-1, 4], ["batch", ""])
    _ = g.addOutput("y", GraphDType.F32, [-1, 2], ["batch", ""])
    _ = g.addWeight("w", [4, 2], [0.5, -0.4, 0.2, -0.3, 0.6, -0.5, -0.2, 0.7])
    _ = g.addNode(GraphNode("mm", "MatMul", ["x", "w"], ["y"]))
    gPath = workDir + "/model.upgraph"
    _ = saveUpGraph(gPath, g)

    art = ModelArtifact("silu_mlp_v1", ModelCard("SiLU MLP v1", "v1.0.0", "2L SiLU", "4D Binary"))
    art.populateFromTracker(tracker, "train/loss", "val/loss")
    art.attachFile("graph", gPath, "upgraph")
    reportPath = ArtifactRegistry(workDir + "/registry").publish(art)
    print("report_bytes=" + str(len(file.readAll(reportPath))))
}`,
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

function rewriteSnippetForLocalRun(code) {
  return String(code)
    .trim()
    .replace(/^import\s+up\.ml\.hub\.huggingface\b/gm, "import src.hub.huggingface")
    .replace(/^import\s+up\.ml\.hub\.kaggle\b/gm, "import src.hub.kaggle")
    .replace(/^import\s+up\.ml\.hub\b/gm, "import src.hub.mod")
    .replace(/^import\s+up\.ml\b/gm, "import src.mod")
    .replace(/\bfrom\s+up\.ml\.hub\.huggingface\b/gm, "from src.hub.huggingface")
    .replace(/\bfrom\s+up\.ml\.hub\.kaggle\b/gm, "from src.hub.kaggle")
    .replace(/\bfrom\s+up\.ml\.hub\b/gm, "from src.hub.mod")
    .replace(/\bfrom\s+up\.ml\b/gm, "from src.mod");
}

function captureExampleSnippetOutputs(upCmd) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "upml-ex-snips-"));
  const outMap = {};
  try {
    for (const ex of EXAMPLES) {
      const f = path.join(tmpDir, `${ex.id}.up`);
      fs.writeFileSync(f, rewriteSnippetForLocalRun(ex.snippet) + "\n", "utf8");
      const res = spawnSync(upCmd, ["run", f], {
        cwd: rootDir,
        env: { ...process.env, UP_ML_OFFLINE_DEMO: "1", UP_NO_AUTO_DISPATCH: "1" },
        encoding: "utf8",
        timeout: 90000,
      });
      if (res.status !== 0) {
        console.error(`[sync-examples] FAIL running snippet ${ex.id}:\n${res.stderr || res.stdout}`);
        process.exit(res.status || 1);
      }
      const clean = cleanStdoutForDisplay(res.stdout).replace(/\r\n/g, "\n").trim();
      outMap[ex.id] = clean;
      console.log(`[sync-examples] PASS snippet ${ex.id}: ${clean.split("\n")[0].slice(0, 80)}`);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
  fs.writeFileSync(snippetOutputsPath, JSON.stringify(outMap, null, 2) + "\n", "utf8");
  return outMap;
}

function buildExpectedUpx(snippetOutputsOverride) {
  const snippetOutputs =
    snippetOutputsOverride ||
    (fs.existsSync(snippetOutputsPath) ? JSON.parse(fs.readFileSync(snippetOutputsPath, "utf8")) : {});
  const entries = EXAMPLES.map((ex) => {
    const code = fs.readFileSync(path.join(examplesDir, ex.id, "main.up"), "utf8").trimEnd();
    const output = fs.readFileSync(path.join(examplesDir, ex.id, "output.txt"), "utf8").trimEnd();
    const snippetOutput = snippetOutputs[ex.id] || "";
    if (!snippetOutput) {
      throw new Error(`[sync-examples] missing verified snippetOutput for ${ex.id}; run node scripts/sync-examples.mjs --capture-snippets`);
    }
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
      snippetOutput,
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
const doCaptureSnippets = args.has("--capture-snippets");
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
  if (!/\b(?:import|from)\s+up\.plot\b/.test(code)) {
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
        timeout: 180000,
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
  const captured = doCaptureSnippets || !fs.existsSync(snippetOutputsPath)
    ? captureExampleSnippetOutputs(upBin)
    : null;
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
  const expectedUpx = buildExpectedUpx(captured);
  fs.writeFileSync(webDataPath, expectedUpx, "utf8");
  console.log(`[sync-examples] Synced ${EXAMPLES.length} examples (${svgCount} SVGs + website/src/data/examples.upx).`);
}
