#!/usr/bin/env node
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import {
  REFERENCE_GROUPS,
  MODULE_QUICKSTARTS,
  FEATURED_EXAMPLES,
  parseSignatureTypes,
  mergeParams,
} from './reference-examples.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const SRC_DIR = path.join(ROOT, 'src');
const OUT_MD = path.join(ROOT, 'docs', 'REFERENCE.md');
const OUT_UPX = path.join(ROOT, 'website', 'src', 'data', 'reference.upx');
const REF_OUTPUTS_FILE = path.join(ROOT, 'scripts', 'reference-outputs.json');

const MODULE_META = [
  { file: 'mod.up', id: 'mod', title: 'Entry Point', summary: 'Unified module re-exports and package version query.' },
  { file: 'device.up', id: 'device', title: 'Devices & Backends', summary: 'Hardware backend probing (CPU, CUDA, MPS, TPU, ROCm, Vulkan, XPU) and lexical device scopes.' },
  { file: 'native_backend.up', id: 'native-backend', title: 'Native SIMD Kernel Backend', summary: 'Optional runtime C11/AVX-512/AVX2/NEON SIMD kernel accelerator with automatic pure-up fallback and Padé tanh.' },
  { file: 'tensor_core.up', id: 'tensor-core', title: 'Tensor Core Storage & Views', summary: 'Core N-dimensional Tensor class, contiguous/strided metadata, FP32/FP64 buffers, OpKind, and TapeNode.' },
  { file: 'tensor_io.up', id: 'tensor-io', title: 'Tensor Diagnostics, Binary & JSON IO', summary: 'Shape diagnostic formatting, OOM element checks, UPTN binary serialization, and JSON export.' },
  { file: 'tensor_index.up', id: 'tensor-index', title: 'Tensor Broadcasting & Strided Indexing', summary: 'N-D broadcast shape/stride calculation, zero-copy transpose views, contiguous materialization, slicing, gather, and scatter.' },
  { file: 'tensor_bwd.up', id: 'tensor-bwd', title: 'Tape Autograd Backward Kernels', summary: 'Modular reverse-mode VJP kernels for tape arithmetic, matmul, activations, norms, spatial ops, and losses.' },
  { file: 'tensor.up', id: 'tensor', title: 'Autograd & Tensors (Core Tape)', summary: 'Reverse-mode tape AutogradEngine and scoped NoGradGuard.' },
  { file: 'autograd_core.up', id: 'autograd-core', title: 'N-D Dynamic Autograd Core', summary: 'Fluent Tensor receiver extensions ([float].toTensor, NdArrayView.toTensor), scoped trailing blocks (noGradScope, autocastScope, withDeviceScope), N-D broadcasting arithmetic, matmul, bmm, and einsum.' },
  { file: 'autograd_ops.up', id: 'autograd-ops', title: 'N-D Shape, Indexing & Activations', summary: 'Differentiable N-D reshape, transpose, permute, squeeze/unsqueeze, sliceAxis, gather, scatter, indexSelect, maskedFill, whereTensor, cat, stack, chunk, splitAxis, expand, repeatTensor, and math/activations.' },
  { file: 'autograd_reduce.up', id: 'autograd-reduce', title: 'N-D Softmax, Norms & Reductions', summary: 'Differentiable N-D softmax, logSoftmax, layerNorm, rmsNorm, sum, mean, variance, std, norm, argmax, argmin, topk, and sortTensor.' },
  { file: 'autograd_bwd.up', id: 'autograd-bwd', title: 'Dynamic DAG Backward & gradCheck', summary: 'Topological reverse-mode Tensor.backward() engine and finite-difference vs analytic gradCheck verifier.' },
  { file: 'autograd_bwd_nn.up', id: 'autograd-bwd-nn', title: 'NN & Loss Backward Kernels', summary: 'Reverse-mode VJP kernels for Conv1d, Conv2d, ConvTranspose2d, MaxPool2d, AvgPool2d, FlashAttention-2, and loss functions.' },
  { file: 'attention.up', id: 'attention', title: 'FlashAttention SDPA & Paged KV-Cache', summary: 'O(N) block-tiled FlashAttention SDPA with causal masking, GQA/MQA, sliding window, full FlashAttention-2 backward, and vLLM-style PagedKvCache.' },
  { file: 'functional.up', id: 'functional', title: 'Functional Transforms & Neural Dispatch', summary: 'Stateless PRNGKey, PyTree, grad, valueAndGrad, jacrev, jacfwd, vmap, scan, and unified neural functional dispatch (fnLinear, fnConv1d/2d/Transpose2d, fnLayerNorm/RmsNorm/GroupNorm, fnSdpa).' },
  { file: 'lazy.up', id: 'lazy', title: 'Lazy Fusion Graph & jit', summary: 'Zero-intermediate LazyTensor operator fusion (FMA, linear+bias+act, residual+LayerNorm, logSoftmax+NLL), FusedBufferPool, and cached JIT compiler.' },
  { file: 'parallel.up', id: 'parallel', title: 'upflow Parallelism & Async Pipelines', summary: 'Multi-threaded MlFlowPool (parallelMatmul, parallelBatchedMatmul, parallelMultiHeadAttention, parallelGradAccum), MlPipe, AsyncDataLoader, parallel RL rollouts, and async .safetensors checkpointing.' },
  { file: 'reactive.up', id: 'reactive', title: 'Reactive watch / .stream() Telemetry', summary: 'WatchScalar, MetricStream (.filter/.map/.ema/.windowMean/.takeEvery/.onNaN/.subscribe), and ReactiveTrainer.' },
  { file: 'context.up', id: 'context', title: 'Scoped Runtime & NdArray Interop', summary: 'MlRuntime scoped noGradBlock/enableGrad/autocast contexts and up.num-compatible NdArrayView.' },
  { file: 'nn_modules.up', id: 'nn-modules', title: 'Neural Network Modules', summary: 'Module, Sequential (trailing-block sequential { ... }), ModuleList, Linear, LayerNorm, RMSNorm, GroupNorm, BatchNorm1d, BatchNorm2d, Dropout, Embedding, Flatten, and Residual.' },
  { file: 'nn_conv.up', id: 'nn-conv', title: 'Convolutions & Pooling', summary: 'Conv1d, Conv2d, ConvTranspose2d, MaxPool2d, AvgPool2d, and AdaptiveAvgPool2d with full N-D autograd.' },
  { file: 'nn_transformer.up', id: 'nn-transformer', title: 'Attention, Transformers & RNNs', summary: 'RoPE, ScaledDotProductAttention (standard + tiled FlashAttention path), MultiheadAttention, SwiGLU, TransformerEncoderLayer, TransformerDecoderLayer, LSTM, and GRU.' },
  { file: 'losses_v2.up', id: 'losses-v2', title: 'Loss Functions', summary: 'CrossEntropyLoss (label smoothing + ignoreIndex), BCEWithLogitsLoss, MSELoss, L1Loss, SmoothL1Loss, HuberLoss, KLDivLoss, FocalLoss, CTCLoss, CosineEmbeddingLoss, and InfoNCELoss.' },
  { file: 'dataloader.up', id: 'dataloader', title: 'Data Pipeline & Distributed Sampling', summary: 'PyTorch-style Dataset, IterableDataset, DistributedSampler, custom collateFn, and multi-worker upflow BatchDataLoader.' },
  { file: 'amp.up', id: 'amp', title: 'Mixed Precision (AMP), Checkpointing & GradAccum', summary: 'FP16/BF16 Tensor casting, AmpGradScaler with dynamic loss scaling and NaN/Inf skip, activation-recomputing gradCheckpoint, and DynamicGradAccumulator.' },
  { file: 'quant.up', id: 'quant', title: 'Post-Training Quantization (INT8 / Q4_0)', summary: 'INT8 per-tensor/per-channel PTQ, packed INT4/Q4_0 block quantization (group 32/128), dynamic activation quantization, GGUF/Safetensors integration, cosine similarity, SQNR, and perplexity metrics.' },
  { file: 'optim_v2.up', id: 'optim-v2', title: 'Optimizers, Schedulers & Initializers', summary: 'SGD (momentum/nesterov), Adam, AdamW, RMSprop, Lion, Adafactor, StepLR, CosineAnnealingLR, WarmupCosineLR, OneCycleLR, ReduceLROnPlateau, and Xavier/Kaiming/Orthogonal initializers.' },
  { file: 'nn.up', id: 'nn', title: 'Legacy Tape Neural Networks', summary: 'Tape-engine LinearLayer, LayerNormLayer, RmsNormLayer, EmbeddingLayer, Conv1d/2d, CNN, RNN, LSTM, GRU, MultiHeadAttentionLayer, SwiGluLayer, and TransformerBlock.' },
  { file: 'optim.up', id: 'optim', title: 'Legacy Optimizers & Schedules', summary: 'Tape-engine SgdOptimizer, RmsPropOptimizer, AdamWOptimizer, clipGradNorm/clipGradValue, and schedulers.' },
  { file: 'training.up', id: 'training', title: 'Training Utilities, Init & Checkpointing', summary: 'Xavier/Kaiming nn.init, finite-difference gradcheck, safetensors StateDict, EarlyStopping, ModelEma, AMP GradScaler, TensorDataset, WeightedRandomSampler, and StepProfiler.' },
  { file: 'llm.up', id: 'llm', title: 'LLM Inference', summary: 'Llama, Qwen2/2.5/3, and Gemma2/3 decoder architectures with RoPE, GQA, SwiGLU/GeGLU, KV-Cache, and BF16 runner.' },
  { file: 'weights.up', id: 'weights', title: 'Weights & Tokenizers', summary: 'HuggingFace safetensors (F32/F16/BF16), GGUF v2/v3 headers, and linear-time tokenizer.json BPE/SentencePiece engine.' },
  { file: 'hub/mod.up', id: 'hub', title: 'Model Hub', summary: 'Unified external model hub entry point supporting HuggingFace Hub and Kaggle Models.' },
  { file: 'hub/huggingface.up', id: 'hub-huggingface', title: 'HuggingFace Hub', summary: 'External HuggingFace Hub URL resolution, local snapshot caching, HF_TOKEN auth, and open-weight LLM loaders.' },
  { file: 'hub/kaggle.up', id: 'hub-kaggle', title: 'Kaggle Models Hub', summary: 'External Kaggle Models handle parser, kaggle.json/env credential loader, archive extractor, and LLM loaders.' },
  { file: 'finetune.up', id: 'finetune', title: 'Fine-Tuning & LLM Alignment', summary: 'LoRA, DoRA, QLoRA, SFT masking, Reward Models, RLHF/PPO KL control, DPO/cDPO, IPO, KTO, ORPO, SimPO, CPO, DAPO, and Best-of-N.' },
  { file: 'regression.up', id: 'regression', title: 'Classical ML', summary: 'StandardScaler, PCA, KNN, Ridge/Lasso LinearRegression, LogisticRegression, KMeans, DataLoader, and metrics.' },
  { file: 'rl_envs.up', id: 'rl-envs', title: 'RL Environments, Replay & Advantage Estimators', summary: 'BanditEnv, CartPoleEnv, GridWorldEnv, ContinuousPendulumEnv, ReplayBuffer, PrioritizedReplayBuffer, GAE, PPO/GRPO losses, and exploration schedules.' },
  { file: 'rl.up', id: 'rl', title: 'Reinforcement Learning Agents', summary: 'Q-Learning, SARSA, DQN, Double DQN, REINFORCE, A2C, PPO, TD3, and SAC agents.' },
  { file: 'distributed.up', id: 'distributed', title: 'Distributed & Parallel Training', summary: 'ProcessGroup collectives (AllReduce, ReduceScatter, AllGather, AllToAll, P2P), DDP, ZeRO-1/2/3 FSDP, Megatron TP, GPipe/1F1B PP, Ring CP, MoE EP, and 3D DeviceMesh.' },
  { file: 'hpo.up', id: 'hpo', title: 'Hyperparameter Optimization (HPO)', summary: 'SearchSpace, Grid, Random, TPE Bayesian, GP-UCB/EI, MedianPruner, Successive Halving/ASHA, Hyperband, and PBT.' },
  { file: 'viz.up', id: 'viz', title: 'Visualization & Live Progress', summary: 'In-place animated for-loop ProgressBar, Unicode sparklines, terminal ASCII line charts, confusion matrices, SVG/CSV exporters, and up.num interop.' },
  { file: 'serving.up', id: 'serving', title: 'Edge Serving & Quantization', summary: 'INT8/INT4 post-training linear quantization, dynamic batching, latency telemetry, and OpenAI JSON/SSE serving.' },
  { file: 'graph_ir.up', id: 'graph-ir', title: 'Native Model Graph IR (.upgraph)', summary: 'Symbolic-shape N-D ModelGraph IR supporting static/dynamic shapes, control-flow subgraphs (If/Loop/Scan), fused LLM ops, quantization, and training metadata.' },
  { file: 'graph_codec.up', id: 'graph-codec', title: 'High-Compression .upgraph Codec', summary: 'Binary UPGR v1 container with string interning, varint encoding, FP16/BF16/INT8/INT4/SparseCSR/DeltaRLE adaptive compression, and FNV-64a integrity verification.' },
  { file: 'graph_opt.up', id: 'graph-opt', title: 'Graph Optimizer & InferenceSession', summary: 'Dead-node elimination, operator fusion (FusedLinearBiasAct, FusedResidualRMSNorm), adaptive weight compression, and standalone zero-tape GraphInferenceSession.' },
  { file: 'onnx_codec.up', id: 'onnx-codec', title: 'Bidirectional ONNX Protobuf Codec', summary: 'Pure-up ONNX IR v9 / Opset 18 binary Protobuf encoder and decoder with automatic fused-op lowering and cross-format compression benchmarks.' },
  { file: 'onnx.up', id: 'onnx', title: 'ONNX OpSet 18 Interoperability Facade', summary: 'High-level ONNX OpSet 18 model exporters (MLP/LayerNorm, Conv2d, RoPE/Attention/Slice/Concat/Reshape/Transpose), operator catalog, and numerical equivalence verifier.' },
  { file: 'checkpoint.up', id: 'checkpoint', title: 'Production Checkpointing Manager', summary: 'Atomic safetensors+JSON checkpoint bundles (model weights, optimizer moments, LR, RNG seed), FNV-64a integrity checks, best-metric tracking, and keep-last-K rotation.' },
  { file: 'tracking.up', id: 'tracking', title: 'Experiment Tracking & Remote Telemetry', summary: 'Structured local JSONL and remote HTTP Webhook / MLflow / W&B-compatible metric, hyperparameter, and system telemetry tracking with offline queue fallback.' },
  { file: 'artifacts.up', id: 'artifacts', title: 'Model Artifacts & Web Training Reports', summary: 'Versioned ModelArtifact registry, ModelCard provenance, FNV-64a file manifests, and self-contained interactive HTML5 monochrome training report dashboards.' },
  { file: 'web_demos_classical.up', id: 'web-demos-classical', title: 'Web Demos: Classical ML Kernels', summary: 'Browser & native isomorphic classical ML live demo kernels (LinearRegression, LogisticRegression, KMeans, PCA, KNN).' },
  { file: 'web_demos_nn.up', id: 'web-demos-nn', title: 'Web Demos: Neural Network Kernels', summary: 'Browser & native isomorphic MLP, Sequential, SimpleCnn, and RNN/LSTM/GRU live demo kernels.' },
  { file: 'web_demos_llm.up', id: 'web-demos-llm', title: 'Web Demos: LLM, PEFT, RL & Graph Kernels', summary: 'Browser & native isomorphic Transformer, Llama/Qwen/Gemma, PEFT, RL, Quant Serving, and .upgraph live demo kernels.' },
  { file: 'web_demos.up', id: 'web-demos', title: 'Isomorphic Web Inference Demos', summary: 'Unified live inference demo facade compiling natively via up (LLVM) and to ES2022 browser bundles via uptrans with verified cross-runtime numerical parity.' },
];

function parseDocBlock(lines) {
  const summaryLines = [];
  const params = [];
  let returns = '';
  const exampleLines = [];
  let inExample = false;

  for (const raw of lines) {
    const line = raw.replace(/^\s*##\s?/, '');
    if (line.startsWith('@example')) {
      inExample = true;
      continue;
    }
    if (inExample) {
      if (line.startsWith('@')) {
        inExample = false;
      } else {
        exampleLines.push(line);
        continue;
      }
    }
    const pm = line.match(/^@param\s+(\S+)\s+(.*)$/);
    if (pm) {
      params.push({ name: pm[1], desc: pm[2].trim() });
      continue;
    }
    const rm = line.match(/^@return\s+(.*)$/);
    if (rm) {
      returns = rm[1].trim();
      continue;
    }
    if (line.trim()) {
      summaryLines.push(line.trim());
    }
  }

  return {
    summary: summaryLines.join(' ').trim(),
    params,
    returns,
    example: exampleLines.join('\n').trim(),
  };
}

function parseModule(meta) {
  const fullPath = path.join(SRC_DIR, meta.file);
  const src = fs.readFileSync(fullPath, 'utf8');
  const lines = src.split('\n');

  const symbols = [];
  const missingDocs = [];
  let currentContainer = null;
  let braceDepth = 0;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();

    // Collect preceding ## docstring lines immediately above this declaration
    const collectDoc = (idx) => {
      const doc = [];
      let j = idx - 1;
      while (j >= 0 && /^\s*@/.test(lines[j])) {
        j--;
      }
      while (j >= 0 && /^\s*##/.test(lines[j])) {
        doc.unshift(lines[j]);
        j--;
      }
      return doc;
    };

    const collectFullFuncSig = (startIdx, firstLine) => {
      let joined = firstLine.trim();
      let k = startIdx;
      while (!joined.includes('{') && k + 1 < lines.length && (joined.includes('(') && !/\)\s*(?:->\s*[^\s{]+)?\s*$/.test(joined) || joined.endsWith('(') || joined.endsWith(','))) {
        k++;
        joined += ' ' + lines[k].trim();
        if (k - startIdx > 18) break;
      }
      return joined.replace(/\s*\{.*$/, '').replace(/\s+/g, ' ').replace(/\(\s+/g, '(').replace(/\s+\)/g, ')').trim();
    };

    const topDecl = braceDepth === 0 && line.match(/^(enum|class|struct|func|const)\s+((?:\[\[?[A-Za-z_][A-Za-z0-9_]*\]\]?\.[A-Za-z_][A-Za-z0-9_]*)|(?:[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?))(.*)$/);
    if (topDecl) {
      const [, kind, name, rest] = topDecl;
      const docLines = collectDoc(i);
      const parsed = parseDocBlock(docLines);
      const signature = `${kind} ${name}${rest.replace(/\s*\{\s*$/, '').trim() ? (kind === 'func' ? rest.replace(/\s*\{\s*$/, '') : '') : ''}`.trim();

      if (!parsed.summary) {
        missingDocs.push({ file: `src/${meta.file}`, line: i + 1, symbol: name, kind });
      }

      const rawSig = kind === 'func' ? collectFullFuncSig(i, line) : `${kind} ${name}`;
      const sigInfo = kind === 'func' ? parseSignatureTypes(rawSig) : { parsedParams: [], returnType: '' };
      const mergedParams = kind === 'func' ? mergeParams(sigInfo.parsedParams, parsed.params) : parsed.params;
      const returnType = sigInfo.returnType || '';
      const returnsDesc = parsed.returns || (returnType && returnType !== 'nil' ? `Returns a \`${returnType}\` value.` : '');

      const sym = {
        id: `${meta.id}.${name}`,
        module: meta.id,
        file: `src/${meta.file}`,
        line: i + 1,
        kind,
        name,
        signature: rawSig,
        summary: parsed.summary,
        params: mergedParams,
        returnType,
        returns: returnsDesc,
        example: parsed.example,
        members: [],
      };
      symbols.push(sym);
      if (kind === 'class' || kind === 'struct' || kind === 'enum') {
        currentContainer = sym;
      }
    } else if (braceDepth === 1 && currentContainer && (currentContainer.kind === 'class' || currentContainer.kind === 'struct')) {
      const methodDecl = line.match(/^\s{4}func\s+([A-Za-z_][A-Za-z0-9_]*)(.*)$/);
      if (methodDecl) {
        const [, mName, mRest] = methodDecl;
        const docLines = collectDoc(i);
        const parsed = parseDocBlock(docLines);
        const sig = collectFullFuncSig(i, line);
        if (!parsed.summary) {
          missingDocs.push({ file: `src/${meta.file}`, line: i + 1, symbol: `${currentContainer.name}.${mName}`, kind: 'method' });
        }
        const mInfo = parseSignatureTypes(sig);
        const mParams = mergeParams(mInfo.parsedParams, parsed.params);
        const mRetType = mInfo.returnType || '';
        const mRetDesc = parsed.returns || (mRetType && mRetType !== 'nil' ? `Returns \`${mRetType}\`.` : '');
        currentContainer.members.push({
          id: `${meta.id}.${currentContainer.name}.${mName}`,
          name: mName,
          kind: 'method',
          line: i + 1,
          signature: sig,
          summary: parsed.summary,
          params: mParams,
          returnType: mRetType,
          returns: mRetDesc,
          example: parsed.example,
        });
      }
    } else if (braceDepth === 1 && currentContainer && currentContainer.kind === 'enum') {
      if (trimmed && !trimmed.startsWith('#') && !trimmed.startsWith('}') && /^[A-Za-z_][A-Za-z0-9_]*$/.test(trimmed)) {
        currentContainer.members.push({
          id: `${meta.id}.${currentContainer.name}.${trimmed}`,
          name: trimmed,
          kind: 'variant',
          line: i + 1,
          signature: `${currentContainer.name}.${trimmed}`,
          summary: '',
          params: [],
          returnType: '',
          returns: '',
          example: '',
        });
      }
    }

    // Track brace depth (ignoring comments/strings roughly, sufficient for clean up syntax)
    const codePart = line.replace(/#.*$/, '').replace(/"(?:\\.|[^"\\])*"/g, '""');
    for (const ch of codePart) {
      if (ch === '{') braceDepth++;
      else if (ch === '}') {
        braceDepth = Math.max(0, braceDepth - 1);
        if (braceDepth === 0) currentContainer = null;
      }
    }
  }

  // Enrich class constructors & attach ONLY verified runnable examples (sym.example)
  for (const sym of symbols) {
    if ((sym.kind === 'class' || sym.kind === 'struct') && sym.params.length === 0) {
      const initM = sym.members.find((m) => m.name === 'init');
      if (initM) {
        sym.constructorSig = `${sym.name}${initM.signature.replace(/^func\s+init/, '')}`;
        if (initM.params.length > 0) sym.params = initM.params;
      }
    }
    if (sym.example && sym.example.trim()) {
      sym.example = sym.example.trim();
    } else if (FEATURED_EXAMPLES[sym.id]) {
      sym.example = FEATURED_EXAMPLES[sym.id].trim();
    } else {
      sym.example = '';
    }
    sym.exampleOutput = '';
  }

  return { ...meta, symbols, missingDocs };
}

function rewriteForLocalRun(code) {
  return String(code)
    .trim()
    .replace(/^import\s+up\.ml\.hub\.huggingface\b/gm, 'import src.hub.huggingface')
    .replace(/^import\s+up\.ml\.hub\.kaggle\b/gm, 'import src.hub.kaggle')
    .replace(/^import\s+up\.ml\.hub\b/gm, 'import src.hub.mod')
    .replace(/^import\s+up\.ml\b/gm, 'import src.mod')
    .replace(/\bfrom\s+up\.ml\.hub\.huggingface\b/gm, 'from src.hub.huggingface')
    .replace(/\bfrom\s+up\.ml\.hub\.kaggle\b/gm, 'from src.hub.kaggle')
    .replace(/\bfrom\s+up\.ml\.hub\b/gm, 'from src.hub.mod')
    .replace(/\bfrom\s+up\.ml\b/gm, 'from src.mod');
}

async function captureVerifiedOutputs(modules) {
  const tasks = [];
  for (const m of modules) {
    const qs = MODULE_QUICKSTARTS[m.id] || '';
    if (qs.trim()) {
      tasks.push({ key: `quickstart:${m.id}`, code: qs.trim() });
    }
    for (const sym of m.symbols) {
      if (sym.example && sym.example.trim()) {
        tasks.push({ key: `symbol:${sym.id}`, code: sym.example.trim() });
      }
    }
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'upml-ref-out-'));
  const outputs = {};
  let failed = 0;
  const upBin = process.env.UP_BIN || 'up';

  const runTask = (idx) => new Promise((resolve) => {
    const t = tasks[idx];
    const tmpFile = path.join(tmpDir, `ref_${idx}.up`);
    fs.writeFileSync(tmpFile, rewriteForLocalRun(t.code) + '\n', 'utf8');
    const optArgs = process.env.UP_SNIPPET_OPT ? ['run', process.env.UP_SNIPPET_OPT, tmpFile] : ['run', tmpFile];
    const child = spawn(upBin, optArgs, {
      cwd: ROOT,
      env: { ...process.env, UP_ML_OFFLINE_DEMO: '1', UP_NO_AUTO_DISPATCH: '1' },
    });
    let out = '';
    let err = '';
    child.stdout.on('data', (d) => { out += d; });
    child.stderr.on('data', (d) => { err += d; });
    const timer = setTimeout(() => { child.kill('SIGTERM'); }, 90000);
    child.on('close', (code) => {
      clearTimeout(timer);
      if (code === 0) {
        const clean = out.replace(/\r\n/g, '\n').trim();
        outputs[t.key] = clean || '(completed with no output)';
        console.log(`PASS [ref -O3] ${t.key}: ${outputs[t.key].split('\n')[0].slice(0, 88)}`);
      } else {
        failed++;
        console.error(`FAIL [ref -O3] ${t.key}:\n${(err || out || `exit ${code}`).trim()}`);
      }
      resolve();
    });
  });

  const concurrency = Math.max(1, Math.min(4, os.cpus().length));
  let cursor = 0;
  await Promise.all(Array.from({ length: concurrency }, async () => {
    while (cursor < tasks.length) {
      const i = cursor++;
      await runTask(i);
    }
  }));

  fs.rmSync(tmpDir, { recursive: true, force: true });
  if (failed > 0) {
    throw new Error(`gen-docs --capture-outputs: ${failed}/${tasks.length} reference snippets failed`);
  }

  const sorted = {};
  for (const k of Object.keys(outputs).sort()) sorted[k] = outputs[k];
  fs.writeFileSync(REF_OUTPUTS_FILE, JSON.stringify(sorted, null, 2) + '\n', 'utf8');
  console.log(`gen-docs: captured ${Object.keys(sorted).length} verified up run -O3 outputs -> scripts/reference-outputs.json`);
  return sorted;
}

function generateMarkdown(modules, stats) {
  const lines = [];
  lines.push('# up.ml API Reference');
  lines.push('');
  lines.push(`Complete API reference across all ${stats.moduleCount} modules in \`up.ml\`.`);
  lines.push('');
  lines.push('## Modules');
  lines.push('');
  for (const mod of modules) {
    lines.push(`- [${mod.title} (\`src/${mod.file}\`)](#${mod.id}): ${mod.summary}`);
  }
  lines.push('');

  for (const mod of modules) {
    lines.push(`## ${mod.title} {#${mod.id}}`);
    lines.push('');
    lines.push(`Source: \`src/${mod.file}\`. ${mod.summary}`);
    lines.push('');
    if (MODULE_QUICKSTARTS[mod.id]) {
      lines.push('```up');
      lines.push(MODULE_QUICKSTARTS[mod.id]);
      lines.push('```');
      lines.push('');
    }
    for (const sym of mod.symbols) {
      lines.push(`### \`${sym.signature}\``);
      lines.push('');
      lines.push(sym.summary);
      lines.push('');
      if (sym.params.length > 0) {
        lines.push('Parameters:');
        lines.push('');
        for (const p of sym.params) {
          const typeTag = p.type ? ` (\`${p.type}\`)` : '';
          lines.push(`- \`${p.name}\`${typeTag}: ${p.desc}`);
        }
        lines.push('');
      }
      if (sym.returns) {
        lines.push(`Returns: ${sym.returns}`);
        lines.push('');
      }
      if (sym.example) {
        lines.push('```up');
        lines.push(sym.example);
        lines.push('```');
        lines.push('');
      }
      if (sym.kind === 'enum' && sym.members.length > 0) {
        lines.push(`Variants: ${sym.members.map((m) => `\`${m.name}\``).join(', ')}`);
        lines.push('');
      }
      if ((sym.kind === 'class' || sym.kind === 'struct') && sym.members.length > 0) {
        for (const m of sym.members) {
          lines.push(`#### \`${sym.name}.${m.signature.replace(/^func\s+/, '')}\``);
          lines.push('');
          lines.push(m.summary);
          lines.push('');
          if (m.params.length > 0) {
            lines.push('Parameters:');
            lines.push('');
            for (const p of m.params) {
              const typeTag = p.type ? ` (\`${p.type}\`)` : '';
              lines.push(`- \`${p.name}\`${typeTag}: ${p.desc}`);
            }
            lines.push('');
          }
          if (m.returns) {
            lines.push(`Returns: ${m.returns}`);
            lines.push('');
          }
        }
      }
    }
  }
  return lines.join('\n').trimEnd() + '\n';
}

function generateUpx(modules, stats, refOutputs) {
  const modGroupMap = new Map();
  for (const grp of REFERENCE_GROUPS) {
    for (const mid of grp.modules) modGroupMap.set(mid, grp.id);
  }
  for (const m of modules) {
    if (!modGroupMap.has(m.id)) {
      throw new Error(`gen-docs: module "${m.id}" is not assigned to any REFERENCE_GROUPS entry`);
    }
  }
  const serializedMods = modules.map((m) => {
    const qs = MODULE_QUICKSTARTS[m.id] || '';
    const qsOut = qs ? (refOutputs[`quickstart:${m.id}`] || '') : '';
    const syms = m.symbols.map((s) => ({
      ...s,
      exampleOutput: s.example ? (refOutputs[`symbol:${s.id}`] || '') : '',
    }));
    return {
      id: m.id,
      group: modGroupMap.get(m.id),
      file: `src/${m.file}`,
      title: m.title,
      summary: m.summary,
      quickstart: qs,
      quickstartOutput: qsOut,
      symbols: syms,
    };
  });
  const modLines = serializedMods.map((m) => '  ' + JSON.stringify(m)).join(',\n');
  return [
    '// Auto-generated by scripts/gen-docs.mjs from src/**/*.up docstrings. Do not edit manually.',
    `export const referenceStats = ${JSON.stringify(stats, null, 2)};`,
    `export const referenceGroups = ${JSON.stringify(REFERENCE_GROUPS, null, 2)};`,
    `export const referenceModules = [\n${modLines}\n];`,
    '',
  ].join('\n');
}

async function main() {
  const checkOnly = process.argv.includes('--check');
  const captureOutputs = process.argv.includes('--capture-outputs');

  // Verify every .up file in src/ (including nested subdirs like src/hub/) is registered in MODULE_META
  const walkUpFiles = (dir, prefix = '') => {
    const out = [];
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const rel = prefix ? `${prefix}/${ent.name}` : ent.name;
      if (ent.isDirectory()) out.push(...walkUpFiles(path.join(dir, ent.name), rel));
      else if (ent.name.endsWith('.up')) out.push(rel);
    }
    return out;
  };
  const diskFiles = walkUpFiles(SRC_DIR).sort();
  const metaFiles = MODULE_META.map((m) => m.file).sort();
  const unregistered = diskFiles.filter((f) => !metaFiles.includes(f));
  if (unregistered.length > 0) {
    console.error('gen-docs: unregistered src/*.up files:', unregistered.join(', '));
    process.exit(1);
  }

  const modules = MODULE_META.map(parseModule);
  const allMissing = modules.flatMap((m) => m.missingDocs);

  let totalSymbols = 0;
  for (const m of modules) {
    for (const s of m.symbols) {
      totalSymbols++;
      for (const mem of s.members) {
        if (mem.kind === 'method') totalSymbols++;
      }
    }
  }
  const documentedSymbols = totalSymbols - allMissing.length;
  const coveragePct = totalSymbols === 0 ? 100 : Math.round((documentedSymbols / totalSymbols) * 1000) / 10;

  const stats = {
    moduleCount: modules.length,
    totalSymbols,
    documentedSymbols,
    coveragePct,
  };

  if (allMissing.length > 0) {
    console.error(`gen-docs: docstring coverage is ${coveragePct}% (${documentedSymbols}/${totalSymbols}). Missing docstrings:`);
    for (const miss of allMissing) {
      console.error(`  - ${miss.file}:${miss.line} (${miss.kind} ${miss.symbol})`);
    }
    process.exit(1);
  }

  let refOutputs = {};
  if (captureOutputs) {
    refOutputs = await captureVerifiedOutputs(modules);
  } else if (fs.existsSync(REF_OUTPUTS_FILE)) {
    refOutputs = JSON.parse(fs.readFileSync(REF_OUTPUTS_FILE, 'utf8'));
  }

  // Verify every quickstart and sym.example has a non-empty verified output
  const missingOutputs = [];
  for (const m of modules) {
    if (MODULE_QUICKSTARTS[m.id] && !refOutputs[`quickstart:${m.id}`]) {
      missingOutputs.push(`quickstart:${m.id}`);
    }
    for (const s of m.symbols) {
      if (s.example && !refOutputs[`symbol:${s.id}`]) {
        missingOutputs.push(`symbol:${s.id}`);
      }
    }
  }
  if (missingOutputs.length > 0) {
    console.error(`gen-docs: missing verified up run -O3 outputs for ${missingOutputs.length} snippet(s): ${missingOutputs.slice(0, 8).join(', ')}. Run \`node scripts/gen-docs.mjs --capture-outputs\`.`);
    process.exit(1);
  }

  const mdContent = generateMarkdown(modules, stats);
  const upxContent = generateUpx(modules, stats, refOutputs);

  if (checkOnly) {
    let outOfSync = false;
    if (!fs.existsSync(OUT_MD) || fs.readFileSync(OUT_MD, 'utf8') !== mdContent) {
      console.error('gen-docs --check: docs/REFERENCE.md is out of sync. Run `node scripts/gen-docs.mjs`.');
      outOfSync = true;
    }
    if (!fs.existsSync(OUT_UPX) || fs.readFileSync(OUT_UPX, 'utf8') !== upxContent) {
      console.error('gen-docs --check: website/src/data/reference.upx is out of sync. Run `node scripts/gen-docs.mjs`.');
      outOfSync = true;
    }
    if (outOfSync) process.exit(1);
    console.log(`gen-docs --check: PASS (${documentedSymbols}/${totalSymbols} symbols, 100% coverage, ${Object.keys(refOutputs).length} verified outputs in sync)`);
    return;
  }

  fs.mkdirSync(path.dirname(OUT_MD), { recursive: true });
  fs.mkdirSync(path.dirname(OUT_UPX), { recursive: true });
  fs.writeFileSync(OUT_MD, mdContent, 'utf8');
  fs.writeFileSync(OUT_UPX, upxContent, 'utf8');
  console.log(`gen-docs: generated docs/REFERENCE.md and website/src/data/reference.upx (${documentedSymbols}/${totalSymbols} symbols, 100% coverage, ${Object.keys(refOutputs).length} verified outputs)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
