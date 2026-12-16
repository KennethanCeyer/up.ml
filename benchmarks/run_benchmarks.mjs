#!/usr/bin/env node
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const RESULTS_JSON = path.join(ROOT, 'benchmarks', 'results.json');
const RESULTS_UPX = path.join(ROOT, 'website', 'src', 'data', 'benchmarks.upx');

function findUpBin() {
  const localUp = path.join(os.homedir(), '.local', 'bin', 'up');
  if (fs.existsSync(localUp)) return localUp;
  return 'up';
}

function parseKvBlock(stdout) {
  const out = {};
  for (const line of stdout.split('\n')) {
    const m = line.trim().match(/^([a-z0-9_]+)=(.+)$/);
    if (m) out[m[1]] = Number(m[2]);
  }
  return out;
}

function round(v, d = 2) {
  const f = 10 ** d;
  return Math.round(v * f) / f;
}

function main() {
  const upBin = findUpBin();
  const upVer = execSync(`${upBin} --version`, { encoding: 'utf8' }).trim();
  const pyVer = execSync('python3 --version', { encoding: 'utf8' }).trim();
  const cpus = os.cpus();
  const cpuModel = cpus[0]?.model?.trim() || 'Unknown CPU';

  const binPath = path.join(os.tmpdir(), 'up_ml_bench_o3');
  console.log(`Compiling benchmarks/bench_ml.up with ${upBin} build -O3...`);
  execSync(`${upBin} build -O3 --no-cache -o "${binPath}" benchmarks/bench_ml.up`, {
    cwd: ROOT,
    stdio: 'inherit',
  });

  console.log('Running up.ml (-O3) benchmark suite...');
  const upOut = execSync(`"${binPath}"`, { cwd: ROOT, encoding: 'utf8' });
  const up = parseKvBlock(upOut);

  console.log('Running Python 3 stdlib baseline...');
  const pyOut = execSync('python3 benchmarks/bench_python.py', { cwd: ROOT, encoding: 'utf8' });
  const py = JSON.parse(pyOut.trim());

  const results = {
    generatedAt: new Date().toISOString(),
    environment: {
      os: `${os.type()} ${os.release()} (${os.arch()})`,
      cpu: cpuModel,
      cores: cpus.length,
      upVersion: upVer,
      upFlags: 'up build -O3 (libLLVM 18 embedded)',
      pythonBaseline: `${pyVer} (pure stdlib, NumPy/PyTorch not installed on host)`,
    },
    workloads: [
      {
        id: 'autograd',
        name: 'Autograd Matmul + GELU',
        input: '64x64 matmul -> GELU -> mean -> backward',
        warmup: 10,
        iterations: 100,
        unit: 'ms/step',
        upMs: up.autograd_avg_ms,
        pyMs: py.autograd_avg_ms,
        upThroughput: up.autograd_ops_sec,
        pyThroughput: py.autograd_ops_sec,
        throughputUnit: 'steps/s',
        speedup: round(py.autograd_avg_ms / Math.max(1e-6, up.autograd_avg_ms), 1),
      },
      {
        id: 'mlp',
        name: 'MLP Train Step (AdamW)',
        input: 'Batch 16, 64 -> 128 -> 64 ReLU + MSE + backward',
        warmup: 10,
        iterations: 100,
        unit: 'ms/step',
        upMs: up.mlp_avg_ms,
        pyMs: py.mlp_avg_ms,
        upThroughput: up.mlp_steps_sec,
        pyThroughput: py.mlp_steps_sec,
        throughputUnit: 'steps/s',
        speedup: round(py.mlp_avg_ms / Math.max(1e-6, up.mlp_avg_ms), 1),
      },
      {
        id: 'attention',
        name: 'Transformer Block Step',
        input: 'Seq 16, dim 32, ffDim 64 pre-norm SelfAttention + AdamW',
        warmup: 10,
        iterations: 80,
        unit: 'ms/step',
        upMs: up.attn_avg_ms,
        pyMs: null,
        upThroughput: up.attn_steps_sec,
        pyThroughput: null,
        throughputUnit: 'steps/s',
        speedup: null,
      },
      {
        id: 'llm_llama',
        name: 'Llama 3 Forward Decode',
        input: '4 layers, dim 128, inter 384, vocab 2048, GQA 4:2, KV-Cache',
        warmup: 8,
        iterations: 32,
        unit: 'ms/tok',
        upMs: up.llama_ms_tok,
        pyMs: py.llama_ms_tok,
        upThroughput: up.llama_tok_sec,
        pyThroughput: py.llama_tok_sec,
        throughputUnit: 'tok/s',
        speedup: round(py.llama_ms_tok / Math.max(1e-6, up.llama_ms_tok), 1),
      },
      {
        id: 'edge_serving',
        name: 'Edge Serving (INT8 + SSE)',
        input: '256x256 INT8 matvec + OpenAI JSON + SSE delta formatting',
        warmup: 30,
        iterations: 300,
        unit: 'us/req',
        upMs: round(up.edge_avg_us / 1000, 4),
        upUs: up.edge_avg_us,
        pyUs: py.edge_avg_us,
        upThroughput: up.edge_req_sec,
        pyThroughput: py.edge_req_sec,
        throughputUnit: 'req/s',
        speedup: round(py.edge_avg_us / Math.max(1e-6, up.edge_avg_us), 1),
      },
    ],
    llmArchitectures: [
      {
        id: 'llama',
        name: 'Llama 3',
        activation: 'SwiGLU',
        norm: 'RMSNorm',
        msPerToken: up.llama_ms_tok,
        tokensPerSec: up.llama_tok_sec,
      },
      {
        id: 'qwen3',
        name: 'Qwen 3',
        activation: 'SwiGLU + QK-Norm',
        norm: 'RMSNorm',
        msPerToken: up.qwen3_ms_tok,
        tokensPerSec: up.qwen3_tok_sec,
      },
      {
        id: 'gemma3',
        name: 'Gemma 3',
        activation: 'GeGLU + Post-Norms',
        norm: 'RMSNorm (+1)',
        msPerToken: up.gemma3_ms_tok,
        tokensPerSec: up.gemma3_tok_sec,
      },
    ],
    loraComparison: {
      shape: '128x128 Linear (rank 8, alpha 16)',
      fullParams: 16384,
      loraParams: 2048,
      paramReductionPct: 87.5,
      fullStepMs: up.lora_full_ms,
      loraStepMs: up.lora_adapter_ms,
      speedup: round(up.lora_full_ms / Math.max(1e-6, up.lora_adapter_ms), 2),
    },
    memory: {
      upRssMb: up.rss_mb,
      pyRssMb: py.rss_mb,
      int8CompressionRatio: up.edge_int8_ratio,
      int8DequantMse: up.edge_int8_mse,
      int4CompressionRatio: up.edge_int4_ratio,
      int4DequantMse: up.edge_int4_mse,
    },
    crossLanguage: fs.existsSync(path.join(ROOT, 'benchmarks', 'compare', 'results.json'))
      ? JSON.parse(fs.readFileSync(path.join(ROOT, 'benchmarks', 'compare', 'results.json'), 'utf8'))
      : null,
  };

  fs.writeFileSync(RESULTS_JSON, JSON.stringify(results, null, 2) + '\n', 'utf8');
  fs.mkdirSync(path.dirname(RESULTS_UPX), { recursive: true });
  const upxContent = [
    '// Auto-generated by benchmarks/run_benchmarks.mjs from real measured runs. Do not edit manually.',
    `export const benchmarkResults = ${JSON.stringify(results, null, 2)};`,
    '',
  ].join('\n');
  fs.writeFileSync(RESULTS_UPX, upxContent, 'utf8');

  console.log('Saved benchmarks/results.json and website/src/data/benchmarks.upx');
  console.log(JSON.stringify(results.workloads.map((w) => ({
    id: w.id,
    upMs: w.upMs,
    pyMs: w.pyMs,
    upThroughput: w.upThroughput,
    speedup: w.speedup,
  })), null, 2));
}

main();
