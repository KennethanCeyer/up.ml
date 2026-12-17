#!/usr/bin/env node
/**
 * Isolated GCP n2-standard-8 Fair ML Peer Benchmark Runner for up.ml
 * Invoked via:
 *   gh workflow run bench-n2-gcp.yml -R KennethanCeyer/up --ref main \
 *     -f suite=repo -f target_repo=up.ml -f bench_profile=ml-audio \
 *     -f bench_script=benchmarks/run_n2_ml_peers.mjs
 *
 * Compares up.ml (-O3, eager, lazy/jit fused, and upflow parallel) fairly against:
 *   - PyTorch CPU (torch)
 *   - JAX CPU (jax.jit)
 *   - ONNX Runtime CPU (onnxruntime)
 * with ZERO '-' gaps across every workload.
 */
import { execFileSync, execSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const RESULTS_JSON = path.join(ROOT, 'benchmarks', 'results.json');

function findUpBin() {
  if (process.env.UP_BIN && fs.existsSync(process.env.UP_BIN)) return process.env.UP_BIN;
  const localUp = path.join(os.homedir(), '.local', 'bin', 'up');
  if (fs.existsSync(localUp)) return localUp;
  return 'up';
}

function findPythonBin() {
  const venvPy = process.env.BENCH_VENV
    ? path.join(process.env.BENCH_VENV, 'bin', 'python')
    : path.join(os.homedir(), 'bench-venv', 'bin', 'python');
  if (fs.existsSync(venvPy)) return venvPy;
  return 'python3';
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
  const pyBin = findPythonBin();
  const upVer = execSync(`${upBin} --version`, { encoding: 'utf8' }).trim();

  const envMeta =
    process.env.BENCH_ENV_JSON && fs.existsSync(process.env.BENCH_ENV_JSON)
      ? JSON.parse(fs.readFileSync(process.env.BENCH_ENV_JSON, 'utf8'))
      : {
          machineType: 'local',
          cpuPlatform: os.arch(),
          cpu: os.cpus()[0]?.model?.trim() || 'Unknown CPU',
          vcpus: os.cpus().length,
          memoryGb: round(os.totalmem() / (1024 ** 3), 1),
          os: `${os.type()} ${os.release()} (${os.arch()})`,
          upVersion: upVer,
          runId: process.env.BENCH_RUN_ID || '',
          runUrl: process.env.BENCH_RUN_URL || '',
          timestampUtc: new Date().toISOString(),
          methodology: 'Median of timed iterations after warmup.',
        };

  const binPath = path.join(os.tmpdir(), 'up_ml_n2_bench_o3');
  console.log(`[n2-bench] Compiling benchmarks/bench_up_ml_n2.up with ${upBin} build -O3...`);
  execFileSync(upBin, ['build', '-O3', '--no-cache', '-o', binPath, 'benchmarks/bench_up_ml_n2.up'], {
    cwd: ROOT,
    stdio: 'inherit',
  });

  console.log('[n2-bench] Running up.ml (-O3) workloads + lazy/jit fusion + upflow parallel scaling...');
  const upStdout = execFileSync(binPath, [], { cwd: ROOT, encoding: 'utf8' });
  console.log(upStdout.trim());
  const up = parseKvBlock(upStdout);

  console.log(`[n2-bench] Running real peer ML libraries (PyTorch CPU, JAX CPU, ONNX Runtime CPU) via ${pyBin}...`);
  const peerStdout = execFileSync(pyBin, ['benchmarks/bench_peer_ml_n2.py'], { cwd: ROOT, encoding: 'utf8' });
  console.log(peerStdout.trim());
  const peers = JSON.parse(peerStdout.trim());

  const results = {
    generatedAt: new Date().toISOString(),
    environment: {
      ...envMeta,
      upVersion: upVer,
      peerLibraries: {
        torch: peers.torch.version,
        jax: peers.jax.version,
        onnxruntime: peers.ort.version,
      },
    },
    upMetrics: up,
    peers,
    suites: [
      {
        id: 'mlp_step',
        label: 'MLP Step',
        title: '2-Layer MLP Train Step (Fwd + Bwd + AdamW, us, lower is better)',
        unit: 'us',
        lowerIsBetter: true,
        rows: [
          { lang: 'up.ml (-O3)', value: round(up.mlp_step_us, 1), highlight: true },
          { lang: peers.torch.version, value: round(peers.torch.mlp_step_us, 1), peerLib: true },
          { lang: peers.jax.version, value: round(peers.jax.mlp_step_us, 1), peerLib: true },
          { lang: peers.ort.version, value: round(peers.ort.mlp_step_us, 1), peerLib: true },
        ].sort((a, b) => a.value - b.value),
      },
      {
        id: 'matmul_gelu_128',
        label: 'Matmul+GELU',
        title: '128x128 Linear + Bias + GELU (Eager vs Lazy/jit vs Peers, us, lower is better)',
        unit: 'us',
        lowerIsBetter: true,
        rows: [
          { lang: 'up.ml (-O3, lazy/jit fused)', value: round(up.matmul_gelu_fused_us, 1), highlight: true },
          { lang: 'up.ml (-O3, eager)', value: round(up.matmul_gelu_eager_us, 1) },
          { lang: peers.torch.version, value: round(peers.torch.matmul_gelu_128_us, 1), peerLib: true },
          { lang: peers.jax.version, value: round(peers.jax.matmul_gelu_128_us, 1), peerLib: true },
          { lang: peers.ort.version, value: round(peers.ort.matmul_gelu_128_us, 1), peerLib: true },
        ].sort((a, b) => a.value - b.value),
      },
      {
        id: 'rmsnorm_mha',
        label: 'RMSNorm + MHA',
        title: 'RMSNorm + Causal Multi-Head Attention (seq=32, dim=64, 4 heads, us, lower is better)',
        unit: 'us',
        lowerIsBetter: true,
        rows: [
          { lang: 'up.ml (-O3, 1 thread)', value: round(up.rmsnorm_mha_1t_us, 1), highlight: true },
          { lang: 'up.ml (-O3, upflow 4t)', value: round(up.rmsnorm_mha_4t_us, 1) },
          { lang: peers.torch.version, value: round(peers.torch.rmsnorm_mha_us, 1), peerLib: true },
          { lang: peers.jax.version, value: round(peers.jax.rmsnorm_mha_us, 1), peerLib: true },
          { lang: peers.ort.version, value: round(peers.ort.rmsnorm_mha_us, 1), peerLib: true },
        ].sort((a, b) => a.value - b.value),
      },
      {
        id: 'int8_gemv',
        label: 'INT8 GEMV',
        title: 'INT8 Quantized GEMV (4x 512x512 LLM Projections, us, lower is better)',
        unit: 'us',
        lowerIsBetter: true,
        rows: [
          { lang: 'up.ml (-O3)', value: round(up.int8_gemv_us, 1), highlight: true },
          { lang: peers.torch.version, value: round(peers.torch.int8_gemv_us, 1), peerLib: true },
          { lang: peers.jax.version, value: round(peers.jax.int8_gemv_us, 1), peerLib: true },
          { lang: peers.ort.version, value: round(peers.ort.int8_gemv_us, 1), peerLib: true },
        ].sort((a, b) => a.value - b.value),
      },
      {
        id: 'adamw_sweep',
        label: 'AdamW Sweep',
        title: 'AdamW Parameter Sweep (65,536 Weights, us, lower is better)',
        unit: 'us',
        lowerIsBetter: true,
        rows: [
          { lang: 'up.ml (-O3)', value: round(up.adamw_sweep_us, 1), highlight: true },
          { lang: peers.torch.version, value: round(peers.torch.adamw_sweep_us, 1), peerLib: true },
          { lang: peers.jax.version, value: round(peers.jax.adamw_sweep_us, 1), peerLib: true },
          { lang: peers.ort.version, value: round(peers.ort.adamw_sweep_us, 1), peerLib: true },
        ].sort((a, b) => a.value - b.value),
      },
      {
        id: 'memory_rss',
        label: 'Peak RSS',
        title: 'Process Peak Resident Memory (MB, lower is better)',
        unit: 'MB',
        lowerIsBetter: true,
        rows: [
          { lang: 'up.ml (-O3)', value: round(up.rss_mb, 1), highlight: true },
          { lang: peers.ort.version, value: round(peers.ort.rss_mb, 1), peerLib: true },
          { lang: peers.torch.version, value: round(peers.torch.rss_mb, 1), peerLib: true },
          { lang: peers.jax.version, value: round(peers.jax.rss_mb, 1), peerLib: true },
        ].sort((a, b) => a.value - b.value),
      },
    ],
    pillarBenchmarks: {
      lazyFusionBlock: {
        description: '128x128 Linear + Bias + GELU + Residual + LayerNorm',
        eagerUs: round(up.fused_block_eager_us, 1),
        lazyJitUs: round(up.fused_block_lazy_us, 1),
        speedup: round(up.fused_block_eager_us / Math.max(1e-6, up.fused_block_lazy_us), 2),
        eliminatedIntermediates: up.fused_block_eliminated,
      },
      upflowParallelMatmul256: {
        description: '384x384 Matmul via upflow MlFlowPool',
        threads1Us: round(up.par_matmul_256_1t_us, 1),
        threads2Us: round(up.par_matmul_256_2t_us, 1),
        threads4Us: round(up.par_matmul_256_4t_us, 1),
        speedup4t: round(up.par_matmul_256_1t_us / Math.max(1e-6, up.par_matmul_256_4t_us), 2),
      },
    },
    llmSummary: [
      {
        family: 'Llama 3 (4 layer, dim 128)',
        latencyMs: round(up.llama_ms_tok, 3),
        tokensPerSec: round(1000.0 / Math.max(1e-6, up.llama_ms_tok), 1),
        notes: 'GQA 4:2, RoPE 500k, SwiGLU',
      },
      {
        family: 'Qwen 3 (4 layer, dim 128)',
        latencyMs: round(up.qwen3_ms_tok, 3),
        tokensPerSec: round(1000.0 / Math.max(1e-6, up.qwen3_ms_tok), 1),
        notes: 'GQA 4:2, QK-Norm, RoPE 1M',
      },
      {
        family: 'Gemma 3 (4 layer, dim 128)',
        latencyMs: round(up.gemma3_ms_tok, 3),
        tokensPerSec: round(1000.0 / Math.max(1e-6, up.gemma3_ms_tok), 1),
        notes: 'Pre+Post RMSNorm (+1), GeGLU',
      },
    ],
  };

  fs.writeFileSync(RESULTS_JSON, JSON.stringify(results, null, 2) + '\n', 'utf8');
  console.log(`[n2-bench] Saved ${RESULTS_JSON}`);
}

main();
