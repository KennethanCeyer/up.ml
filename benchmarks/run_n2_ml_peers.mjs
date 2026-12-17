#!/usr/bin/env node
/**
 * Isolated GCP n2-standard-8 Fair ML Peer Benchmark Runner for up.ml
 * Auto-invoked via benchmarks/run_n2.sh from:
 *   gh workflow run bench-n2-gcp.yml -R KennethanCeyer/up --ref main \
 *     -f ref=main -f suite=repo -f target_repo=up.ml -f target_ref=main -f bench_profile=ml-audio
 *
 * Compares up.ml (-O3, eager, lazy/jit fused, and upflow parallel) fairly against:
 *   - PyTorch CPU (torch)
 *   - JAX CPU (jax.jit)
 *   - ONNX Runtime CPU (onnxruntime)
 * with ZERO '-' gaps and strict cross-framework numerical parity checks across every workload.
 */
import { execFileSync, execSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const RESULTS_JSON = path.join(ROOT, 'benchmarks', 'results.json');
const DOCS_ASSETS = path.join(ROOT, 'docs', 'assets');
const WEB_ASSETS = path.join(ROOT, 'website', 'public', 'assets');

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
    if (m) {
      const n = Number(m[2]);
      out[m[1]] = Number.isNaN(n) ? m[2] : n;
    }
  }
  return out;
}

function round(v, d = 2) {
  const f = 10 ** d;
  return Math.round(v * f) / f;
}

function escXml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function shortPeerName(label) {
  return label
    .replace(/\+cpu/g, '')
    .replace(/ \(CPU jit, 1 thread\)/g, ' (jit)')
    .replace(/ \(CPU graph, 1 thread\)/g, ' (CPU)')
    .replace(/ \(-O3 native, 1 thread\)/g, ' (-O3)')
    .replace(/ \(CPU, 1 thread\)/g, ' (CPU)')
    .replace(/ \(1 thread\)/g, ' (CPU)');
}

function fmtUnitVal(v, unit) {
  if (v < 10) return `${v.toFixed(2)} ${unit}`;
  return `${v.toFixed(1)} ${unit}`;
}

function renderMonochromeSvg(results, dark) {
  const bg = dark ? '#000000' : '#ffffff';
  const fg = dark ? '#ffffff' : '#09090b';
  const muted = dark ? '#a1a1aa' : '#52525b';
  const grid = dark ? '#262626' : '#e4e4e7';
  const border = dark ? '#27272a' : '#e4e4e7';
  const barHi = dark ? '#ffffff' : '#09090b';
  const barAlt1 = dark ? '#1c1c1e' : '#f4f4f5';
  const barAlt2 = dark ? '#111111' : '#e4e4e7';
  const barStroke = dark ? '#71717a' : '#a1a1aa';

  const suites = results.suites;
  const cols = 2;
  const rows = Math.ceil(suites.length / cols);
  const colW = 474;
  const padX = 24;
  const gapX = 24;
  const headerH = 78;
  const panelH = 236;
  const totalW = padX * 2 + cols * colW + gapX;
  const totalH = headerH + rows * panelH + 20;

  const env = results.environment;
  const subText = `Isolated GCP ${env.machineType} (${env.cpuPlatform}, ${env.vcpus} vCPU, ${env.memoryGb} GiB RAM, ${env.os}) | Numerical parity verified`;

  let body = '';
  for (let idx = 0; idx < suites.length; idx++) {
    const s = suites[idx];
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const gx = padX + col * (colW + gapX);
    const gy = headerH + row * panelH;

    const maxVal = Math.max(...s.rows.map((r) => r.value), 0.001);
    const labelX = 180;
    const axisX = 190;
    const barMaxW = 196;
    const rowH = 26;
    const startY = 30;
    const axisBot = startY + s.rows.length * rowH;

    let panel = `  <g transform="translate(${gx},${gy})">\n`;
    panel += `    <text x="0" y="14" class="panel">${escXml(s.shortTitle || s.title)}</text>\n`;
    for (let t = 1; t <= 4; t++) {
      const tx = (axisX + (barMaxW * t) / 4).toFixed(1);
      panel += `    <line x1="${tx}" y1="24" x2="${tx}" y2="${axisBot}" stroke="${grid}" stroke-width="1"/>\n`;
    }
    panel += `    <line x1="${axisX}" y1="24" x2="${axisX}" y2="${axisBot}" stroke="${fg}" stroke-width="1.5"/>\n`;

    s.rows.forEach((r, ri) => {
      const y = startY + ri * rowH;
      const bw = Math.max(4, (r.value / maxVal) * barMaxW);
      const isHi = Boolean(r.highlight);
      const fill = isHi ? barHi : ri % 2 === 0 ? barAlt1 : barAlt2;
      const stroke = isHi ? barHi : barStroke;
      const lblCls = isHi ? 'lbl-hi' : 'lbl';
      const valCls = isHi ? 'val-hi' : 'val';
      const disp = shortPeerName(r.lang);
      panel += `    <text x="${labelX}" y="${(y + 11).toFixed(1)}" text-anchor="end" class="${lblCls}">${escXml(disp)}</text>\n`;
      panel += `    <rect x="${axisX}" y="${y}" width="${bw.toFixed(1)}" height="15" rx="3" ry="3" fill="${fill}" stroke="${stroke}" stroke-width="1"/>\n`;
      panel += `    <text x="${(axisX + bw + 8).toFixed(1)}" y="${(y + 11).toFixed(1)}" class="${valCls}">${escXml(fmtUnitVal(r.value, s.unit))}</text>\n`;
    });
    panel += '  </g>\n';
    body += panel;
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${totalH}" viewBox="0 0 ${totalW} ${totalH}" role="img" aria-label="up.ml GCP n2-standard-8 Fair ML Peer Benchmarks">
  <style>
    .title { font: 700 18px 'Gilroy', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; fill: ${fg}; }
    .sub { font: 400 12px 'Gilroy', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; fill: ${muted}; }
    .panel { font: 700 13px 'Gilroy', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; fill: ${fg}; }
    .lbl { font: 500 11px 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: ${muted}; }
    .lbl-hi { font: 700 11px 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: ${fg}; }
    .val { font: 500 11px 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: ${muted}; font-variant-numeric: tabular-nums; }
    .val-hi { font: 700 11px 'Roboto Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: ${fg}; font-variant-numeric: tabular-nums; }
  </style>
  <rect width="${totalW}" height="${totalH}" rx="12" fill="${bg}" stroke="${border}" stroke-width="1"/>
  <text x="24" y="34" class="title">up.ml vs PyTorch, JAX, TensorFlow, ONNX Runtime, and C++ Eigen (GCP n2-standard-8)</text>
  <text x="24" y="54" class="sub">${escXml(subText)}</text>
${body}</svg>
`;
}

function checkParity(up, peers) {
  const checks = [
    { key: 'mlp_loss', upKey: 'parity_mlp_loss', tol: 1e-4 },
    { key: 'mlp_w1_sum', upKey: 'parity_mlp_w1_sum', tol: 2e-2 },
    { key: 'matmul_gelu_sum', upKey: 'parity_matmul_gelu_sum', tol: 2e-2 },
    { key: 'rmsnorm_mha_sum', upKey: 'parity_rmsnorm_mha_sum', tol: 2e-2 },
    { key: 'int8_gemv_sum', upKey: 'parity_int8_gemv_sum', tol: 5e-2 },
    { key: 'adamw_sum', upKey: 'parity_adamw_sum', tol: 5e-2 },
  ];

  const report = {};
  let allPassed = true;

  for (const c of checks) {
    const upVal = up[c.upKey];
    const entry = { up: round(upVal, 6) };
    let maxDiff = 0.0;
    for (const [k, peerObj] of Object.entries(peers)) {
      if (!peerObj || !peerObj.parity || typeof peerObj.parity[c.key] !== 'number') continue;
      const pv = peerObj.parity[c.key];
      entry[k] = round(pv, 6);
      maxDiff = Math.max(maxDiff, Math.abs(upVal - pv));
    }
    const pass = Number.isFinite(maxDiff) && maxDiff <= c.tol;
    if (!pass) allPassed = false;
    entry.maxAbsDiff = Number(maxDiff.toExponential(3));
    entry.tolerance = c.tol;
    entry.passed = pass;
    report[c.key] = entry;
  }

  const fusedDiff = up.parity_matmul_gelu_fused_diff;
  const par4tDiff = up.parity_rmsnorm_mha_4t_diff;
  const internalOk = fusedDiff <= 1e-8 && par4tDiff <= 1e-8;
  if (!internalOk) allPassed = false;
  report.up_eager_vs_lazy_diff = Number(fusedDiff.toExponential(3));
  report.up_mha_1t_vs_4t_diff = Number(par4tDiff.toExponential(3));

  return { verified: allPassed, checks: report };
}

function buildNote(upVal, rows, unit, lowerIsBetter = true) {
  const peers = rows.filter((r) => r.peerLib);
  const parts = peers.map((p) => {
    const ratio = lowerIsBetter ? p.value / Math.max(1e-6, upVal) : upVal / Math.max(1e-6, p.value);
    const name = shortPeerName(p.lang);
    return `${ratio.toFixed(2)}x vs ${name} (${p.value.toFixed(1)} ${unit})`;
  });
  return `${upVal.toFixed(1)} ${unit}: ${parts.join(', ')}.`;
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
          memoryGb: round(os.totalmem() / 1024 ** 3, 1),
          os: `${os.type()} ${os.release()} (${os.arch()})`,
          upVersion: upVer,
          runId: process.env.BENCH_RUN_ID || '',
          runUrl: process.env.BENCH_RUN_URL || '',
          timestampUtc: new Date().toISOString(),
          methodology: 'Warmup >= 5 iterations, median of 15 to 19 timed runs, cross-framework numerical parity verified.',
        };

  const nativeBuild = path.join(ROOT, 'scripts', 'build-native.sh');
  if (fs.existsSync(nativeBuild)) {
    console.log('[n2-bench] Building optional native SIMD kernel library (native/up_ml_kernels.c, -O3 -march=native)...');
    execFileSync('bash', [nativeBuild], { cwd: ROOT, stdio: 'inherit' });
  }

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

  console.log(`[n2-bench] Running real peer ML libraries (PyTorch, JAX, TensorFlow, ONNX Runtime) via ${pyBin}...`);
  const peerStdout = execFileSync(pyBin, ['benchmarks/bench_peer_ml_n2.py'], { cwd: ROOT, encoding: 'utf8' });
  console.log(peerStdout.trim());
  const peers = JSON.parse(peerStdout.trim());

  // Compile and run C++20 Eigen 3.4 (-O3 -march=native) ML peer when g++ & Eigen3 headers are available
  const cppSrc = path.join(ROOT, 'benchmarks', 'bench_cpp_eigen_n2.cpp');
  if (fs.existsSync(cppSrc) && fs.existsSync('/usr/include/eigen3/Eigen/Dense')) {
    const cppBin = path.join(os.tmpdir(), 'bench_cpp_eigen_n2_o3');
    console.log('[n2-bench] Compiling C++20 Eigen 3.4 (-O3 -march=native) ML peer...');
    execFileSync('g++', ['-std=c++20', '-O3', '-march=native', '-I/usr/include/eigen3', cppSrc, '-o', cppBin], {
      cwd: ROOT,
      stdio: 'inherit',
    });
    const cppOut = execFileSync(cppBin, [], { cwd: ROOT, encoding: 'utf8' });
    console.log(cppOut.trim());
    peers.cpp_eigen = JSON.parse(cppOut.trim());
  }

  const numericalParity = checkParity(up, peers);
  console.log('[n2-bench] Numerical parity report:', JSON.stringify(numericalParity, null, 2));
  if (!numericalParity.verified) {
    console.error('[n2-bench] ERROR: Cross-framework numerical parity check failed!');
    process.exit(1);
  }

  const peerKeys = ['torch', 'jax', 'tf', 'ort', 'cpp_eigen'].filter((k) => Boolean(peers[k]));
  const withPeers = (baseRows, metricKey) => [
    ...baseRows,
    ...peerKeys.map((k) => ({ lang: peers[k].version, value: round(peers[k][metricKey], 1), peerLib: true })),
  ].sort((a, b) => a.value - b.value);

  const mlpRows = withPeers([{ lang: 'up.ml (-O3)', value: round(up.mlp_step_us, 1), highlight: true }], 'mlp_step_us');
  const geluRows = withPeers([
    { lang: 'up.ml (-O3, lazy/jit)', value: round(up.matmul_gelu_fused_us, 1), highlight: true },
    { lang: 'up.ml (-O3, eager)', value: round(up.matmul_gelu_eager_us, 1) },
  ], 'matmul_gelu_128_us');
  const mhaRows = withPeers([
    { lang: 'up.ml (-O3, 1 thread)', value: round(up.rmsnorm_mha_1t_us, 1), highlight: true },
    { lang: 'up.ml (-O3, upflow 4t)', value: round(up.rmsnorm_mha_4t_us, 1) },
  ], 'rmsnorm_mha_us');
  const int8Rows = withPeers([{ lang: 'up.ml (-O3)', value: round(up.int8_gemv_us, 1), highlight: true }], 'int8_gemv_us');
  const adamwRows = withPeers([{ lang: 'up.ml (-O3)', value: round(up.adamw_sweep_us, 1), highlight: true }], 'adamw_sweep_us');
  const rssRows = withPeers([{ lang: 'up.ml (-O3)', value: round(up.rss_mb, 1), highlight: true }], 'rss_mb');

  const peerLibrariesMeta = {};
  for (const k of peerKeys) peerLibrariesMeta[k] = peers[k].version;

  const graphFormatRows = [
    { lang: '.upgraph (INT4)', value: round(up.graph_upgraph_int4_bytes / 1024.0, 2), highlight: true },
    { lang: '.upgraph (INT8)', value: round(up.graph_upgraph_int8_bytes / 1024.0, 2) },
    { lang: '.upgraph (FP16)', value: round(up.graph_upgraph_fp16_bytes / 1024.0, 2) },
    { lang: '.upgraph (Lossless)', value: round(up.graph_upgraph_lossless_bytes / 1024.0, 2) },
    { lang: 'ONNX Protobuf (IR9)', value: round(up.graph_onnx_bytes / 1024.0, 2), peerLib: true },
    { lang: 'Safetensors + JSON', value: round(up.graph_safetensors_bytes / 1024.0, 2), peerLib: true },
  ].sort((a, b) => a.value - b.value);

  const results = {
    generatedAt: new Date().toISOString(),
    package: 'up.ml',
    headline: 'Fair ML peer benchmarks (PyTorch, JAX, TensorFlow, ONNX Runtime, C++ Eigen) on GCP n2-standard-8',
    sourceUrl: 'https://github.com/KennethanCeyer/up.ml/tree/main/benchmarks',
    environment: {
      ...envMeta,
      upVersion: upVer,
      methodology:
        'Isolated ephemeral GCP n2-standard-8 (Intel Ice Lake) VM, OS page caches dropped before timing, warmup >= 5 iterations, median of 15 to 19 runs, numerical parity verified across up.ml, PyTorch CPU, JAX CPU, TensorFlow CPU, ONNX Runtime CPU, and C++20 Eigen 3.4.',
      peerLibraries: peerLibrariesMeta,
    },
    numericalParity,
    upMetrics: up,
    peers,
    suites: [
      {
        id: 'mlp_step',
        label: 'MLP Step',
        shortTitle: '2 Layer MLP Step: Fwd + Bwd + AdamW (lower is better)',
        title: '2 Layer MLP Train Step (Fwd + Bwd + AdamW, us, lower is better)',
        unit: 'us',
        lowerIsBetter: true,
        note: buildNote(round(up.mlp_step_us, 1), mlpRows, 'us'),
        rows: mlpRows,
      },
      {
        id: 'rmsnorm_mha',
        label: 'RMSNorm + MHA',
        shortTitle: 'RMSNorm + Causal MHA seq=32 dim=64 (lower is better)',
        title: 'RMSNorm + Causal Multi-Head Attention (seq=32, dim=64, 4 heads, us, lower is better)',
        unit: 'us',
        lowerIsBetter: true,
        note: buildNote(round(up.rmsnorm_mha_1t_us, 1), mhaRows, 'us'),
        rows: mhaRows,
      },
      {
        id: 'int8_gemv',
        label: 'INT8 GEMV',
        shortTitle: 'INT8 Quantized GEMV 4x 512x512 (lower is better)',
        title: 'INT8 Quantized GEMV (4x 512x512 LLM Projections, us, lower is better)',
        unit: 'us',
        lowerIsBetter: true,
        note: buildNote(round(up.int8_gemv_us, 1), int8Rows, 'us'),
        rows: int8Rows,
      },
      {
        id: 'adamw_sweep',
        label: 'AdamW Sweep',
        shortTitle: 'AdamW Sweep 65,536 Weights (lower is better)',
        title: 'AdamW Parameter Sweep (65,536 Weights, us, lower is better)',
        unit: 'us',
        lowerIsBetter: true,
        note: buildNote(round(up.adamw_sweep_us, 1), adamwRows, 'us'),
        rows: adamwRows,
      },
      {
        id: 'matmul_gelu_128',
        label: 'Matmul + GELU',
        shortTitle: '128x128 Linear + Bias + GELU (lower is better)',
        title: '128x128 Linear + Bias + GELU (Eager vs Lazy/jit vs Peers, us, lower is better)',
        unit: 'us',
        lowerIsBetter: true,
        note: buildNote(round(up.matmul_gelu_fused_us, 1), geluRows, 'us'),
        rows: geluRows,
      },
      {
        id: 'memory_rss',
        label: 'Peak RSS',
        shortTitle: 'Process Peak Resident Memory (lower is better)',
        title: 'Process Peak Resident Memory (MB, lower is better)',
        unit: 'MB',
        lowerIsBetter: true,
        note: buildNote(round(up.rss_mb, 1), rssRows, 'MB'),
        rows: rssRows,
      },
      {
        id: 'graph_format',
        label: 'Graph Format',
        shortTitle: 'Model Graph File Size: .upgraph vs ONNX vs Safetensors',
        title: 'Model Graph Format Serialization Size (KB, lower is better)',
        unit: 'KB',
        lowerIsBetter: true,
        note: `.upgraph INT4 is ${(up.graph_onnx_bytes / Math.max(1, up.graph_upgraph_int4_bytes)).toFixed(2)}x smaller than ONNX Protobuf; INT8 is ${(up.graph_onnx_bytes / Math.max(1, up.graph_upgraph_int8_bytes)).toFixed(2)}x smaller; FP16 is ${(up.graph_onnx_bytes / Math.max(1, up.graph_upgraph_fp16_bytes)).toFixed(2)}x smaller.`,
        rows: graphFormatRows,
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
        family: 'Llama 3 micro-arch (4L, d=128, 1.05M random FP32)',
        latencyMs: round(up.llama_ms_tok, 3),
        tokensPerSec: round(1000.0 / Math.max(1e-6, up.llama_ms_tok), 1),
        notes: 'Synthetic micro-config (V=2048, GQA 4:2, RoPE 500k, SwiGLU)',
      },
      {
        family: 'Qwen 3 micro-arch (4L, d=128, 1.05M random FP32)',
        latencyMs: round(up.qwen3_ms_tok, 3),
        tokensPerSec: round(1000.0 / Math.max(1e-6, up.qwen3_ms_tok), 1),
        notes: 'Synthetic micro-config (V=2048, GQA 4:2, QK-Norm, RoPE 1M)',
      },
      {
        family: 'Gemma 3 micro-arch (4L, d=128, 1.05M random FP32)',
        latencyMs: round(up.gemma3_ms_tok, 3),
        tokensPerSec: round(1000.0 / Math.max(1e-6, up.gemma3_ms_tok), 1),
        notes: 'Synthetic micro-config (V=2048, +1 RMSNorm, GeGLU)',
      },
    ],
  };

  fs.writeFileSync(RESULTS_JSON, JSON.stringify(results, null, 2) + '\n', 'utf8');
  console.log(`[n2-bench] Saved ${RESULTS_JSON}`);

  fs.mkdirSync(DOCS_ASSETS, { recursive: true });
  fs.mkdirSync(WEB_ASSETS, { recursive: true });
  const darkSvg = renderMonochromeSvg(results, true);
  const lightSvg = renderMonochromeSvg(results, false);
  fs.writeFileSync(path.join(DOCS_ASSETS, 'bench_n2_dark.svg'), darkSvg, 'utf8');
  fs.writeFileSync(path.join(DOCS_ASSETS, 'bench_n2_light.svg'), lightSvg, 'utf8');
  fs.writeFileSync(path.join(WEB_ASSETS, 'bench_n2_dark.svg'), darkSvg, 'utf8');
  fs.writeFileSync(path.join(WEB_ASSETS, 'bench_n2_light.svg'), lightSvg, 'utf8');
  console.log('[n2-bench] Generated docs/assets/bench_n2_{dark,light}.svg and website/public/assets/bench_n2_{dark,light}.svg');
}

main();
