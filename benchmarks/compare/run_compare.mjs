#!/usr/bin/env node
// Cross-language benchmark runner for up.ml vs C++20, Rust, Go, and Java 21
// Compiles every language with full production optimizations, verifies deterministic FP64 checksums (< 1e-5),
// and records median, p95, throughput, and speedup ratios into benchmarks/compare/results.json.

import { execFileSync, execSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const compareDir = path.dirname(new URL(import.meta.url).pathname);
const repoRoot = path.resolve(compareDir, "../..");
const home = os.homedir();
const buildDir = "/tmp/upml-compare-bin";
fs.mkdirSync(buildDir, { recursive: true });

function firstLine(cmd) {
  try {
    return execSync(cmd, { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim().split("\n")[0];
  } catch {
    return "unknown";
  }
}

const rustcBin = fs.existsSync(path.join(home, ".cargo/bin/rustc")) ? path.join(home, ".cargo/bin/rustc") : "rustc";
const goBin = fs.existsSync(path.join(home, ".local/opt/go/bin/go")) ? path.join(home, ".local/opt/go/bin/go") : "go";
const javacBin = fs.existsSync(path.join(home, ".local/opt/jdk/bin/javac")) ? path.join(home, ".local/opt/jdk/bin/javac") : "javac";
const javaBin = fs.existsSync(path.join(home, ".local/opt/jdk/bin/java")) ? path.join(home, ".local/opt/jdk/bin/java") : "java";

function parseOutput(text) {
  const out = {};
  for (const line of text.trim().split("\n")) {
    const parts = line.trim().split(",");
    if (parts.length === 4) {
      out[parts[0]] = {
        medianUs: parseFloat(parts[1]),
        p95Us: parseFloat(parts[2]),
        checksum: parseFloat(parts[3]),
      };
    }
  }
  return out;
}

console.log("[compare] compiling up.ml (up build -O3)...");
const upBin = path.join(buildDir, "bench_up");
const tmpUpSrc = path.join(repoRoot, "benchmarks", ".tmp_bench_compare_up.up");
fs.copyFileSync(path.join(compareDir, "bench_up.up"), tmpUpSrc);
try {
  execFileSync("up", ["build", "-O3", "--no-cache", "-o", upBin, "benchmarks/.tmp_bench_compare_up.up"], {
    cwd: repoRoot,
    stdio: "inherit",
  });
} finally {
  fs.rmSync(tmpUpSrc, { force: true });
}

console.log("[compare] compiling C++20 (zig c++ -O3 -march=native -std=c++20)...");
const cppBin = path.join(buildDir, "bench_cpp");
execFileSync("zig", ["c++", "-O3", "-march=native", "-std=c++20", path.join(compareDir, "bench_cpp.cpp"), "-o", cppBin], {
  stdio: "inherit",
});

console.log("[compare] compiling Rust (rustc -C opt-level=3 -C target-cpu=native)...");
const rustBin = path.join(buildDir, "bench_rust");
execFileSync(rustcBin, ["-C", "opt-level=3", "-C", "target-cpu=native", path.join(compareDir, "bench_rust.rs"), "-o", rustBin], {
  stdio: "inherit",
});

console.log("[compare] compiling Go (go build)...");
const goOut = path.join(buildDir, "bench_go");
execFileSync(goBin, ["build", "-o", goOut, path.join(compareDir, "bench_go.go")], {
  cwd: compareDir,
  stdio: "inherit",
});

console.log("[compare] compiling Java 21 (javac)...");
execFileSync(javacBin, ["-d", buildDir, path.join(compareDir, "BenchJava.java")], {
  stdio: "inherit",
});

const runners = [
  { id: "up", label: "up.ml", compiler: firstLine("up version"), flags: "up build -O3 (libLLVM 18)", run: () => execFileSync(upBin, [], { encoding: "utf8" }) },
  { id: "cpp", label: "C++20", compiler: firstLine("zig c++ --version"), flags: "zig c++ -O3 -march=native -std=c++20", run: () => execFileSync(cppBin, [], { encoding: "utf8" }) },
  { id: "rust", label: "Rust", compiler: firstLine(`${rustcBin} --version`), flags: "rustc -C opt-level=3 -C target-cpu=native", run: () => execFileSync(rustBin, [], { encoding: "utf8" }) },
  { id: "go", label: "Go", compiler: firstLine(`${goBin} version`), flags: "go build", run: () => execFileSync(goOut, [], { encoding: "utf8" }) },
  { id: "java", label: "Java 21", compiler: firstLine(`${javacBin} -version 2>&1`), flags: "OpenJDK 21 Hotspot JIT", run: () => execFileSync(javaBin, ["-cp", buildDir, "BenchJava"], { encoding: "utf8" }) },
];

const resultsByLang = {};
for (const r of runners) {
  console.log(`[compare] running ${r.label}...`);
  const raw = r.run();
  resultsByLang[r.id] = parseOutput(raw);
}

const kernels = [
  { id: "mlp_step", name: "2-Layer MLP Train Step (Fwd + Bwd + AdamW)", unit: "us", spec: "Batch 16, 64->128->64, ReLU, MSE, AdamW" },
  { id: "rmsnorm_attn", name: "RMSNorm + Causal Multi-Head Attention", unit: "us", spec: "Seq 32, Dim 64, 4 Heads, Causal Mask" },
  { id: "int8_gemv", name: "INT8 Quantized GEMV (4x LLM Projections)", unit: "us", spec: "4x 512x512 per-channel symmetric INT8" },
  { id: "adamw_sweep", name: "AdamW Parameter Update Sweep", unit: "us", spec: "65,536 FP64 parameters, decoupled weight decay" },
];

// Verify deterministic checksums across all 5 languages within 1e-5
let allChecksumsOk = true;
const summary = [];
for (const k of kernels) {
  const ref = resultsByLang.up[k.id].checksum;
  const row = { id: k.id, name: k.name, spec: k.spec, checksumRef: ref, checksumMaxDiff: 0, timings: {} };
  for (const r of runners) {
    const m = resultsByLang[r.id][k.id];
    const diff = Math.abs(m.checksum - ref);
    if (diff > row.checksumMaxDiff) row.checksumMaxDiff = diff;
    if (diff > 1e-5) {
      console.error(`[CHECKSUM MISMATCH] ${k.id} ${r.id}: ${m.checksum} vs up ${ref} (diff=${diff})`);
      allChecksumsOk = false;
    }
    row.timings[r.id] = {
      medianUs: Number(m.medianUs.toFixed(2)),
      p95Us: Number(m.p95Us.toFixed(2)),
      opsPerSec: Number((1e6 / m.medianUs).toFixed(1)),
      checksum: Number(m.checksum.toFixed(8)),
      speedupOfUp: Number((m.medianUs / resultsByLang.up[k.id].medianUs).toFixed(2)),
    };
  }
  summary.push(row);
}

console.log("\n=== Cross-Language Benchmark Summary (Median us, lower is faster) ===");
for (const row of summary) {
  console.log(`\n${row.name} (checksum=${row.checksumRef.toFixed(6)}, maxDiff=${row.checksumMaxDiff.toExponential(2)}):`);
  for (const r of runners) {
    const t = row.timings[r.id];
    console.log(`  ${r.label.padEnd(8)} median=${String(t.medianUs).padStart(9)} us  p95=${String(t.p95Us).padStart(9)} us  (${t.opsPerSec} ops/s)  up vs ${r.label}: ${t.speedupOfUp}x`);
  }
}

if (!allChecksumsOk) {
  process.exit(1);
}

const payload = {
  generatedAt: new Date().toISOString(),
  environment: {
    cpu: os.cpus()[0]?.model || "unknown",
    cores: os.cpus().length,
    os: `${os.platform()} ${os.arch()}`,
    compilers: Object.fromEntries(runners.map((r) => [r.id, { label: r.label, compiler: r.compiler, flags: r.flags }])),
  },
  kernels: summary,
};

fs.writeFileSync(path.join(compareDir, "results.json"), JSON.stringify(payload, null, 2) + "\n", "utf8");
console.log("\n[compare] saved benchmarks/compare/results.json");
