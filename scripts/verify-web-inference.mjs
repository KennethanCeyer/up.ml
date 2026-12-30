#!/usr/bin/env node
// Cross-runtime parity verifier: runs ALL 17 up.ml model families from the EXACT SAME
// src/web_demos.up code in BOTH native `up` (LLVM, Windows/macOS/Linux) and `uptrans`-transpiled
// ES2022 JS, asserting identical numerical inference results across every single model!

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const isWin = process.platform === "win32";

function resolveBin(name, envKey) {
  const exe = isWin && !name.endsWith(".exe") ? `${name}.exe` : name;
  const candidates = [
    process.env[envKey],
    isWin && process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, "up", "bin", exe) : null,
    path.join(os.homedir(), ".local", "bin", exe),
    path.join(rootDir, "website", ".cache", exe),
    isWin ? null : `/usr/local/bin/${exe}`,
    exe,
  ].filter(Boolean);
  for (const c of candidates) {
    if (c === exe) return c;
    try {
      if (fs.existsSync(c)) return c;
    } catch {}
  }
  return exe;
}

const upBin = resolveBin("up", "UP_BIN");
const uptransBin = resolveBin("uptrans", "UPTRANS_BIN");
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "upml_web_parity_"));

try {
  const jsOutDir = path.join(tmpDir, "js");
  fs.mkdirSync(jsOutDir, { recursive: true });
  execFileSync(uptransBin, ["emit-js", path.join(rootDir, "src"), "-o", jsOutDir], {
    stdio: "inherit",
  });
  fs.writeFileSync(path.join(jsOutDir, "package.json"), JSON.stringify({ type: "module" }) + "\n");

  const nativeDriver = path.join(tmpDir, "parity_native.up");
  fs.writeFileSync(
    nativeDriver,
    `import mlNativeBackend, mlAccelBackend, mlAccelName from native_backend
import deviceAuto from device
import webDemoLinearRegression, webDemoLinearRegressionCustom, webDemoLogisticRegression, webDemoLogisticRegressionCustom, webDemoKMeans, webDemoKMeansCustom, webDemoPca, webDemoKnn, webDemoKnnDetailed, webDemoMlpXor, webDemoMlpSine, webDemoSequentialInfer, webDemoSequentialInferLive, webDemoCnnPreset, webDemoSimpleCnn, webDemoSequenceModels, webDemoSequenceModelsTraj, webDemoTransformerAttention, webDemoLlmGenerate, webDemoPeftAdapters, webDemoPeftAdaptersLive, webDemoRlGridWorld, webDemoRlControl, webDemoRlControlLive, webDemoQuantServing, webDemoQuantServingLive, webDemoUpGraphRuntime from web_demos

func emitRow(name: str, vals: List<float>) -> nil {
    sb = StrBuf()
    sb.append(name)
    sb.append("=")
    for i in range(len(vals)) {
        if i > 0 { sb.append(",") }
        sb.append(formatFloat(vals[i], 8))
    }
    print(sb.str())
}

func main() {
    print("__META_BACKEND__=" + mlNativeBackend())
    print("__META_ACCEL__=" + mlAccelBackend() + " (" + mlAccelName() + ")")
    print("__META_DEVICE__=" + deviceAuto().toStr())
    emitRow("linear_regression", webDemoLinearRegression(6.0, 0.0, 300))
    emitRow("logistic_regression", webDemoLogisticRegression(1.2, 1.0, 200))
    emitRow("kmeans", webDemoKMeans(4, 30, 1.3, 1.1))
    emitRow("pca", webDemoPca(1.5, 2.9, 0.8, -1.5))
    emitRow("knn", webDemoKnn(3, 0.1, 1.2))
    emitRow("mlp_xor", webDemoMlpXor(60, 0.06, -0.8, 0.8))
    emitRow("mlp_sine", webDemoMlpSine(60, 0.05, 0.5))
    emitRow("sequential_infer", webDemoSequentialInfer(0.4, -0.3, 0.7, -0.2))
    emitRow("simple_cnn_cross", webDemoSimpleCnn(webDemoCnnPreset(2)))
    emitRow("sequence_rnn_lstm_gru", webDemoSequenceModels(0.2, 0.6, -0.3, 0.8))
    emitRow("transformer_mha", webDemoTransformerAttention(4, 1, 0.5))
    emitRow("llm_llama", webDemoLlmGenerate(0, [0, 1, 2], 4, 0.7, 6, 0.9, 42))
    emitRow("llm_qwen3", webDemoLlmGenerate(1, [0, 1, 2], 4, 0.7, 6, 0.9, 42))
    emitRow("llm_gemma3", webDemoLlmGenerate(2, [0, 1, 2], 4, 0.7, 6, 0.9, 42))
    emitRow("peft_adapters", webDemoPeftAdapters(2, 4.0, 0.5, -0.3, 0.8, -0.2))
    emitRow("rl_gridworld_q", webDemoRlGridWorld(0, 80))
    emitRow("rl_gridworld_sarsa", webDemoRlGridWorld(1, 80))
    emitRow("rl_cartpole_dqn", webDemoRlControl(0, 10))
    emitRow("rl_pendulum_sac", webDemoRlControl(1, 10))
    emitRow("rl_bandit", webDemoRlControl(2, 10))
    emitRow("quant_serving", webDemoQuantServing(0.5, -0.4, 0.8, -0.2))
    emitRow("upgraph_onnx_lazy", webDemoUpGraphRuntime(0.5, -0.2, 0.9, -0.4, 0))
    emitRow("linear_custom", webDemoLinearRegressionCustom([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0], 4.0, 0.0, 200))
    emitRow("logistic_custom", webDemoLogisticRegressionCustom([-1.0, -1.0, 1.0, 1.0, -0.8, -0.5, 0.9, 0.7], [0, 1, 0, 1], 0.5, 0.5, 120))
    emitRow("kmeans_custom", webDemoKMeansCustom([-1.0, -1.0, -1.2, -0.8, 1.0, 1.0, 1.2, 0.8], 2, 20, 0.9, 0.9))
    emitRow("knn_detailed", webDemoKnnDetailed(3, 0.1, 1.2))
    emitRow("sequential_live", webDemoSequentialInferLive(0.4, -0.3, 0.7, -0.2, 0.4, 29))
    emitRow("sequence_traj", webDemoSequenceModelsTraj(0.2, 0.6, -0.3, 0.8))
    emitRow("peft_live", webDemoPeftAdaptersLive(2, 4.0, 6, 1.0, 0.5))
    emitRow("rl_ppo_live", webDemoRlControlLive(1, 4, 10))
    emitRow("quant_live", webDemoQuantServingLive(16, 0.5, -0.4, 0.8, -0.2))
}
`
  );

  const nativeOut = execFileSync(upBin, ["run", nativeDriver], {
    cwd: rootDir,
    env: { ...process.env, UP_PATH: path.join(rootDir, "src") },
    encoding: "utf8",
  });

  let nativeBackend = "unknown";
  let nativeAccel = "unknown";
  let nativeDevice = "unknown";
  const nativeMap = new Map();
  for (const line of nativeOut.trim().split(/\r?\n/)) {
    if (line.startsWith("__META_BACKEND__=")) {
      nativeBackend = line.slice("__META_BACKEND__=".length).trim();
      continue;
    }
    if (line.startsWith("__META_ACCEL__=")) {
      nativeAccel = line.slice("__META_ACCEL__=".length).trim();
      continue;
    }
    if (line.startsWith("__META_DEVICE__=")) {
      nativeDevice = line.slice("__META_DEVICE__=".length).trim();
      continue;
    }
    const eq = line.indexOf("=");
    if (eq > 0) {
      nativeMap.set(
        line.slice(0, eq),
        line.slice(eq + 1).split(",").map(Number)
      );
    }
  }

  // In Node.js, uptrans os.platform() reports the host OS ('linux'/'macos'/'windows'),
  // while browsers (where process is undefined) report 'web'. Force web mode here to
  // exercise the browser deviceAuto() placement path inside Node parity verification.
  const prevForceWeb = process.env.UP_ML_FORCE_WEB;
  let webDevStr = "";
  try {
    process.env.UP_ML_FORCE_WEB = "1";
    const devMod = await import(pathToFileURL(path.join(jsOutDir, "device.js")).href);
    webDevStr = devMod.deviceAuto().toStr();
  } finally {
    if (prevForceWeb === undefined) delete process.env.UP_ML_FORCE_WEB;
    else process.env.UP_ML_FORCE_WEB = prevForceWeb;
  }
  if (webDevStr !== "web:0") {
    throw new Error(`Expected web deviceAuto().toStr() == "web:0", got "${webDevStr}"`);
  }
  console.log(`Host=${process.platform}/${process.arch} nativeBackend=${nativeBackend} accel=${nativeAccel} nativeDevice=${nativeDevice} webDevice=${webDevStr}`);

  const wd = await import(pathToFileURL(path.join(jsOutDir, "web_demos.js")).href);
  const jsResults = {
    linear_regression: wd.webDemoLinearRegression(6.0, 0.0, 300),
    logistic_regression: wd.webDemoLogisticRegression(1.2, 1.0, 200),
    kmeans: wd.webDemoKMeans(4, 30, 1.3, 1.1),
    pca: wd.webDemoPca(1.5, 2.9, 0.8, -1.5),
    knn: wd.webDemoKnn(3, 0.1, 1.2),
    mlp_xor: wd.webDemoMlpXor(60, 0.06, -0.8, 0.8),
    mlp_sine: wd.webDemoMlpSine(60, 0.05, 0.5),
    sequential_infer: wd.webDemoSequentialInfer(0.4, -0.3, 0.7, -0.2),
    simple_cnn_cross: wd.webDemoSimpleCnn(wd.webDemoCnnPreset(2)),
    sequence_rnn_lstm_gru: wd.webDemoSequenceModels(0.2, 0.6, -0.3, 0.8),
    transformer_mha: wd.webDemoTransformerAttention(4, 1, 0.5),
    llm_llama: wd.webDemoLlmGenerate(0, [0, 1, 2], 4, 0.7, 6, 0.9, 42),
    llm_qwen3: wd.webDemoLlmGenerate(1, [0, 1, 2], 4, 0.7, 6, 0.9, 42),
    llm_gemma3: wd.webDemoLlmGenerate(2, [0, 1, 2], 4, 0.7, 6, 0.9, 42),
    peft_adapters: wd.webDemoPeftAdapters(2, 4.0, 0.5, -0.3, 0.8, -0.2),
    rl_gridworld_q: wd.webDemoRlGridWorld(0, 80),
    rl_gridworld_sarsa: wd.webDemoRlGridWorld(1, 80),
    rl_cartpole_dqn: wd.webDemoRlControl(0, 10),
    rl_pendulum_sac: wd.webDemoRlControl(1, 10),
    rl_bandit: wd.webDemoRlControl(2, 10),
    quant_serving: wd.webDemoQuantServing(0.5, -0.4, 0.8, -0.2),
    upgraph_onnx_lazy: wd.webDemoUpGraphRuntime(0.5, -0.2, 0.9, -0.4, 0),
    linear_custom: wd.webDemoLinearRegressionCustom([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0], 4.0, 0.0, 200),
    logistic_custom: wd.webDemoLogisticRegressionCustom([-1.0, -1.0, 1.0, 1.0, -0.8, -0.5, 0.9, 0.7], [0, 1, 0, 1], 0.5, 0.5, 120),
    kmeans_custom: wd.webDemoKMeansCustom([-1.0, -1.0, -1.2, -0.8, 1.0, 1.0, 1.2, 0.8], 2, 20, 0.9, 0.9),
    knn_detailed: wd.webDemoKnnDetailed(3, 0.1, 1.2),
    sequential_live: wd.webDemoSequentialInferLive(0.4, -0.3, 0.7, -0.2, 0.4, 29),
    sequence_traj: wd.webDemoSequenceModelsTraj(0.2, 0.6, -0.3, 0.8),
    peft_live: wd.webDemoPeftAdaptersLive(2, 4.0, 6, 1.0, 0.5),
    rl_ppo_live: wd.webDemoRlControlLive(1, 4, 10),
    quant_live: wd.webDemoQuantServingLive(16, 0.5, -0.4, 0.8, -0.2),
  };

  let failures = 0;
  let globalMaxDiff = 0;
  for (const [name, jsVals] of Object.entries(jsResults)) {
    const natVals = nativeMap.get(name);
    if (!natVals || natVals.length !== jsVals.length) {
      console.error(`FAIL ${name}: length mismatch native=${natVals?.length} js=${jsVals.length}`);
      failures++;
      continue;
    }
    let maxDiff = 0;
    let worstIdx = -1;
    for (let i = 0; i < jsVals.length; i++) {
      const d = Math.abs(natVals[i] - jsVals[i]);
      if (Number.isNaN(d) || d > maxDiff) {
        maxDiff = d;
        worstIdx = i;
      }
    }
    if (maxDiff > globalMaxDiff) globalMaxDiff = maxDiff;
    const tol = 1e-4;
    if (Number.isNaN(maxDiff) || maxDiff > tol) {
      console.error(
        `FAIL ${name}: maxDiff=${maxDiff} at idx=${worstIdx} (native=${natVals[worstIdx]} vs js=${jsVals[worstIdx]})`
      );
      failures++;
    } else {
      console.log(`PASS ${name.padEnd(24)} (${jsVals.length} vals, maxAbsDiff=${maxDiff.toExponential(2)})`);
    }
  }

  if (failures > 0) {
    console.error(`\nCross-runtime parity FAILED (${failures} mismatch(es))`);
    process.exit(1);
  }
  console.log(`\nALL ${Object.keys(jsResults).length} MODELS VERIFIED IDENTICAL (${process.platform}/${process.arch} ${nativeBackend} vs uptrans ES2022 JS, maxAbsDiff=${globalMaxDiff.toExponential(2)})!`);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
