#!/usr/bin/env node
// Records live PTY termrec SVG animations (minimal-dark + minimal-light) for up.ml examples.
// Usage: node scripts/record-termrecs.mjs

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");

const TARGETS = [
  { id: "01_autograd_mlp", title: "up.ml — Autograd MLP & Inference", cols: 88, rows: 12 },
  { id: "02_cnn_and_rnn", title: "up.ml — CNN, LSTM, GRU & Transformer", cols: 92, rows: 11 },
  { id: "03_llm_architectures", title: "up.ml — Llama 3, Qwen 3 & Gemma 3 Decode", cols: 92, rows: 11 },
  { id: "04_lora_and_rl", title: "up.ml — LoRA Merge, Alignment & CartPole", cols: 92, rows: 11 },
  { id: "05_classical_ml", title: "up.ml — StandardScaler, PCA, KMeans & KNN", cols: 88, rows: 10 },
  { id: "06_edge_serving", title: "up.ml — INT8/INT4 Quantization & OpenAI SSE", cols: 98, rows: 11 },
  { id: "12_checkpointing_and_resume", title: "up.ml — Atomic Checkpoint & Exact Resume", cols: 96, rows: 12 },
  { id: "13_inference_and_graph_export", title: "up.ml — .upgraph Fusion, Compression & ONNX", cols: 104, rows: 15 },
  { id: "14_experiment_tracking_and_report", title: "up.ml — Tracking, Artifacts & Web Report", cols: 96, rows: 11 },
];

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "upml-termrec-"));

try {
  for (const t of TARGETS) {
    const exDir = path.join(rootDir, "examples", t.id);
    const scriptPath = path.join(tmpDir, `${t.id}.sh`);
    const castPath = path.join(tmpDir, `${t.id}.cast`);
    const darkSvg = path.join(exDir, "termrec_dark.svg");
    const lightSvg = path.join(exDir, "termrec_light.svg");

    fs.writeFileSync(scriptPath, `up run -O3 examples/${t.id}/main.up\n`, "utf8");

    console.log(`[record-termrecs] Recording ${t.id} (${t.cols}x${t.rows})...`);
    const rec = spawnSync(
      "termrec",
      [
        "record",
        darkSvg,
        "--script",
        scriptPath,
        "--prompt",
        "$ ",
        "--typing-speed",
        "38",
        "--step-pause",
        "1800",
        "--max-idle",
        "0.4",
        "--cols",
        String(t.cols),
        "--rows",
        String(t.rows),
        "--theme",
        "minimal-dark",
        "--title",
        t.title,
        "--save-cast",
        castPath,
        "-q",
      ],
      {
        cwd: rootDir,
        env: { ...process.env, UP_ML_OFFLINE_DEMO: "1" },
        stdio: "inherit",
        timeout: 120000,
      }
    );
    if (rec.status !== 0) {
      throw new Error(`termrec record failed for ${t.id} (exit ${rec.status})`);
    }

    const ren = spawnSync(
      "termrec",
      [
        "render",
        castPath,
        lightSvg,
        "--theme",
        "minimal-light",
        "--title",
        t.title,
      ],
      {
        cwd: rootDir,
        stdio: "inherit",
        timeout: 60000,
      }
    );
    if (ren.status !== 0) {
      throw new Error(`termrec render failed for ${t.id} (exit ${ren.status})`);
    }
  }
  console.log(`[record-termrecs] Done: recorded ${TARGETS.length * 2} SVGs.`);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
