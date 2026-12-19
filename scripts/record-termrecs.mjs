#!/usr/bin/env node
// Records live PTY termrec SVG animations (uplight-dark + uplight-light) for up.ml examples and hero demo.
// Usage:
//   node scripts/record-termrecs.mjs                      # record all CLI example targets
//   node scripts/record-termrecs.mjs 03_llm_architectures # record specific target(s)
//   node scripts/record-termrecs.mjs --hero               # record genuine hero demo (docs/assets/demo_*.svg + demoCast.upx)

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
  { id: "03_llm_architectures", title: "up.ml — Micro-LLM Decode (0.5M Random Init)", cols: 98, rows: 11 },
  { id: "04_lora_and_rl", title: "up.ml — LoRA Merge, Alignment & CartPole", cols: 92, rows: 11 },
  { id: "05_classical_ml", title: "up.ml — StandardScaler, PCA, KMeans & KNN", cols: 88, rows: 10 },
  { id: "06_edge_serving", title: "up.ml — INT8/INT4 Quantization & OpenAI SSE", cols: 98, rows: 11 },
  { id: "08_training_viz_and_progress", title: "up.ml — Training ProgressBar & ASCII Chart", cols: 106, rows: 22, outBase: "termrec_progress" },
  { id: "10_distributed_parallelism", title: "up.ml — In-Process TP/FSDP & 7B Memory", cols: 96, rows: 11, outBase: "termrec_distributed" },
  { id: "12_checkpointing_and_resume", title: "up.ml — Atomic Checkpoint & Exact Resume", cols: 96, rows: 12 },
  { id: "13_inference_and_graph_export", title: "up.ml — .upgraph Fusion, Compression & ONNX", cols: 104, rows: 15 },
  { id: "14_experiment_tracking_and_report", title: "up.ml — Real MLP Tracking, Artifacts & Report", cols: 104, rows: 12 },
];

const cliArgs = process.argv.slice(2);
const recordHero = cliArgs.includes("--hero");
const filterIds = cliArgs.filter((a) => !a.startsWith("--"));

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "upml-termrec-"));

try {
  if (recordHero) {
    const scriptPath = path.join(tmpDir, "hero.sh");
    const castPath = path.join(rootDir, "website", "public", "demos", "ml-quickstart.cast");
    const darkSvg = path.join(rootDir, "docs", "assets", "demo_dark.svg");
    const lightSvg = path.join(rootDir, "docs", "assets", "demo_light.svg");
    const castUpx = path.join(rootDir, "website", "src", "data", "demoCast.upx");

    fs.writeFileSync(
      scriptPath,
      [
        "up run -O3 examples/01_autograd_mlp/main.up",
        "up run -O3 examples/13_inference_and_graph_export/main.up",
      ].join("\n") + "\n",
      "utf8"
    );

    console.log("[record-termrecs] Recording genuine hero demo (01_autograd_mlp + 13_inference_and_graph_export)...");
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
        "40",
        "--step-pause",
        "1400",
        "--max-idle",
        "0.35",
        "--cols",
        "96",
        "--rows",
        "20",
        "--theme",
        "uplight-dark",
        "--title",
        "up.ml",
        "--save-cast",
        castPath,
        "-q",
      ],
      { cwd: rootDir, env: { ...process.env, UP_ML_OFFLINE_DEMO: "1" }, stdio: "inherit", timeout: 240000 }
    );
    if (rec.status !== 0) throw new Error(`hero termrec record failed (exit ${rec.status})`);

    const ren = spawnSync(
      "termrec",
      ["render", castPath, lightSvg, "--theme", "uplight-light", "--title", "up.ml"],
      { cwd: rootDir, stdio: "inherit", timeout: 60000 }
    );
    if (ren.status !== 0) throw new Error(`hero termrec render light failed (exit ${ren.status})`);

    const rawLines = fs.readFileSync(castPath, "utf8").split("\n");
    const hdr = JSON.parse(rawLines[0]);
    hdr.theme = {
      name: "uplight-dark",
      bg: "#0A0C10",
      fg: "#F2F5FA",
      cursor: "#6EB8FF",
      border: "#1C2028",
      chromeBg: "#101217",
      muted: "#7A8496",
      palette: "#1A1E26:#F7969B:#A6E89F:#F7DA8C:#6EB8FF:#F7A6BE:#7FE5F2:#E2E8F2:#768092:#FBB5B9:#C2F2BC:#FCE8AD:#99CEFF:#FBC4D4:#A8F0F8:#F7FAFE",
      fontFamily: "Roboto Mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
      fontSize: 14,
    };
    rawLines[0] = JSON.stringify(hdr);
    const castContent = rawLines.join("\n");
    fs.writeFileSync(castPath, castContent, "utf8");
    fs.writeFileSync(
      castUpx,
      "// Auto-generated from genuine termrec PTY capture in website/public/demos/ml-quickstart.cast\n" +
        `export const ML_DEMO_CAST = ${JSON.stringify(castContent)}\n`,
      "utf8"
    );
    console.log("[record-termrecs] Updated docs/assets/demo_{dark,light}.svg + ml-quickstart.cast + demoCast.upx.");
  }

  const chosen =
    filterIds.length > 0
      ? TARGETS.filter((t) => filterIds.includes(t.id))
      : recordHero
        ? []
        : TARGETS;

  for (const t of chosen) {
    const exDir = path.join(rootDir, "examples", t.id);
    const outBase = t.outBase || "termrec";
    const scriptPath = path.join(tmpDir, `${t.id}.sh`);
    const castPath = path.join(tmpDir, `${t.id}.cast`);
    const darkSvg = path.join(exDir, `${outBase}_dark.svg`);
    const lightSvg = path.join(exDir, `${outBase}_light.svg`);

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
        "uplight-dark",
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
        timeout: 240000,
      }
    );
    if (rec.status !== 0) {
      throw new Error(`termrec record failed for ${t.id} (exit ${rec.status})`);
    }

    const ren = spawnSync(
      "termrec",
      ["render", castPath, lightSvg, "--theme", "uplight-light", "--title", t.title],
      { cwd: rootDir, stdio: "inherit", timeout: 60000 }
    );
    if (ren.status !== 0) {
      throw new Error(`termrec render failed for ${t.id} (exit ${ren.status})`);
    }
  }
  console.log(`[record-termrecs] Done: recorded ${chosen.length * 2} example SVGs.`);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
