#!/usr/bin/env node
/**
 * Builds website/src/data/docs.upx from modular single-concept chapters in scripts/docs-v2/*.mjs,
 * executing EVERY `codeLang: "up"` snippet with real `up run` to verify compilation/execution
 * and capture authentic, real execution outputs (`output`) directly into docs.upx.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";

import { GROUP_1_CHAPTERS } from "./docs-v2/01-getting-started.mjs";
import { GROUP_2_CHAPTERS } from "./docs-v2/02-tensors-autograd.mjs";
import { GROUP_3_CHAPTERS } from "./docs-v2/03-neural-networks.mjs";
import { GROUP_4_CHAPTERS } from "./docs-v2/04-training-transforms.mjs";
import { GROUP_5_CHAPTERS } from "./docs-v2/05-persistence-ecosystem.mjs";
import { GROUP_6_CHAPTERS } from "./docs-v2/06-scale-edge.mjs";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PUBLIC_DIR = path.join(ROOT, "website/public");
const OUT_FILE = path.join(ROOT, "website/src/data/docs.upx");

const DOC_GROUPS = [
  "Getting Started",
  "Tensors & Autograd",
  "Neural Networks & Architectures",
  "Training, Transforms & Data",
  "Persistence, Tracking & Ecosystem",
  "Scale, Hardware & Edge Deployment",
];

const DOC_SLUG_ALIASES = {
  "install": "installation",
  "autograd-mechanics": "autograd-engine",
  "neural-networks": "core-layers",
  "llm-inference": "llm-architectures",
  "lora-finetuning": "peft-lora-qlora",
  "functional-and-fusion": "functional-transforms",
  "model-graph-and-onnx": "upgraph-and-onnx",
  "checkpointing-and-inference": "checkpointing-and-serialization",
  "experiment-tracking-and-artifacts": "experiment-tracking",
  "distributed-backends": "distributed-training",
  "visualization-progress": "visualization-and-progress",
};

const ALL_CHAPTERS = [
  ...GROUP_1_CHAPTERS,
  ...GROUP_2_CHAPTERS,
  ...GROUP_3_CHAPTERS,
  ...GROUP_4_CHAPTERS,
  ...GROUP_5_CHAPTERS,
  ...GROUP_6_CHAPTERS,
];

// 1. Structural & asset validation
const slugSet = new Set();
for (const ch of ALL_CHAPTERS) {
  if (slugSet.has(ch.slug)) throw new Error(`Duplicate doc slug: ${ch.slug}`);
  slugSet.add(ch.slug);
  if (!DOC_GROUPS.includes(ch.group)) {
    throw new Error(`Unknown group "${ch.group}" on chapter ${ch.slug}`);
  }
}

for (const [alias, target] of Object.entries(DOC_SLUG_ALIASES)) {
  if (!slugSet.has(target)) {
    throw new Error(`Alias "${alias}" points to unknown slug "${target}"`);
  }
}

const upTasks = [];
const namedEnt = /(?:&(?:amp|lt|gt|quot|apos|nbsp|mdash|ndash|middot|copy|rarr|larr|times|bull|hellip);)/;

for (const ch of ALL_CHAPTERS) {
  if (!Array.isArray(ch.related) || ch.related.length < 2 || ch.related.length > 4) {
    throw new Error(`Chapter "${ch.slug}" must have 2..4 related docs (found ${ch.related?.length || 0})`);
  }
  for (const rel of ch.related) {
    if (!slugSet.has(rel.slug)) {
      throw new Error(`Chapter "${ch.slug}" related doc "${rel.slug}" does not exist`);
    }
    if (rel.slug === ch.slug) {
      throw new Error(`Chapter "${ch.slug}" cannot link to itself in related`);
    }
  }
  for (const sec of ch.sections) {
    if (sec.demo) {
      for (const variant of ["light", "dark"]) {
        const assetPath = path.join(PUBLIC_DIR, sec.demo[variant].replace(/^\/+/, ""));
        if (!fs.existsSync(assetPath)) {
          throw new Error(`Missing demo asset ${sec.demo[variant]} referenced by ${ch.slug}#${sec.id}`);
        }
      }
    }
    if (sec.code && sec.codeLang === "up") {
      upTasks.push({ ch, sec });
    }
  }
  const serialized = JSON.stringify(ch);
  const badEnt = serialized.match(namedEnt);
  if (badEnt) {
    throw new Error(`Raw HTML entity "${badEnt[0]}" found in chapter "${ch.slug}"`);
  }
}

console.log(`[docs-v2] Validated ${ALL_CHAPTERS.length} chapters across ${DOC_GROUPS.length} groups; executing ${upTasks.length} up snippets...`);

// 2. Execute every `up` snippet via real `up run` to capture verified stdout
const TMP_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "upml-docs-v2-"));
let passed = 0;
let failed = 0;

function runSnippet(idx) {
  return new Promise((resolve) => {
    const { ch, sec } = upTasks[idx];
    const rewritten = sec.code
      .trim()
      .replace(/^import\s+up\.ml\.hub\.huggingface\b/gm, "import src.hub.huggingface")
      .replace(/^import\s+up\.ml\.hub\.kaggle\b/gm, "import src.hub.kaggle")
      .replace(/^import\s+up\.ml\.hub\b/gm, "import src.hub.mod")
      .replace(/^import\s+up\.ml\b/gm, "import src.mod")
      .replace(/\bfrom\s+up\.ml\.hub\.huggingface\b/gm, "from src.hub.huggingface")
      .replace(/\bfrom\s+up\.ml\.hub\.kaggle\b/gm, "from src.hub.kaggle")
      .replace(/\bfrom\s+up\.ml\.hub\b/gm, "from src.hub.mod")
      .replace(/\bfrom\s+up\.ml\b/gm, "from src.mod");
    const tmpFile = path.join(TMP_DIR, `doc_${idx}_${ch.slug.replace(/[^a-z0-9]/gi, "_")}.up`);
    fs.writeFileSync(tmpFile, rewritten + "\n");

    const t0 = Date.now();
    const child = spawn("up", ["run", tmpFile], {
      cwd: ROOT,
      env: { ...process.env, UP_ML_OFFLINE_DEMO: "1" },
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => { out += d; });
    child.stderr.on("data", (d) => { err += d; });
    const timer = setTimeout(() => { child.kill("SIGTERM"); }, 90000);
    child.on("close", (code) => {
      clearTimeout(timer);
      const dt = Date.now() - t0;
      if (code === 0) {
        const cleanOut = out.replace(/\r\n/g, "\n").trim();
        if (!cleanOut) {
          failed++;
          console.error(`FAIL (empty stdout): ${ch.slug}#${sec.id} (${sec.codeTitle})`);
        } else {
          sec.output = cleanOut;
          passed++;
          console.log(`PASS [${dt}ms] ${ch.slug}#${sec.id}: ${cleanOut.split("\n")[0].slice(0, 96)}`);
        }
      } else {
        failed++;
        const msg = (err || out || `exit code ${code}`).trim().split("\n").slice(0, 8).join("\n  ");
        console.error(`FAIL [${code}] ${ch.slug}#${sec.id} (${sec.codeTitle}):\n  ${msg}`);
      }
      resolve();
    });
  });
}

const CONCURRENCY = Math.max(1, Math.min(4, os.cpus().length));
let cursor = 0;
await Promise.all(
  Array.from({ length: CONCURRENCY }, async () => {
    while (cursor < upTasks.length) {
      const i = cursor++;
      await runSnippet(i);
    }
  }),
);

fs.rmSync(TMP_DIR, { recursive: true, force: true });

if (failed > 0) {
  console.error(`\n[docs-v2] FAILED: ${failed}/${upTasks.length} snippets failed.`);
  process.exit(1);
}

// 3. Emit website/src/data/docs.upx preserving exact check-snippets.mjs regex pattern:
//    codeTitle: "...",
//    codeLang: "up",
//    code: `...`,
function escTpl(s) {
  return String(s).replace(/\\/g, "\\\\").replace(/`/g, "\\`").replace(/\$\{/g, "\\${");
}

function serializeSection(sec) {
  const lines = [];
  lines.push("      {");
  lines.push(`        id: ${JSON.stringify(sec.id)},`);
  lines.push(`        heading: ${JSON.stringify(sec.heading)},`);
  if (sec.shapeFlow) lines.push(`        shapeFlow: ${JSON.stringify(sec.shapeFlow)},`);
  if (sec.callout) lines.push(`        callout: ${JSON.stringify(sec.callout)},`);
  if (sec.body) lines.push(`        body: ${JSON.stringify(sec.body)},`);
  if (sec.paragraphs) lines.push(`        paragraphs: ${JSON.stringify(sec.paragraphs)},`);
  if (sec.steps) lines.push(`        steps: ${JSON.stringify(sec.steps)},`);
  if (sec.bullets) lines.push(`        bullets: ${JSON.stringify(sec.bullets)},`);
  if (sec.math) lines.push(`        math: ${JSON.stringify(sec.math)},`);
  if (sec.demo) lines.push(`        demo: ${JSON.stringify(sec.demo)},`);
  if (sec.code) {
    lines.push(`        codeTitle: ${JSON.stringify(sec.codeTitle || "example.up")},`);
    lines.push(`        codeLang: ${JSON.stringify(sec.codeLang || "up")},`);
    lines.push(`        code: \`${escTpl(sec.code.trim())}\`,`);
  }
  if (sec.runnable) lines.push(`        runnable: true,`);
  if (sec.liveKey) lines.push(`        liveKey: ${JSON.stringify(sec.liveKey)},`);
  if (sec.actionLabel) lines.push(`        actionLabel: ${JSON.stringify(sec.actionLabel)},`);
  if (sec.output) lines.push(`        output: \`${escTpl(sec.output)}\`,`);
  if (sec.liveDemo) lines.push(`        liveDemo: ${JSON.stringify(sec.liveDemo)},`);
  if (sec.table) lines.push(`        table: ${JSON.stringify(sec.table)},`);
  if (sec.pitfalls) lines.push(`        pitfalls: ${JSON.stringify(sec.pitfalls)},`);
  if (sec.note) lines.push(`        note: ${JSON.stringify(sec.note)},`);
  lines.push("      }");
  return lines.join("\n");
}

function serializeChapter(ch) {
  const lines = [];
  lines.push("  {");
  lines.push(`    slug: ${JSON.stringify(ch.slug)},`);
  lines.push(`    group: ${JSON.stringify(ch.group)},`);
  lines.push(`    title: ${JSON.stringify(ch.title)},`);
  lines.push(`    description: ${JSON.stringify(ch.description)},`);
  lines.push(`    editUrl: ${JSON.stringify(ch.editUrl)},`);
  lines.push(`    issueUrl: ${JSON.stringify(ch.issueUrl)},`);
  lines.push(`    related: ${JSON.stringify(ch.related)},`);
  lines.push("    sections: [");
  lines.push(ch.sections.map(serializeSection).join(",\n"));
  lines.push("    ],");
  lines.push("  }");
  return lines.join("\n");
}

const outContent = [
  "// AUTO-GENERATED by scripts/build-docs-data.mjs (Docs Standard v2 — 30 single-concept chapters).",
  "// Every `up` code snippet is executed with real `up run` to capture verified `output`.",
  "",
  `export const DOC_GROUPS = ${JSON.stringify(DOC_GROUPS, null, 2)};`,
  "",
  `export const DOC_SLUG_ALIASES = ${JSON.stringify(DOC_SLUG_ALIASES, null, 2)};`,
  "",
  "export func resolveDocSlug(rawSlug) {",
  "  const s = String(rawSlug || \"getting-started\").replace(/^\\/+|\\/+$/g, \"\");",
  "  if (DOC_SLUG_ALIASES[s]) return DOC_SLUG_ALIASES[s];",
  "  return s || \"getting-started\";",
  "}",
  "",
  "export const DOC_CHAPTERS = [",
  ALL_CHAPTERS.map(serializeChapter).join(",\n"),
  "];",
  "",
].join("\n");

fs.writeFileSync(OUT_FILE, outContent, "utf8");
console.log(`\n[docs-v2] SUCCESS: ${passed}/${upTasks.length} snippets verified with real up run -> wrote ${path.relative(ROOT, OUT_FILE)} (${ALL_CHAPTERS.length} chapters)`);
