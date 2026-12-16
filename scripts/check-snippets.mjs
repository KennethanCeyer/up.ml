#!/usr/bin/env node
/**
 * Exhaustively extracts and compiles/executes every `up` code snippet across:
 *   - README.md, docs/GUIDE.md, docs/guides/*.md
 *   - website/src/data/docs.upx
 *   - website/src/pages/HomePage.upx
 *   - website/src/pages/PlaygroundPage.upx (dynamic template combinations)
 *   - website/src/data/reference.upx (generated from src/**\/*.up @example tags)
 *
 * Self-contained snippets are executed with `up run`.
 * Host-filesystem snippets tagged ```up no-run are compile-verified with `up build`.
 * Exits non-zero if any snippet fails to compile or run.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const TMP_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "upml-snippets-"));

const snippets = [];

// 1. Markdown docs (README.md, docs/GUIDE.md, docs/guides/*.md)
const mdFiles = [
  "README.md",
  "docs/GUIDE.md",
  ...fs
    .readdirSync(path.join(ROOT, "docs/guides"))
    .filter((f) => f.endsWith(".md"))
    .sort()
    .map((f) => `docs/guides/${f}`),
];

for (const rel of mdFiles) {
  const txt = fs.readFileSync(path.join(ROOT, rel), "utf8");
  const re = /```up([^\n]*)\n([\s\S]*?)```/g;
  let m;
  let idx = 0;
  while ((m = re.exec(txt)) !== null) {
    idx++;
    const flags = m[1].trim();
    const compileOnly = /\bno-run\b/.test(flags);
    snippets.push({
      source: `${rel}#${idx}`,
      code: m[2].trim(),
      compileOnly,
    });
  }
}

// 2. website/src/data/docs.upx
{
  const txt = fs.readFileSync(path.join(ROOT, "website/src/data/docs.upx"), "utf8");
  const re = /codeTitle:\s*"([^"]+)",\s*\n\s*codeLang:\s*"up",\s*\n\s*code:\s*`([\s\S]*?)`/g;
  let m;
  let idx = 0;
  while ((m = re.exec(txt)) !== null) {
    idx++;
    snippets.push({
      source: `website/src/data/docs.upx:${m[1]}#${idx}`,
      code: m[2].trim(),
      compileOnly: false,
    });
  }
}

// 3. website/src/pages/HomePage.upx
{
  const txt = fs.readFileSync(path.join(ROOT, "website/src/pages/HomePage.upx"), "utf8");
  const re = /<CodeBlock\s+title="([^"]+)"\s+lang="up"\s+code=\{`([\s\S]*?)`\}/g;
  let m;
  while ((m = re.exec(txt)) !== null) {
    snippets.push({
      source: `website/src/pages/HomePage.upx:${m[1]}`,
      code: m[2].trim(),
      compileOnly: false,
    });
  }
}

// 4. website/src/data/reference.upx (@example snippets from src/**/*.up)
{
  const refTxt = fs.readFileSync(path.join(ROOT, "website/src/data/reference.upx"), "utf8");
  const refJson = JSON.parse(refTxt.slice(refTxt.indexOf("["), refTxt.lastIndexOf("]") + 1));
  for (const mod of refJson) {
    for (const sym of mod.symbols) {
      if (sym.example && sym.example.trim()) {
        snippets.push({
          source: `reference:${mod.id || mod.file}:${sym.name}`,
          code: sym.example.trim(),
          compileOnly: false,
        });
      }
    }
  }
}

// 5. website/src/pages/PlaygroundPage.upx dynamic templates
{
  const pgTxt = fs.readFileSync(path.join(ROOT, "website/src/pages/PlaygroundPage.upx"), "utf8");
  const extractTemplate = (varName) => {
    const startMarker = `const ${varName} = \``;
    const start = pgTxt.indexOf(startMarker);
    if (start < 0) throw new Error(`Missing template ${varName} in PlaygroundPage.upx`);
    let i = start + startMarker.length;
    let depth = 0;
    while (i < pgTxt.length) {
      if (pgTxt[i] === "$" && pgTxt[i + 1] === "{") {
        depth++;
        i += 2;
        continue;
      }
      if (pgTxt[i] === "}" && depth > 0) {
        depth--;
        i++;
        continue;
      }
      if (pgTxt[i] === "`" && depth === 0) {
        return pgTxt.slice(start + startMarker.length, i);
      }
      i++;
    }
    throw new Error(`Unterminated template ${varName} in PlaygroundPage.upx`);
  };

  const trainTpl = extractTemplate("trainCode");
  const llmTpl = extractTemplate("llmCode");
  const samplingTpl = extractTemplate("samplingCode");

  const evalTpl = (tpl, env) => {
    const keys = Object.keys(env);
    const vals = Object.values(env);
    return new Function(...keys, `return \`${tpl}\`;`)(...vals);
  };

  // Test trainCode combinations (xor/sine x sgd/adamw x constant/cosine)
  for (const [task, optKind, schedKind, lrVal] of [
    ["xor", "adamw", "cosine", 0.08],
    ["sine", "sgd", "constant", 0.05],
    ["xor", "adam", "constant", 0.08],
    ["sine", "sgd", "cosine", 0.05],
  ]) {
    snippets.push({
      source: `PlaygroundPage:trainCode(${task},${optKind},${schedKind})`,
      code: evalTpl(trainTpl, { task, optKind, schedKind, lrVal }).trim(),
      compileOnly: false,
    });
  }

  // Test llmCode combinations (llama/qwen3/gemma3 x int8/int4)
  for (const [family, precision, loraRank] of [
    ["llama", "int8", 8],
    ["qwen3", "int4", 16],
    ["gemma3", "int8", 4],
  ]) {
    const llmCalc = { spec: { hidden: 256, layers: 4, heads: 4, kvHeads: 2 } };
    snippets.push({
      source: `PlaygroundPage:llmCode(${family},${precision},r=${loraRank})`,
      code: evalTpl(llmTpl, { family, precision, loraRank, llmCalc }).trim(),
      compileOnly: false,
    });
  }

  // Test samplingCode
  snippets.push({
    source: `PlaygroundPage:samplingCode`,
    code: evalTpl(samplingTpl, {
      temperature: 0.7,
      topK: 40,
      topP: 0.9,
      benchmarkResults: { memory: { int8CompressionRatio: 3.94, int4CompressionRatio: 6.4 } },
    }).trim(),
    compileOnly: false,
  });
}

// 5. All categorized examples/0* and examples/1* main.up
for (const d of fs.readdirSync(path.join(ROOT, "examples")).filter((x) => /^\d{2}_/.test(x)).sort()) {
  const mf = path.join(ROOT, "examples", d, "main.up");
  if (fs.existsSync(mf)) {
    snippets.push({
      source: `examples/${d}/main.up`,
      code: fs.readFileSync(mf, "utf8").trim(),
      compileOnly: false,
    });
  }
}

let passed = 0;
let failed = 0;

for (let i = 0; i < snippets.length; i++) {
  const s = snippets[i];
  const rewritten = s.code
    .replace(/^import\s+up\.ml\.hub\.huggingface\b/gm, "import src.hub.huggingface")
    .replace(/^import\s+up\.ml\.hub\.kaggle\b/gm, "import src.hub.kaggle")
    .replace(/^import\s+up\.ml\.hub\b/gm, "import src.hub.mod")
    .replace(/^import\s+up\.ml\b/gm, "import src.mod");
  const tmpFile = path.join(TMP_DIR, `snip_${i}.up`);
  fs.writeFileSync(tmpFile, rewritten + "\n");

  const args = s.compileOnly
    ? ["build", "-o", path.join(TMP_DIR, `snip_${i}.bin`), tmpFile]
    : ["run", tmpFile];

  const r = spawnSync("up", args, {
    cwd: ROOT,
    env: { ...process.env, UP_ML_OFFLINE_DEMO: "1" },
    encoding: "utf8",
    timeout: 60000,
  });

  if (r.status === 0) {
    passed++;
    console.log(`PASS [${s.compileOnly ? "build" : "run "}]: ${s.source}`);
  } else {
    failed++;
    const err = (r.stderr || r.stdout || (r.error ? r.error.message : "unknown error")).trim().split("\n").slice(0, 6).join("\n  ");
    console.error(`FAIL [${s.compileOnly ? "build" : "run "}]: ${s.source}\n  ${err}`);
  }
}

fs.rmSync(TMP_DIR, { recursive: true, force: true });

console.log(`\ncheck-snippets: ${passed}/${snippets.length} passed, ${failed} failed`);
if (failed > 0) {
  process.exit(1);
}
