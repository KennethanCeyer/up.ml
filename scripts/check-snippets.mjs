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
import { spawn } from "node:child_process";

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

// 4. website/src/data/reference.upx (module quickstarts + @example & featured API demos)
{
  const refTxt = fs.readFileSync(path.join(ROOT, "website/src/data/reference.upx"), "utf8");
  const marker = "export const referenceModules = ";
  const startIdx = refTxt.indexOf(marker);
  if (startIdx < 0) throw new Error("Missing referenceModules export in website/src/data/reference.upx");
  const arrSlice = refTxt.slice(startIdx + marker.length).trim().replace(/;\s*$/, "");
  const refJson = JSON.parse(arrSlice);
  for (const mod of refJson) {
    if (mod.quickstart && mod.quickstart.trim()) {
      snippets.push({
        source: `reference:quickstart:${mod.id || mod.file}`,
        code: mod.quickstart.trim(),
        compileOnly: false,
      });
    }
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
      topK: 5,
      topP: 0.9,
      sampleSeed: 42,
      quantGroup: "16",
      liveQuant: [0, 0, 0, 0, 0, 3.56, 5.33],
    }).trim(),
    compileOnly: false,
  });
}

// 6. website/src/data/examples.upx (all 14 showcase core snippets displayed in examples/*/README.md & /examples)
{
  const exTxt = fs.readFileSync(path.join(ROOT, "website/src/data/examples.upx"), "utf8");
  const exJson = JSON.parse(exTxt.slice(exTxt.indexOf("["), exTxt.lastIndexOf("]") + 1));
  for (const ex of exJson) {
    if (ex.snippet && ex.snippet.trim()) {
      snippets.push({
        source: `examples.upx:${ex.id}`,
        code: ex.snippet.trim(),
        compileOnly: false,
      });
    }
  }
}

// Note: examples/0* and examples/1* import up.plot via examples/upkg.toml and are
// compiled & executed at -O3 by scripts/sync-examples.mjs --run --check.

let passed = 0;
let failed = 0;

function runOne(i) {
  return new Promise((resolve) => {
    const s = snippets[i];
    const rewritten = s.code
      .replace(/^import\s+up\.ml\.hub\.huggingface\b/gm, "import src.hub.huggingface")
      .replace(/^import\s+up\.ml\.hub\.kaggle\b/gm, "import src.hub.kaggle")
      .replace(/^import\s+up\.ml\.hub\b/gm, "import src.hub.mod")
      .replace(/^import\s+up\.ml\b/gm, "import src.mod")
      .replace(/\bfrom\s+up\.ml\.hub\.huggingface\b/gm, "from src.hub.huggingface")
      .replace(/\bfrom\s+up\.ml\.hub\.kaggle\b/gm, "from src.hub.kaggle")
      .replace(/\bfrom\s+up\.ml\.hub\b/gm, "from src.hub.mod")
      .replace(/\bfrom\s+up\.ml\b/gm, "from src.mod");
    const tmpFile = path.join(TMP_DIR, `snip_${i}.up`);
    fs.writeFileSync(tmpFile, rewritten + "\n");

    const args = s.compileOnly
      ? ["build", "-O0", "-o", path.join(TMP_DIR, `snip_${i}.bin`), tmpFile]
      : ["run", tmpFile];

    const child = spawn("up", args, {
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
      if (code === 0) {
        passed++;
        console.log(`PASS [${s.compileOnly ? "build" : "run "}]: ${s.source}`);
      } else {
        failed++;
        const msg = (err || out || `exit code ${code}`).trim().split("\n").slice(0, 6).join("\n  ");
        console.error(`FAIL [${s.compileOnly ? "build" : "run "}]: ${s.source}\n  ${msg}`);
      }
      resolve();
    });
  });
}

const CONCURRENCY = Math.max(1, Math.min(4, os.cpus().length));
let nextIdx = 0;
await Promise.all(
  Array.from({ length: CONCURRENCY }, async () => {
    while (nextIdx < snippets.length) {
      const idx = nextIdx++;
      await runOne(idx);
    }
  }),
);

fs.rmSync(TMP_DIR, { recursive: true, force: true });

console.log(`\ncheck-snippets: ${passed}/${snippets.length} passed, ${failed} failed`);
if (failed > 0) {
  process.exit(1);
}
