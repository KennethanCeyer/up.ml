#!/usr/bin/env node
/**
 * Exhaustive 100% per-snippet execution & output-assertion gate for up.ml.
 *
 * Verifies ZERO skips (`no-run` / `skip` is forbidden) across:
 *   1. README.md and ALL docs/**\/*.md (recursively, including docs/GUIDE.md, docs/REFERENCE.md, docs/guides/*.md)
 *   2. website/src/data/homeSnippet.upx (HomePage Quickstart) + exact output assertion
 *   3. website/src/data/docs.upx (all 30 Docs chapters) + exact output assertion
 *   4. website/src/data/reference.upx (all 55 module quickstarts + all verified sym.example) + exact output assertion
 *   5. website/src/data/examples.upx (all 14 showcase snippets) + exact output assertion
 *   6. website/src/components/PlaygroundTools.upx (all trainCode & llmCode template combinations) + output assertion
 *
 * Also enforces static compliance gates:
 *   - Every `<CodeBlock ... lang="up">` across website/src/**\/*.upx has BOTH `runnable` and `output` (0 copy-only .up blocks)
 *   - Zero `box-shadow` declarations in website/src/styles/ (flat monochrome `up` design system)
 *   - Clean `up` snippet syntax (no `//` comments, no HTML entity leaks `&amp;amp;`)
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TMP_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "upml-snippets-"));

function walkFiles(dir, ext, out = []) {
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) walkFiles(p, ext, out);
    else if (ent.name.endsWith(ext)) out.push(p);
  }
  return out.sort();
}

// ============================================================================
// Gate A: Static UI & Design System Compliance (0 copy-only .up CodeBlocks, 0 box-shadow)
// ============================================================================
let staticFailures = 0;

for (const cssFile of walkFiles(path.join(ROOT, "website/src/styles"), ".css")) {
  const txt = fs.readFileSync(cssFile, "utf8");
  const matches = [...txt.matchAll(/box-shadow\s*:/gi)];
  if (matches.length > 0) {
    staticFailures++;
    console.error(`STATIC FAIL [box-shadow]: ${path.relative(ROOT, cssFile)} contains ${matches.length} box-shadow declaration(s)`);
  }
}

for (const upxFile of walkFiles(path.join(ROOT, "website/src"), ".upx")) {
  const rel = path.relative(ROOT, upxFile);
  if (rel.endsWith("components/CodeBlock.upx")) continue;
  const txt = fs.readFileSync(upxFile, "utf8");
  let idx = 0;
  while ((idx = txt.indexOf("<CodeBlock", idx)) >= 0) {
    // Scan forward to matching "/>" respecting braces
    let i = idx + 10;
    let braceDepth = 0;
    let end = -1;
    while (i < txt.length - 1) {
      const ch = txt[i];
      if (ch === "{") braceDepth++;
      else if (ch === "}") braceDepth = Math.max(0, braceDepth - 1);
      else if (braceDepth === 0 && ch === "/" && txt[i + 1] === ">") {
        end = i + 2;
        break;
      }
      i++;
    }
    const tag = end > idx ? txt.slice(idx, end) : txt.slice(idx, idx + 300);
    idx = end > idx ? end : idx + 10;
    const isBash = /lang\s*=\s*"(?:bash|sh|shell)"/.test(tag);
    if (!isBash) {
      if (!/\brunnable\s*=/.test(tag)) {
        staticFailures++;
        console.error(`STATIC FAIL [CodeBlock]: ${rel} has a .up <CodeBlock> without runnable prop:\n  ${tag.slice(0, 140)}`);
      }
      if (!/\boutput\s*=/.test(tag)) {
        staticFailures++;
        console.error(`STATIC FAIL [CodeBlock]: ${rel} has a .up <CodeBlock> without output prop:\n  ${tag.slice(0, 140)}`);
      }
    }
  }
}

if (staticFailures > 0) {
  console.error(`\ncheck-snippets: FAILED ${staticFailures} static compliance check(s).`);
  process.exit(1);
}
console.log("PASS [static]: 0 copy-only .up <CodeBlock> usages, 0 box-shadow declarations in website/src/styles/");

// ============================================================================
// Gate B: Exhaustively Collect 100% of .up Snippets (ZERO Skips / ZERO no-run)
// ============================================================================
const entries = [];

// 1. README.md and ALL docs/**/*.md recursively
const mdFiles = [
  path.join(ROOT, "README.md"),
  ...walkFiles(path.join(ROOT, "docs"), ".md"),
];

for (const absPath of mdFiles) {
  const rel = path.relative(ROOT, absPath).replace(/\\/g, "/");
  const txt = fs.readFileSync(absPath, "utf8");
  const re = /```up([^\n]*)\n([\s\S]*?)```/g;
  let m;
  let idx = 0;
  while ((m = re.exec(txt)) !== null) {
    idx++;
    const flags = m[1].trim();
    if (/\b(?:no-run|skip|ignore)\b/i.test(flags)) {
      console.error(`FAIL [forbidden skip]: ${rel}#${idx} uses forbidden fence flag "${flags}". Every .up snippet must execute.`);
      process.exit(1);
    }
    entries.push({
      source: `${rel}#${idx}`,
      code: m[2].trim(),
      expectedOutput: null,
      outputPattern: null,
    });
  }
}

// 2. website/src/data/homeSnippet.upx (HomePage Quickstart)
{
  const txt = fs.readFileSync(path.join(ROOT, "website/src/data/homeSnippet.upx"), "utf8");
  const codeM = txt.match(/code:\s*`([\s\S]*?)`,\s*\n\s*output:\s*`([\s\S]*?)`/);
  if (!codeM) throw new Error("Could not parse HOME_QUICKSTART in website/src/data/homeSnippet.upx");
  entries.push({
    source: "website:home/quickstart_xor.up",
    code: codeM[1].trim(),
    expectedOutput: codeM[2].trim(),
    outputPattern: null,
  });
}

// 3. website/src/data/docs.upx (all 30 Docs chapters + displayed output)
{
  const txt = fs.readFileSync(path.join(ROOT, "website/src/data/docs.upx"), "utf8");
  const re = /codeTitle:\s*"([^"]+)",\s*\n\s*codeLang:\s*"up",\s*\n\s*code:\s*`([\s\S]*?)`,([\s\S]*?)(?=\n      \})/g;
  let m;
  let idx = 0;
  while ((m = re.exec(txt)) !== null) {
    idx++;
    const tail = m[3];
    const outM = tail.match(/output:\s*`([\s\S]*?)`/);
    if (!outM || !outM[1].trim()) {
      console.error(`FAIL [missing output]: website/src/data/docs.upx:${m[1]}#${idx} has no verified output.`);
      process.exit(1);
    }
    const unesc = (s) => s.replace(/\\`/g, "`").replace(/\\\$\{/g, "${").replace(/\\\\/g, "\\");
    entries.push({
      source: `website:docs/${m[1]}#${idx}`,
      code: unesc(m[2]).trim(),
      expectedOutput: unesc(outM[1]).trim(),
      outputPattern: null,
    });
  }
}

// 4. website/src/data/reference.upx (all 55 module quickstarts + all sym.example + displayed outputs)
{
  const refTxt = fs.readFileSync(path.join(ROOT, "website/src/data/reference.upx"), "utf8");
  const marker = "export const referenceModules = ";
  const startIdx = refTxt.indexOf(marker);
  if (startIdx < 0) throw new Error("Missing referenceModules export in website/src/data/reference.upx");
  const arrSlice = refTxt.slice(startIdx + marker.length).trim().replace(/;\s*$/, "");
  const refJson = JSON.parse(arrSlice);
  for (const mod of refJson) {
    if (mod.quickstart && mod.quickstart.trim()) {
      if (!mod.quickstartOutput || !mod.quickstartOutput.trim()) {
        console.error(`FAIL [missing output]: reference:quickstart:${mod.id} has no quickstartOutput.`);
        process.exit(1);
      }
      entries.push({
        source: `website:reference/quickstart:${mod.id}`,
        code: mod.quickstart.trim(),
        expectedOutput: mod.quickstartOutput.trim(),
        outputPattern: null,
      });
    }
    for (const sym of mod.symbols) {
      if (sym.example && sym.example.trim()) {
        if (!sym.exampleOutput || !sym.exampleOutput.trim()) {
          console.error(`FAIL [missing output]: reference:${mod.id}:${sym.name} has no exampleOutput.`);
          process.exit(1);
        }
        entries.push({
          source: `website:reference/${mod.id}:${sym.name}`,
          code: sym.example.trim(),
          expectedOutput: sym.exampleOutput.trim(),
          outputPattern: null,
        });
      }
    }
  }
}

// 5. website/src/components/PlaygroundTools.upx dynamic templates (Playground & Demos)
{
  const pgTxt = fs.readFileSync(path.join(ROOT, "website/src/components/PlaygroundTools.upx"), "utf8");
  const extractTemplate = (varName) => {
    const startMarker = `const ${varName} = \``;
    const start = pgTxt.indexOf(startMarker);
    if (start < 0) throw new Error(`Missing template ${varName} in PlaygroundTools.upx`);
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
    throw new Error(`Unterminated template ${varName} in PlaygroundTools.upx`);
  };

  const trainTpl = extractTemplate("trainCode");
  const llmTpl = extractTemplate("llmCode");
  const evalTpl = (tpl, env) => new Function(...Object.keys(env), `return \`${tpl}\`;`)(...Object.values(env));

  for (const [task, optKind, schedKind, lrVal] of [
    ["xor", "adamw", "cosine", 0.08],
    ["sine", "sgd", "constant", 0.05],
    ["xor", "adam", "constant", 0.08],
    ["sine", "sgd", "cosine", 0.05],
  ]) {
    entries.push({
      source: `website:playground/trainCode(${task},${optKind},${schedKind})`,
      code: evalTpl(trainTpl, { task, optKind, schedKind, lrVal }).trim(),
      expectedOutput: null,
      outputPattern: /^final_loss=\d+\.\d{4}$/,
    });
  }

  for (const [family, precision, loraRank] of [
    ["llama", "int8", 8],
    ["qwen3", "int4", 16],
    ["gemma3", "int8", 4],
  ]) {
    const llmCalc = { spec: { hidden: 256, layers: 4, heads: 4, kvHeads: 2 } };
    entries.push({
      source: `website:playground/llmCode(${family},${precision},r=${loraRank})`,
      code: evalTpl(llmTpl, { family, precision, loraRank, llmCalc }).trim(),
      expectedOutput: null,
      outputPattern: /^layers=4 lora_params=2 ratio=\d+\.\d{2}x$/,
    });
  }
}

// 6. website/src/data/examples.upx (all 14 showcase snippets + displayed snippetOutput)
{
  const exTxt = fs.readFileSync(path.join(ROOT, "website/src/data/examples.upx"), "utf8");
  const exJson = JSON.parse(exTxt.slice(exTxt.indexOf("["), exTxt.lastIndexOf("]") + 1));
  for (const ex of exJson) {
    if (ex.snippet && ex.snippet.trim()) {
      if (!ex.snippetOutput || !ex.snippetOutput.trim()) {
        console.error(`FAIL [missing output]: examples.upx:${ex.id} has no snippetOutput.`);
        process.exit(1);
      }
      entries.push({
        source: `website:examples/${ex.id}`,
        code: ex.snippet.trim(),
        expectedOutput: ex.snippetOutput.trim(),
        outputPattern: null,
      });
    }
  }
}

// Lint every snippet for formatting/escaping hygiene before compiling
for (const e of entries) {
  if (e.code.includes("&amp;amp;")) {
    console.error(`FAIL [entity leak]: ${e.source}`);
    process.exit(1);
  }
  const lines = e.code.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const stripped = lines[i]
      .replace(/"(?:\\.|[^"\\])*"|`(?:\\.|[^`\\])*`|'(?:\\.|[^'\\])*'/g, '""')
      .replace(/#.*$/, "");
    if (/^\s*\/\//.test(stripped) || /\s\/\/\s+[A-Za-z]/.test(stripped)) {
      console.error(`FAIL [comment syntax]: ${e.source}:${i + 1} uses '//' instead of '#': ${lines[i].trim()}`);
      process.exit(1);
    }
  }
}

// Group identical snippet bodies so docs/REFERENCE.md (exact mirror of reference.upx) doesn't
// double-compile identical bytes while STILL asserting every source's expectedOutput independently.
const uniqueRuns = [];
const codeToRun = new Map();
for (const e of entries) {
  let grp = codeToRun.get(e.code);
  if (!grp) {
    grp = { code: e.code, refs: [] };
    codeToRun.set(e.code, grp);
    uniqueRuns.push(grp);
  }
  grp.refs.push(e);
}

console.log(`check-snippets: executing ${uniqueRuns.length} unique .up programs covering ${entries.length} total snippet occurrences (0 skips)...`);

function cleanAnsi(raw) {
  return String(raw || "")
    .replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "")
    .replace(/\r/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/**
 * Normalize ONLY environment-dependent hardware/timing probe values (e.g. vulkan:0 vs cpu,
 * native-simd vs pure-up, live ProgressBar it/s rate, tempDir report byte length) while
 * strictly preserving all deterministic numeric outputs, shapes, and text lines.
 */
function normalizeComparableOutput(raw) {
  return cleanAnsi(raw)
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((line) =>
      line
        .trimEnd()
        .replace(/\b(?:vulkan|cuda|mps|tpu|rocm|xpu):\d+\b/g, "<DEV>")
        .replace(/\b(device:\s*)(?:cpu|<DEV>)\b/g, "$1<DEV>")
        .replace(/\b(autoDevice=)(?:cpu|<DEV>)\b/g, "$1<DEV>")
        .replace(/\b(Active backend:\s*)(?:cpu|<DEV>)\b/g, "$1<DEV>")
        .replace(/^(?:cpu|<DEV>)$/, "<DEV>")
        .replace(/\b(?:native-simd|pure-up)\b/g, "<BACKEND>")
        .replace(/\b(nativeSimd[:=]\s*|enabled[:=]\s*|supportsBf16[:=]\s*)(?:true|false)\b/g, "$1<BOOL>")
        .replace(/\b(availableCount=|available:\s*)\d+\b/g, "$1<N>")
        .replace(/\d+(?:\.\d+)?\s+it\/s\s+eta\s+\d+(?:\.\d+)?s/g, "<RATE>")
        .replace(/\b(report_bytes=)\d+\b/g, "$1<BYTES>")
        .replace(/\b(maxAbsErr=)[0-9.eE+-]+\b/g, "$1<ERR>")
        .replace(/\b(maxAbsErr:\s*)[0-9.eE+-]+\b/g, "$1<ERR>")
    )
    .join("\n")
    .trim();
}

let passedRuns = 0;
let passedRefs = 0;
let failed = 0;

function runOne(i) {
  return new Promise((resolve) => {
    const grp = uniqueRuns[i];
    const rewritten = grp.code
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

    const optArgs = process.env.UP_SNIPPET_OPT
      ? ["run", process.env.UP_SNIPPET_OPT, tmpFile]
      : ["run", tmpFile];

    const child = spawn(process.env.UP_BIN || "up", optArgs, {
      cwd: ROOT,
      env: { ...process.env, UP_ML_OFFLINE_DEMO: "1", UP_NO_AUTO_DISPATCH: "1" },
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => { out += d; });
    child.stderr.on("data", (d) => { err += d; });
    const timer = setTimeout(() => { child.kill("SIGTERM"); }, 90000);
    child.on("close", (code) => {
      clearTimeout(timer);
      const primarySrc = grp.refs.map((r) => r.source).join(" + ");
      if (code !== 0) {
        failed += grp.refs.length;
        const msg = (err || out || `exit code ${code}`).trim().split("\n").slice(0, 8).join("\n  ");
        console.error(`FAIL [run]: ${primarySrc}\n  ${msg}`);
        resolve();
        return;
      }

      const actualClean = cleanAnsi(out);
      const actualNorm = normalizeComparableOutput(out);
      let refMismatch = false;

      for (const ref of grp.refs) {
        if (ref.expectedOutput !== null) {
          const expNorm = normalizeComparableOutput(ref.expectedOutput);
          if (actualNorm !== expNorm) {
            refMismatch = true;
            failed++;
            console.error(
              `FAIL [output mismatch]: ${ref.source}\n  expected: ${JSON.stringify(expNorm.slice(0, 220))}\n  actual:   ${JSON.stringify(actualNorm.slice(0, 220))}`
            );
            continue;
          }
        }
        if (ref.outputPattern !== null && !ref.outputPattern.test(actualClean)) {
          refMismatch = true;
          failed++;
          console.error(
            `FAIL [output pattern]: ${ref.source}\n  pattern: ${ref.outputPattern}\n  actual:  ${JSON.stringify(actualClean.slice(0, 220))}`
          );
          continue;
        }
        passedRefs++;
      }

      if (!refMismatch) {
        passedRuns++;
        const preview = actualClean.split("\n")[0]?.slice(0, 72) || "(ok)";
        console.log(`PASS [run+assert]: ${primarySrc} -> ${preview}`);
      }
      resolve();
    });
  });
}

const CONCURRENCY = Math.max(1, Math.min(4, os.cpus().length));
let nextIdx = 0;
await Promise.all(
  Array.from({ length: CONCURRENCY }, async () => {
    while (nextIdx < uniqueRuns.length) {
      const idx = nextIdx++;
      await runOne(idx);
    }
  }),
);

fs.rmSync(TMP_DIR, { recursive: true, force: true });

console.log(`\ncheck-snippets: ${passedRefs}/${entries.length} snippet assertions passed (${passedRuns}/${uniqueRuns.length} unique executions, 0 skips, ${failed} failed)`);
if (failed > 0) {
  process.exit(1);
}
