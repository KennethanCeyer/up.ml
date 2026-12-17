#!/usr/bin/env node
// Generates self-contained, friendly README.md files for examples/README.md and examples/01..14/README.md.
// Every README includes: description, core runnable snippet, run command, live termrec SVG, verified execution
// & inference stdout, inference result explanation, up.plot chart SVG, and full source link.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const examplesDir = path.join(rootDir, "examples");
const webDataPath = path.join(rootDir, "website", "src", "data", "examples.upx");

const raw = fs.readFileSync(webDataPath, "utf8");
const jsonStr = raw.slice(raw.indexOf("["), raw.lastIndexOf("]") + 1);
const examples = JSON.parse(jsonStr);

function pic(darkRel, lightRel, alt, width = 680) {
  return `<picture>
  <source media="(prefers-color-scheme: dark)" srcset="${darkRel}">
  <source media="(prefers-color-scheme: light)" srcset="${lightRel}">
  <img src="${darkRel}" width="${width}" alt="${alt}">
</picture>`;
}

function extraSectionFor07() {
  return `
## Included Hub Scripts

| Script | Provider | Default Checkpoint | Run Command |
| --- | --- | --- | --- |
| [\`llama_hf.up\`](./llama_hf.up) | \`up.ml.hub.huggingface\` | \`HuggingFaceTB/SmolLM2-135M-Instruct\` | \`up run -O3 examples/07_llm_hub_llama_qwen_gemma/llama_hf.up\` |
| [\`qwen_hf.up\`](./qwen_hf.up) | \`up.ml.hub.huggingface\` | \`Qwen/Qwen2.5-0.5B-Instruct\` | \`up run -O3 examples/07_llm_hub_llama_qwen_gemma/qwen_hf.up\` |
| [\`gemma_hf.up\`](./gemma_hf.up) | \`up.ml.hub.huggingface\` | \`unsloth/gemma-3-270m-it\` | \`up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_hf.up\` |
| [\`gemma_kaggle.up\`](./gemma_kaggle.up) | \`up.ml.hub.kaggle\` | \`google/gemma-3/transformers/gemma-3-1b-it\` | \`up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_kaggle.up\` |

### Per-Family Terminal Recordings (\`termrec\`)

**Qwen** (\`Qwen/Qwen2.5-0.5B-Instruct\`)

${pic("./termrec_qwen_dark.svg", "./termrec_qwen_light.svg", "Qwen HuggingFace Hub termrec recording")}

**Gemma 3** (\`unsloth/gemma-3-270m-it\`)

${pic("./termrec_gemma_dark.svg", "./termrec_gemma_light.svg", "Gemma 3 HuggingFace Hub termrec recording")}

### Gated Checkpoints

\`\`\`bash
HF_TOKEN="hf_your_token" UP_ML_LLAMA_REPO="meta-llama/Llama-3.2-1B-Instruct" \\
  up run -O3 examples/07_llm_hub_llama_qwen_gemma/llama_hf.up

KAGGLE_USERNAME="your_user" KAGGLE_KEY="your_api_key" \\
  up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_kaggle.up
\`\`\`
`;
}

for (const ex of examples) {
  const num = ex.id.slice(0, 2);
  const termrecDark = "./" + path.basename(ex.termrecDark);
  const termrecLight = "./" + path.basename(ex.termrecLight);
  const chartDark = "./" + path.basename(ex.chartDark);
  const chartLight = "./" + path.basename(ex.chartLight);

  const md = `# ${num}: ${ex.name}

${ex.summary}

## Core Code

\`\`\`up
${ex.snippet}
\`\`\`

## Run

\`\`\`bash
${ex.runCmd}
\`\`\`

## Terminal Recording (\`termrec\`)

${pic(termrecDark, termrecLight, `${ex.name} terminal recording`)}

## Execution & Inference Output

${ex.inferenceNote}

\`\`\`text
${ex.output}
\`\`\`

## Chart (\`up.plot\`)

${pic(chartDark, chartLight, `${ex.name} up.plot chart`, 640)}
${ex.id === "07_llm_hub_llama_qwen_gemma" ? extraSectionFor07() : ""}
Full source: [\`main.up\`](./main.up) | Raw output: [\`output.txt\`](./output.txt)
`;

  fs.writeFileSync(path.join(examplesDir, ex.id, "README.md"), md, "utf8");
}

// Top-level examples/README.md covering all 14 examples
const rows = examples
  .map((ex) => {
    const num = ex.id.slice(0, 2);
    return `| [${num}: ${ex.name}](./${ex.id}/) | ${ex.inferenceNote} | \`${ex.runCmd}\` |`;
  })
  .join("\n");

const rootMd = `# up.ml Examples

Every directory below is a self-contained runnable example compiled natively with \`up run -O3\`. Each directory includes its core code snippet, live \`termrec\` terminal recording (dark and light), verified training and inference output, and \`up.plot\` chart.

Install example dependencies once before running:

\`\`\`bash
(cd examples && up pkg install)
\`\`\`

Open-weight LLM checkpoints are fetched externally at runtime via \`up.ml.hub.huggingface\` and \`up.ml.hub.kaggle\` rather than committed to Git.

| Example | Verified Inference & Output | Run Command |
| --- | --- | --- |
${rows}
`;

fs.writeFileSync(path.join(examplesDir, "README.md"), rootMd, "utf8");
console.log(`[gen-example-readmes] Generated examples/README.md + ${examples.length} per-example READMEs.`);
