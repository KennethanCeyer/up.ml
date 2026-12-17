# 07: HuggingFace & Kaggle Hub (Llama / Qwen / Gemma)

Resolves and caches external open-weight Safetensors checkpoints via up.ml.hub.huggingface and up.ml.hub.kaggle, then decodes Llama, Qwen, and Gemma 3.

## Core Code

```up
import up.ml.hub.huggingface
import up.ml.hub.kaggle

# Resolve & cache open-weight checkpoints externally (zero weights in git)
llamaUrl = hfResolveUrl("HuggingFaceTB/SmolLM2-135M-Instruct", "model.safetensors")
qwenUrl  = hfResolveUrl("Qwen/Qwen3-0.6B", "model.safetensors")
gemmaUrl = kaggleResolveModelUrl("google", "gemma-3", "transformers", "gemma-3-1b-it", 1)

# Load local cached Safetensors checkpoint and decode with KV-Cache
loaded = loadLlmFromDir(cacheDir, deviceCpu())
outIds = llmGenerateSampled(loaded.model, promptIds, 12, 0.7, 32, 0.90, 42)
```

## Run

```bash
up run -O3 examples/07_llm_hub_llama_qwen_gemma/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_llama_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_llama_light.svg">
  <img src="./termrec_llama_dark.svg" width="680" alt="HuggingFace & Kaggle Hub (Llama / Qwen / Gemma) terminal recording">
</picture>

## Execution & Inference Output

Resolves HF/Kaggle model URLs, loads cached Safetensors weights, and decodes Llama (12 tok), Qwen (12 tok), Gemma 3.

```text
hf_presets=6 kaggle_presets=3
hf_llama_url=https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/model.safetensors
hf_qwen_url=https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors
kaggle_gemma_url=https://www.kaggle.com/api/v1/models/google/gemma-3/transformers/gemma-3-1b-it/1/download
llama_arch=llama decoded=12
qwen_arch=qwen3 decoded=12
gemma_arch=gemma3_text decoded=2
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./hub_llm_overview_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./hub_llm_overview_light.svg">
  <img src="./hub_llm_overview_dark.svg" width="640" alt="HuggingFace & Kaggle Hub (Llama / Qwen / Gemma) up.plot chart">
</picture>

## Included Hub Scripts

| Script | Provider | Default Checkpoint | Run Command |
| --- | --- | --- | --- |
| [`llama_hf.up`](./llama_hf.up) | `up.ml.hub.huggingface` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/llama_hf.up` |
| [`qwen_hf.up`](./qwen_hf.up) | `up.ml.hub.huggingface` | `Qwen/Qwen2.5-0.5B-Instruct` | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/qwen_hf.up` |
| [`gemma_hf.up`](./gemma_hf.up) | `up.ml.hub.huggingface` | `unsloth/gemma-3-270m-it` | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_hf.up` |
| [`gemma_kaggle.up`](./gemma_kaggle.up) | `up.ml.hub.kaggle` | `google/gemma-3/transformers/gemma-3-1b-it` | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_kaggle.up` |

### Per-Family Terminal Recordings (`termrec`)

**Qwen** (`Qwen/Qwen2.5-0.5B-Instruct`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_qwen_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_qwen_light.svg">
  <img src="./termrec_qwen_dark.svg" width="680" alt="Qwen HuggingFace Hub termrec recording">
</picture>

**Gemma 3** (`unsloth/gemma-3-270m-it`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_gemma_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_gemma_light.svg">
  <img src="./termrec_gemma_dark.svg" width="680" alt="Gemma 3 HuggingFace Hub termrec recording">
</picture>

### Gated Checkpoints

```bash
HF_TOKEN="hf_your_token" UP_ML_LLAMA_REPO="meta-llama/Llama-3.2-1B-Instruct" \
  up run -O3 examples/07_llm_hub_llama_qwen_gemma/llama_hf.up

KAGGLE_USERNAME="your_user" KAGGLE_KEY="your_api_key" \
  up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_kaggle.up
```

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
