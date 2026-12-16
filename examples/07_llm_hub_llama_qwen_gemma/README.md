# 07 — Open-Weight LLM Hub Loader (Llama, Qwen, and Gemma via HuggingFace & Kaggle)

Load and run real open-weight **Llama**, **Qwen**, and **Gemma 3** checkpoints natively in `up.ml` while fetching model weights **externally at runtime** through `up.ml.hub.huggingface` and `up.ml.hub.kaggle` — keeping the Git repository completely weight-free.

> **Why external Hub downloads?** Real LLM `model.safetensors` files range from 269 MB (`SmolLM2-135M`) to multi-GB checkpoints. `up.ml.hub.huggingface` and `up.ml.hub.kaggle` download files on demand into `~/.cache/up.ml/{huggingface,kaggle}` and reuse the local cache automatically on subsequent runs.

## Included Scripts

| Script | Hub Provider | Default Open-Weight Checkpoint | Run Command |
| --- | --- | --- | --- |
| [`llama_hf.up`](./llama_hf.up) | `up.ml.hub.huggingface` | `HuggingFaceTB/SmolLM2-135M-Instruct` (Llama 30L) | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/llama_hf.up` |
| [`qwen_hf.up`](./qwen_hf.up) | `up.ml.hub.huggingface` | `Qwen/Qwen2.5-0.5B-Instruct` (Qwen 2.5 24L) | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/qwen_hf.up` |
| [`gemma_hf.up`](./gemma_hf.up) | `up.ml.hub.huggingface` | `unsloth/gemma-3-270m-it` (Gemma 3 18L, 262k vocab) | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_hf.up` |
| [`gemma_kaggle.up`](./gemma_kaggle.up) | `up.ml.hub.kaggle` | `google/gemma-3/transformers/gemma-3-1b-it` | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_kaggle.up` |
| [`main.up`](./main.up) | Both (offline-safe demo) | End-to-end Hub resolver + cached safetensors decode | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/main.up` |

## Live Terminal Recordings (`termrec`)

### Llama (`HuggingFaceTB/SmolLM2-135M-Instruct`)
<img src="./termrec_llama_dark.svg#gh-dark-mode-only" width="680" alt="Llama HF Hub termrec recording" />
<img src="./termrec_llama_light.svg#gh-light-mode-only" width="680" alt="Llama HF Hub termrec recording" />

### Qwen (`Qwen/Qwen2.5-0.5B-Instruct`)
<img src="./termrec_qwen_dark.svg#gh-dark-mode-only" width="680" alt="Qwen HF Hub termrec recording" />
<img src="./termrec_qwen_light.svg#gh-light-mode-only" width="680" alt="Qwen HF Hub termrec recording" />

### Gemma 3 (`unsloth/gemma-3-270m-it`)
<img src="./termrec_gemma_dark.svg#gh-dark-mode-only" width="680" alt="Gemma 3 HF Hub termrec recording" />
<img src="./termrec_gemma_light.svg#gh-light-mode-only" width="680" alt="Gemma 3 HF Hub termrec recording" />

## Authentication for Gated Models

- **HuggingFace gated checkpoints** (such as `meta-llama/Llama-3.2-1B-Instruct` or `google/gemma-3-1b-it`):
  ```bash
  HF_TOKEN="hf_your_token" UP_ML_LLAMA_REPO="meta-llama/Llama-3.2-1B-Instruct" \
    up run -O3 examples/07_llm_hub_llama_qwen_gemma/llama_hf.up
  ```
- **Kaggle Models** (`google/gemma-3/transformers/gemma-3-1b-it`, `qwen-lm/qwen-3/transformers/0.6b`):
  ```bash
  KAGGLE_USERNAME="your_user" KAGGLE_KEY="your_api_key" \
    up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_kaggle.up
  ```
  (Or place credentials in `~/.kaggle/kaggle.json` — automatically parsed by `kaggleResolveCredentials`.)
