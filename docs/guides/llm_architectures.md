# LLM Architectures & External Hub Weight Loading (Llama, Qwen, Gemma)

`up.ml` implements three major open-weight decoder-only Transformer families with full KV-cache incremental decoding and native HuggingFace `safetensors`, `config.json`, `tokenizer.json`, `GGUF`, and external **HuggingFace Hub** (`up.ml.hub.huggingface`) & **Kaggle Models** (`up.ml.hub.kaggle`) loaders.

## Supported Model Families

| Family | Architectural Features | Config Factory | Runnable Hub Script |
| --- | --- | --- | --- |
| **Llama** (Llama 2 / 3 / 3.2, SmolLM2) | Pre-RMSNorm, RoPE, Grouped-Query Attention (GQA), SwiGLU MLP, optional tied embeddings | `llamaConfig(...)` / `loadLlmConfig(...)` | [`llama_hf.up`](../../examples/07_llm_hub_llama_qwen_gemma/llama_hf.up) |
| **Qwen** (Qwen 2 / 2.5 / 3) | Pre-RMSNorm (`1e-6`), RoPE (`theta=1e6`), GQA with QKV biases (Qwen 2/2.5) and QK-RMSNorm (Qwen 3), SwiGLU MLP | `qwenConfig(...)` / `loadLlmConfig(...)` | [`qwen_hf.up`](../../examples/07_llm_hub_llama_qwen_gemma/qwen_hf.up) |
| **Gemma** (Gemma 2 / 3) | `sqrt(hidden_size)` embedding scaling, `(1 + w)` RMSNorm, QK-Norm, pre & post attention/FFN norms, GeGLU (`gelu_tanh`), local (`10000`) + global (`1000000`) RoPE | `gemmaConfig(...)` / `loadLlmConfig(...)` | [`gemma_hf.up`](../../examples/07_llm_hub_llama_qwen_gemma/gemma_hf.up) / [`gemma_kaggle.up`](../../examples/07_llm_hub_llama_qwen_gemma/gemma_kaggle.up) |

## Loading Real Open-Weight Checkpoints Externally (Zero Weights in Git)

Use `up.ml.hub.huggingface` (`hfLoadCompactLlm`, `hfLoadTokenizer`) or `up.ml.hub.kaggle` (`kaggleLoadCompactLlm`, `kaggleLoadTokenizer`) so checkpoints are fetched on demand into `~/.cache/up.ml/` instead of stored in your repository:

```up no-run
import up.ml
import up.ml.hub.huggingface

func main() {
    repo = "HuggingFaceTB/SmolLM2-135M-Instruct" # or "Qwen/Qwen2.5-0.5B-Instruct" / "unsloth/gemma-3-270m-it"
    tk = hfLoadTokenizer(repo)
    model = hfLoadCompactLlm(repo, deviceAuto())

    prompt = "The capital of France is"
    ids = [model.cfg.bosTokenId]
    ids.extend(tk.encode(prompt))
    out = compactGenerateGreedy(model, ids, 12)
    print(prompt + tk.decode(out))
}
```

`CompactLlmModel` keeps `BF16` and `F32` weights in compact raw `Bytes` buffers and decodes `BF16` via a 64K-entry lookup table (`buildBf16Lut`) so 135M–500M parameter models fit in 270–975 MB RSS.

## Verified Real-Weight Runs (Linux x86_64, LLVM `-O3`, via `up.ml.hub.huggingface`)

| Checkpoint | Arch | Vocab | Peak RSS | Generated Continuation | Recording |
| --- | --- | ---: | ---: | --- | --- |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `llama` (30L) | 49,152 | 273.4 MB | `"The capital of France is the city of Paris, a city of 2"` | [`termrec_llama`](../../examples/07_llm_hub_llama_qwen_gemma/README.md) |
| `Qwen/Qwen2.5-0.5B-Instruct` | `qwen2` (24L) | 151,936 | 975.4 MB | `"The capital of France is Paris. It is the largest city in"` | [`termrec_qwen`](../../examples/07_llm_hub_llama_qwen_gemma/README.md) |
| `unsloth/gemma-3-270m-it` | `gemma3_text` (18L) | 262,144 | 569.4 MB | Full 18-layer BF16 Gemma 3 KV-Cache decode | [`termrec_gemma`](../../examples/07_llm_hub_llama_qwen_gemma/README.md) |
