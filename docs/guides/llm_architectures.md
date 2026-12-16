# LLM Architectures & HuggingFace Weight Loading

`up.ml` implements three major open-weight decoder-only Transformer families with full KV-cache incremental decoding and native HuggingFace `safetensors`, `config.json`, `tokenizer.json`, and `GGUF` loaders.

## Supported Model Families

| Family | Architectural Features | Config Factory |
| --- | --- | --- |
| **Llama** (Llama 2 / 3, SmolLM2) | Pre-RMSNorm, RoPE, Grouped-Query Attention (GQA), SwiGLU MLP, optional tied embeddings | `llamaConfig(...)` / `loadLlmConfig(...)` |
| **Qwen** (Qwen2 / 2.5 / 3) | Pre-RMSNorm (`1e-6`), RoPE (`theta=1e6`), GQA with QKV biases (Qwen2/2.5) and QK-RMSNorm (Qwen3), SwiGLU MLP | `qwenConfig(...)` / `loadLlmConfig(...)` |
| **Gemma** (Gemma 2 / 3) | `sqrt(hidden_size)` embedding scaling, `(1 + w)` RMSNorm, QK-Norm, pre & post attention/FFN norms, GeGLU (`gelu_tanh`), sliding-window local RoPE (`10000`) + global RoPE (`1000000`) | `gemmaConfig(...)` / `loadLlmConfig(...)` |

## Loading Real HuggingFace Checkpoints

Download any compatible HuggingFace directory containing `config.json`, `tokenizer.json`, and `model.safetensors`, then run directly with `loadCompactLlm`:

```up no-run
import up.ml

func main() {
    dir = "./smollm2-135m"
    tk = loadHfTokenizer(dir + "/tokenizer.json")
    model = loadCompactLlm(dir, deviceAuto())

    prompt = "The capital of France is"
    ids = [model.cfg.bosTokenId]
    ids.extend(tk.encode(prompt))
    out = compactGenerateGreedy(model, ids, 16)
    print(prompt + tk.decode(out))
}
```

`CompactLlmModel` keeps `BF16` and `F32` weights in compact raw `Bytes` buffers and decodes `BF16` via a 64K-entry lookup table (`buildBf16Lut`) so 135M–500M parameter models fit in 270–975 MB RSS.

## Verified Real-Weight Runs (Linux x86_64, 2 vCPU, LLVM `-O3`)

| Checkpoint | Arch | Load Time | Peak RSS | Speed | Generated Continuation |
| --- | --- | ---: | ---: | ---: | --- |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `llama` | 8.2 s | 273.4 MB | 0.31 tok/s | `"The capital of France is the city of Paris, a city of"` |
| `unsloth/gemma-3-270m-it` | `gemma3_text` | 11.6 s | 569.4 MB | 0.16 tok/s | 18-layer BF16 forward pass (262K vocab) |
| `Qwen/Qwen2.5-0.5B-Instruct` | `qwen2` | 19.4 s | 975.4 MB | 0.08 tok/s | `"The capital of France is Paris.\" is a ______"` |
