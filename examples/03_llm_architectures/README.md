# 03: Llama 3, Qwen 3 & Gemma 3 KV-Cache Decode

Decodes 24 autoregressive tokens from prompt IDs [1, 17, 42] using GQA, RoPE, KV-Cache, and Top-K/Top-P nucleus sampling across 3 LLM families.

## Core Code

```up
llamaCfg = llamaConfig(1024, 96, 256, 4, 4, 2)
qwenCfg  = qwenConfig(1024, 96, 256, 4, 4, 2, true)
gemmaCfg = gemmaConfig(1024, 96, 256, 4, 4, 2)

prompt = [1, 17, 42]
outLlama = llmGenerateSampled(LlmModel(llamaCfg, deviceCpu(), 11), prompt, 24, 0.7, 32, 0.90, 2026)
outQwen  = llmGenerateSampled(LlmModel(qwenCfg,  deviceCpu(), 17), prompt, 24, 0.7, 32, 0.90, 2026)
outGemma = llmGenerateSampled(LlmModel(gemmaCfg, deviceCpu(), 23), prompt, 24, 0.7, 32, 0.90, 2026)
```

## Run

```bash
up run -O3 examples/03_llm_architectures/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_light.svg">
  <img src="./termrec_dark.svg" width="680" alt="Llama 3, Qwen 3 & Gemma 3 KV-Cache Decode terminal recording">
</picture>

## Execution & Inference Output

Prompt [1, 17, 42] decodes 24 tokens with Top-K=32, Top-P=0.90, T=0.7 at 670-890 tok/s on CPU.

```text
prompt_ids=[1, 17, 42] decode_len=24 (top_k=32 top_p=0.90 temp=0.7)
llama3: tok_s=889.9 decoded=[737, 611, 12, 919, 125, 972, 989, 972, ...]
qwen3:  tok_s=824.4 decoded=[370, 883, 574, 126, 929, 575, 504, 39, ...]
gemma3: tok_s=671.8 decoded=[728, 355, 597, 313, 728, 541, 295, 357, ...]
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./llm_decode_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./llm_decode_light.svg">
  <img src="./llm_decode_dark.svg" width="640" alt="Llama 3, Qwen 3 & Gemma 3 KV-Cache Decode up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
