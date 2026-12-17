# 03: Micro-LLM Architecture Decode (0.5M Random Init)

Exercises Llama 3 (SwiGLU), Qwen 3 (QK-Norm), and Gemma 3 (GeGLU) KV-Cache decoders on a 0.50M-parameter micro-config (4L, d=96, V=1024, random FP32 weights). Real 135M-500M open-weight checkpoints run in example 07.

## Core Code

```up
import { LlmModel, deviceCpu, gemmaConfig, llamaConfig, llmGenerateSampled, qwenConfig } from up.ml

func main() {
    # Micro-config: 4 layers, hidden=96, inter=256, vocab=1024 (~0.50M random FP32 params)
    llamaCfg = llamaConfig(1024, 96, 256, 4, 4, 2)
    qwenCfg  = qwenConfig(1024, 96, 256, 4, 4, 2, true)
    gemmaCfg = gemmaConfig(1024, 96, 256, 4, 4, 2)

    prompt = [1, 17, 42]
    outLlama = llmGenerateSampled(LlmModel(llamaCfg, deviceCpu(), 11), prompt, 24, 0.7, 32, 0.90, 2026)
    outQwen  = llmGenerateSampled(LlmModel(qwenCfg,  deviceCpu(), 17), prompt, 24, 0.7, 32, 0.90, 2026)
    outGemma = llmGenerateSampled(LlmModel(gemmaCfg, deviceCpu(), 23), prompt, 24, 0.7, 32, 0.90, 2026)
    print("decoded:", len(outLlama), len(outQwen), len(outGemma))
}
```

## Run

```bash
up run -O3 examples/03_llm_architectures/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_light.svg">
  <img src="./termrec_dark.svg" width="680" alt="Micro-LLM Architecture Decode (0.5M Random Init) terminal recording">
</picture>

## Execution & Inference Output

Micro-config (504,672 random params, 4L d=96 V=1024) decodes 24 tokens with Top-K=32, Top-P=0.90, T=0.7. For real 135M-500M HF CPU speeds (0.16-0.28 tok/s), see example 07.

```text
config=micro_4L_d96_V1024 params=504672 init=random_fp32 prompt=[1, 17, 42] decode_len=24
llama3_arch: ms_tok=1.63 (615.1 tok/s) ids=[737, 611, 12, 919, 125, 972, 989, 972, ...]
qwen3_arch:  ms_tok=1.56 (639.6 tok/s) ids=[370, 883, 574, 126, 929, 575, 504, 39, ...]
gemma3_arch: ms_tok=1.49 (672.4 tok/s) ids=[728, 355, 597, 313, 728, 541, 295, 357, ...]
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./llm_decode_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./llm_decode_light.svg">
  <img src="./llm_decode_dark.svg" width="640" alt="Micro-LLM Architecture Decode (0.5M Random Init) up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
