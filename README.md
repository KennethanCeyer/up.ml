<p align="center">
  <img src="./docs/assets/logo_dark.svg#gh-dark-mode-only" width="440" alt="up.ml logo" />
  <img src="./docs/assets/logo_light.svg#gh-light-mode-only" width="440" alt="up.ml logo" />
</p>

<p align="center">
  Native machine learning and deep learning library for <a href="https://uplang.dev">up</a> with reverse-mode autograd, neural networks, classical ML, Llama, Qwen, and Gemma inference, LoRA fine-tuning, reinforcement learning, distributed collectives, and quantized edge serving.
</p>

<p align="center">
  <a href="https://github.com/KennethanCeyer/up.ml/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/KennethanCeyer/up.ml/ci.yml?branch=main&style=flat&label=CI&labelColor=222222" alt="CI" /></a>
  <a href="https://github.com/KennethanCeyer/up.ml/releases"><img src="https://img.shields.io/github/v/release/KennethanCeyer/up.ml?style=flat&label=release&labelColor=222222&color=555555" alt="Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/KennethanCeyer/up.ml?style=flat&label=license&labelColor=222222&color=555555" alt="License" /></a>
  <a href="https://ml.uplang.dev"><img src="https://img.shields.io/badge/docs-live-555555?style=flat&labelColor=222222" alt="Live Docs" /></a>
</p>

![up.ml terminal demo](./docs/assets/demo_dark.svg#gh-dark-mode-only)
![up.ml terminal demo](./docs/assets/demo_light.svg#gh-light-mode-only)

`up.ml` compiles directly to native machine code through LLVM O3 without requiring Python or external C++ runtimes. Every public API across all 12 modules in `src/` (324 symbols total) carries `##` docstrings verified at 100 percent coverage in CI, backed by 96.4 percent line test coverage and 0 leaked bytes.

## Architecture

<p align="center">
  <img src="./docs/assets/ml_architecture_dark.svg#gh-dark-mode-only" width="840" alt="up.ml end-to-end architecture" />
  <img src="./docs/assets/ml_architecture_light.svg#gh-light-mode-only" width="840" alt="up.ml end-to-end architecture" />
</p>

## Installation

Install the standalone `up` v0.2.0+ compiler for your platform first, then add `up.ml` to your project.

| Platform | Install `up` Command | Compiler Backend |
| --- | --- | --- |
| Linux (`x86_64`, `arm64`) | `curl -fsSL https://raw.githubusercontent.com/KennethanCeyer/up/main/install.sh \| sh` | Embedded libLLVM 18 and lld |
| macOS (Apple Silicon, Intel) | `curl -fsSL https://raw.githubusercontent.com/KennethanCeyer/up/main/install.sh \| sh` | Native driver (install Zig 0.13.0 if prompted) |
| Windows (`x86_64` PowerShell) | `irm https://raw.githubusercontent.com/KennethanCeyer/up/main/install.ps1 \| iex` | Embedded libLLVM 18 and lld |

Add `up.ml` with `upkg` or declare it in `upkg.toml`:

```bash
up pkg add up.ml
```

```toml
[package]
name = "my-ml-app"
version = "0.1.0"
entry = "src/main.up"

[dependencies]
"up.ml" = "0.1.0"
```

Verify the installation by running the full test suite and 95 percent coverage gate:

```bash
up test --coverage --min-coverage 95 --no-cache tests/
# Expected stdout:
# up test: PASS coverage 96.4% >= 95.0%
# up test: 5 passed, 0 failed
```

### Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `up: command not found` | `~/.local/bin` is missing from `PATH` | Export `PATH="$HOME/.local/bin:$PATH"` and reopen your terminal |
| macOS `zig cc` not found | `up` 0.2.0 macOS binary uses the driver backend | Install Zig 0.13.0 (`brew install zig`) and verify `zig version` |
| Slow benchmark timing | Compiled at default `-O0` | Pass `-O3` (`up build -O3`) for LLVM auto-vectorization and inlining |
| High RAM on large BF16 checkpoints | Expanding full FP64 weight tensors | Use `loadCompactLlm` to stream raw BF16 buffers with lookup-table matvec |

## Quick Start

### Autograd Training with Huber Loss and Cosine Warmup

```up
import mod

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    fc1 = LinearLayer(eng, 4, 16)
    fc2 = LinearLayer(eng, 16, 1)
    params = List<Tensor>()
    params.extend(fc1.params())
    params.extend(fc2.params())

    opt = AdamWOptimizer(params, 0.02, 0.9, 0.999, 1e-8, 0.01)
    sched = CosineAnnealingScheduler(5, 40, 0.02, 0.002)

    xs = eng.makeTensor([4, 4], [
        1.0, 0.0, 0.5, -0.5,
        0.0, 1.0, -0.5, 0.5,
        1.0, 1.0, 0.2, 0.2,
       -1.0, 0.5, 0.0, 1.0
    ], false)
    ys = eng.makeTensor([4, 1], [1.5, -0.5, 2.0, -1.0], false)

    firstLoss = 0.0
    lastLoss = 0.0
    for step in range(40) {
        eng.clearTape()
        opt.zeroGrad()
        h = eng.silu(fc1.forward(eng, xs))
        pred = fc2.forward(eng, h)
        loss = eng.huberLoss(pred, ys, 1.0)
        if step == 0 { firstLoss = loss.item() }
        lastLoss = loss.item()
        eng.backward(loss)
        _ = clipGradNorm(params, 1.0)
        _ = sched.stepAdamW(opt)
        opt.step()
    }
    print("start_loss=" + formatFloat(firstLoss, 4))
    print("final_loss=" + formatFloat(lastLoss, 4))
}
```

### LLM Inference, Top-K/Top-P Sampling, and LoRA

<p align="center">
  <img src="./docs/assets/lora_kvcache_dark.svg#gh-dark-mode-only" width="840" alt="LoRA adapter and KV-Cache decode flow" />
  <img src="./docs/assets/lora_kvcache_light.svg#gh-light-mode-only" width="840" alt="LoRA adapter and KV-Cache decode flow" />
</p>

`CompactLlmModel` loads Llama 3, Qwen2/2.5/3, and Gemma2/3 checkpoints directly from `config.json`, `model.safetensors` (BF16 or F32), and `tokenizer.json`, while `llmGenerateSampled` provides incremental KV-Cache decoding with temperature, top-k, and top-p nucleus filtering:

```up
import mod

func main() {
    cfg = qwenConfig(2048, 128, 384, 4, 4, 2, true)
    model = LlmModel(cfg, deviceCpu(), 17)
    outIds = llmGenerateSampled(model, [1, 42, 99], 16, 0.7, 40, 0.90, 2025)
    print("generated_tokens=" + str(len(outIds)))
}
```

### Classical ML and Edge Serving Telemetry

```up
import mod

func main() {
    xs = [[0.0, 0.1], [0.2, 0.0], [0.1, 0.2], [4.9, 5.1], [5.2, 4.8], [5.0, 5.0]]
    ys = [0, 0, 0, 1, 1, 1]

    pca = Pca(1)
    pca.fit(xs, 30)
    knn = KnnClassifier(3)
    knn.fit(xs, ys)
    preds = knn.predict(xs)
    print("accuracy=" + formatFloat(accuracyScore(ys, preds), 2) + " f1=" + formatFloat(f1Score(ys, preds, 1), 2))

    srv = EdgeServingEngine("llama-3.2-1b-int4", 8192)
    queue = BatchInferenceQueue(4)
    queue.enqueue("req-1", "Summarize KV-Cache")
    resps = queue.flushBatch(srv, 116.2)
    print("flushed=" + str(len(resps)) + " p95_us=" + formatFloat(queue.telemetry.p95Us(), 1))
}
```

## Feature Parity Matrix

| Capability | `up.ml` | PyTorch | scikit-learn | Rust `candle` | `llama.cpp` |
| --- | --- | --- | --- | --- | --- |
| Reverse-mode autograd | Built-in tape engine | Built-in | No | Built-in | Inference only |
| NN layers (MHA, SwiGLU, BN, Conv1d/2d, Dropout) | Built-in (`nn.up`) | Built-in | MLP only | Built-in | Transformer only |
| Classical ML (PCA, KMeans, KNN, DataLoader, F1) | Built-in (`regression.up`) | External | Built-in | External | No |
| Llama / Qwen / Gemma KV-Cache + Top-K/Top-P | Built-in (`llm.up`) | External | No | Examples | Built-in |
| LoRA, DPO, PPO, GRPO, DQN + ReplayBuffer | Built-in (`finetune.up`, `rl.up`) | External | No | External | LoRA apply only |
| INT8/INT4 + OpenAI SSE + Batch Queue Telemetry | Built-in (`serving.up`) | External | No | GGUF quant | Built-in |
| Single native binary (zero Python runtime) | Yes (LLVM O3) | No | No | Yes | Yes |

## Architecture and Model Support

| Model Family | Normalization | Activation | Attention and RoPE | 4 Layer Decode (LLVM O3) |
| --- | --- | --- | --- | --- |
| Llama 3 | Pre-norm RMSNorm | SwiGLU | GQA, RoPE theta 500000 | 578.5 tok/s (1.73 ms/tok) |
| Qwen 2 / 2.5 / 3 | Pre-norm RMSNorm | SwiGLU | GQA, QK-Norm (Qwen 3), RoPE 1000000 | 571.3 tok/s (1.75 ms/tok) |
| Gemma 2 / 3 | Pre and Post RMSNorm (+1) | GeGLU | GQA, QK-Norm, local and global RoPE | 576.5 tok/s (1.73 ms/tok) |

## Benchmarks

All numbers below are reproducible measurements generated by `node benchmarks/run_benchmarks.mjs` into [benchmarks/results.json](./benchmarks/results.json). Measured on Intel Xeon CPU @ 2.20GHz (4 cores, Linux x64) compiling `up.ml` with `up 0.2.0` (`up build -O3`, embedded libLLVM 18) against Python 3.12.3 pure stdlib (NumPy and PyTorch are not installed on the benchmark host).

| Workload | Input | up.ml (-O3) | Python 3.12 Baseline | Speedup |
| --- | --- | ---: | ---: | ---: |
| Autograd Matmul + GELU | 64x64 matmul, GELU, mean, backward | 3.87 ms/step | 115.30 ms/step | 29.8x |
| MLP Train Step (AdamW) | Batch 16, 64 to 128 to 64, ReLU, MSE | 2.98 ms/step | 69.44 ms/step | 23.3x |
| Transformer Block Step | Seq 16, dim 32, ffDim 64, AdamW | 2.40 ms/step | Not run | N/A |
| Llama 3 Forward Decode | 4 layer, dim 128, vocab 2048, GQA 4:2 | 1.73 ms/tok (578.5 tok/s) | 77.41 ms/tok | 44.8x |
| Qwen 3 Forward Decode | 4 layer, dim 128, QK-Norm, GQA 4:2 | 1.75 ms/tok (571.3 tok/s) | Not run | N/A |
| Gemma 3 Forward Decode | 4 layer, dim 128, GeGLU, post-norms | 1.73 ms/tok (576.5 tok/s) | Not run | N/A |
| LoRA Fine-Tuning (r=8) | 128x128 Linear (2048 vs 16384 params) | 0.47 ms/step | 1.24 ms/step (full up.ml) | 2.64x |
| Edge Serving (INT8 + SSE) | 256x256 INT8 matvec, JSON, SSE delta | 116.18 us/req (8607 req/s) | 6996.42 us/req | 60.2x |

Peak benchmark process RSS is 23.79 MB for `up.ml` versus 52.12 MB for Python 3.12. On a 256x256 linear projection, INT8 achieves 3.94x compression (0.000000 MSE) and group-32 INT4 achieves 6.40x compression (6.2e-7 MSE). Interactive charts and the browser ML lab live at [ml.uplang.dev](https://ml.uplang.dev).

## Modules and Documentation

All 324 public APIs are documented in [docs/REFERENCE.md](./docs/REFERENCE.md) (generated automatically from `src/*.up` docstrings via `node scripts/gen-docs.mjs`).

| Area | Documentation |
| --- | --- |
| User Guide | [docs/GUIDE.md](./docs/GUIDE.md) |
| API Reference (100 percent coverage) | [docs/REFERENCE.md](./docs/REFERENCE.md) |
| Installation Guide | [ml.uplang.dev/docs/install](https://ml.uplang.dev/docs/install) |
| Interactive ML, LLM, and Quantization Lab | [ml.uplang.dev/playground](https://ml.uplang.dev/playground) |
| Interactive Benchmarks | [ml.uplang.dev/benchmarks](https://ml.uplang.dev/benchmarks) |

## License

Apache-2.0. See [LICENSE](./LICENSE).
