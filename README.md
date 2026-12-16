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

`up.ml` compiles directly to native machine code through LLVM O3 with no Python interpreter or external C++ runtime required. It bundles 12 modules covering tensors and reverse-mode autograd, neural network layers, optimizers, classical ML, HuggingFace safetensors and GGUF weight loading, LoRA fine-tuning, reinforcement learning, distributed collectives, and INT8/INT4 edge serving.

## Architecture

<p align="center">
  <img src="./docs/assets/ml_architecture_dark.svg#gh-dark-mode-only" width="840" alt="up.ml end-to-end architecture" />
  <img src="./docs/assets/ml_architecture_light.svg#gh-light-mode-only" width="840" alt="up.ml end-to-end architecture" />
</p>

## Installation

Install `up.ml` via [upkg](https://upkg.uplang.dev) (requires the [up](https://uplang.dev) toolchain):

```bash
up pkg add up.ml
```

Or declare `up.ml` directly in your project's `upkg.toml`:

```toml
[package]
name = "my-ml-app"
version = "0.1.0"
entry = "src/main.up"

[dependencies]
"up.ml" = "0.1.0"
```

Then import it in your `up` source files:

```up
import up.ml

func main() {
    print("up.ml " + upMlVersion())
}
```

## Quick Start

### Autograd Training with Huber Loss and Cosine Warmup

```up
import up.ml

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
import up.ml

func main() {
    cfg = qwenConfig(2048, 128, 384, 4, 4, 2, true)
    model = LlmModel(cfg, deviceCpu(), 17)
    outIds = llmGenerateSampled(model, [1, 42, 99], 16, 0.7, 40, 0.90, 2025)
    print("generated_tokens=" + str(len(outIds)))
}
```

### Classical ML and Edge Serving Telemetry

```up
import up.ml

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

## Capabilities

| Capability | `up.ml` | PyTorch | scikit-learn | Rust `candle` | `llama.cpp` |
| --- | --- | --- | --- | --- | --- |
| Reverse-mode autograd | Built-in tape engine | Built-in | No | Built-in | Inference only |
| NN layers (MHA, SwiGLU, BN, Conv1d/2d, Dropout) | Built-in (`nn.up`) | Built-in | MLP only | Built-in | Transformer only |
| Classical ML (PCA, KMeans, KNN, DataLoader, F1) | Built-in (`regression.up`) | External | Built-in | External | No |
| Llama / Qwen / Gemma KV-Cache + Top-K/Top-P | Built-in (`llm.up`) | External | No | Examples | Built-in |
| LoRA, DPO, PPO, GRPO, DQN + ReplayBuffer | Built-in (`finetune.up`, `rl.up`) | External | No | External | LoRA apply only |
| INT8/INT4 + OpenAI SSE + Batch Queue Telemetry | Built-in (`serving.up`) | External | No | GGUF quant | Built-in |
| Single native binary (zero Python runtime) | Yes (LLVM O3) | No | No | Yes | Yes |

## Supported LLM Architectures

| Model Family | Normalization | Activation | Attention and RoPE | 4 Layer Decode (LLVM O3) |
| --- | --- | --- | --- | --- |
| Llama 3 | Pre-norm RMSNorm | SwiGLU | GQA, RoPE theta 500000 | 578.5 tok/s (1.73 ms/tok) |
| Qwen 2 / 2.5 / 3 | Pre-norm RMSNorm | SwiGLU | GQA, QK-Norm (Qwen 3), RoPE 1000000 | 571.3 tok/s (1.75 ms/tok) |
| Gemma 2 / 3 | Pre and Post RMSNorm (+1) | GeGLU | GQA, QK-Norm, local and global RoPE | 576.5 tok/s (1.73 ms/tok) |

## Benchmarks

Measured on Intel Xeon CPU @ 2.20GHz (4 cores, Linux x64) with full production optimizations across all languages (C++20 `-O3 -march=native`, Rust `-C opt-level=3 -C target-cpu=native`, Go 1.23, Java 21 JIT with warmup) and identical FP64 checksums.

### Cross-Language Comparison (Median Latency in Microseconds, Lower is Faster)

| Kernel | `up.ml` (`-O3`) | C++20 (`-O3 -march=native`) | Rust (`-O3 native`) | Go 1.23 | Java 21 JIT |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT8 Quantized GEMV (4x 512x512) | **851.0 us** | 1471.7 us (1.73x) | 1515.5 us (1.78x) | 1530.0 us (1.80x) | 1465.8 us (1.72x) |
| AdamW Parameter Sweep (65,536 FP64) | **269.0 us** | 515.0 us (1.91x) | 593.2 us (2.21x) | 688.9 us (2.56x) | 220.8 us (0.82x) |
| 2 Layer MLP Step (Fwd + Bwd + AdamW) | **641.0 us** | 363.3 us (0.57x) | 882.9 us (1.38x) | 1401.0 us (2.19x) | 744.0 us (1.16x) |
| RMSNorm + Causal Multi-Head Attention | **584.0 us** | 154.0 us (0.26x) | 259.0 us (0.44x) | 1356.6 us (2.32x) | 704.5 us (1.21x) |

### Workload Summary vs Python 3.12

| Workload | Input | up.ml (-O3) | Python 3.12 | Speedup |
| --- | --- | ---: | ---: | ---: |
| Autograd Matmul + GELU | 64x64 matmul, GELU, mean, backward | 3.13 ms/step | 475.86 ms/step | 152.0x |
| MLP Train Step (AdamW) | Batch 16, 64 to 128 to 64, ReLU, MSE | 1.77 ms/step | 285.16 ms/step | 161.1x |
| Llama 3 Forward Decode | 4 layer, dim 128, vocab 2048, GQA 4:2 | 4.56 ms/tok (219.1 tok/s) | 230.87 ms/tok | 50.6x |
| Edge Serving (INT8 + SSE) | 256x256 INT8 matvec, JSON, SSE delta | 109.63 us/req (9122 req/s) | 12079.1 us/req | 110.2x |

Peak process RSS is 23.79 MB for `up.ml` compared to 52.12 MB for Python 3.12. On a 256x256 linear layer, INT8 reaches 3.94x compression (0.000000 MSE) and group-32 INT4 reaches 6.40x compression (6.2e-7 MSE). Interactive charts and the browser playground are available at [ml.uplang.dev](https://ml.uplang.dev).

## Documentation

| Resource | Link |
| --- | --- |
| User Guide | [docs/GUIDE.md](./docs/GUIDE.md) |
| API Reference | [docs/REFERENCE.md](./docs/REFERENCE.md) |
| Installation Guide | [ml.uplang.dev/docs/install](https://ml.uplang.dev/docs/install) |
| Interactive Playground | [ml.uplang.dev/playground](https://ml.uplang.dev/playground) |
| Interactive Benchmarks | [ml.uplang.dev/benchmarks](https://ml.uplang.dev/benchmarks) |

## Contributing

To run the test suite from a local checkout:

```bash
up test tests/
```

## License

Apache-2.0. See [LICENSE](./LICENSE).
