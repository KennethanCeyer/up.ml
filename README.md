<p align="center">
  <img src="./docs/assets/logo_dark.svg#gh-dark-mode-only" width="76" alt="up.ml logo" />
  <img src="./docs/assets/logo_light.svg#gh-light-mode-only" width="76" alt="up.ml logo" />
</p>

<h1 align="center">up.ml</h1>

<p align="center">
  Native machine learning, deep learning, Llama/Qwen/Gemma LLM inference, LoRA fine-tuning, reinforcement learning, and edge serving for <a href="https://uplang.dev">up</a>.
</p>

<p align="center">
  <a href="https://github.com/KennethanCeyer/up.ml/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/KennethanCeyer/up.ml/ci.yml?branch=main&style=flat&label=CI&labelColor=222222" alt="CI" /></a>
  <a href="https://github.com/KennethanCeyer/up.ml/releases"><img src="https://img.shields.io/github/v/release/KennethanCeyer/up.ml?style=flat&label=release&labelColor=222222&color=555555" alt="Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/KennethanCeyer/up.ml?style=flat&label=license&labelColor=222222&color=555555" alt="License" /></a>
  <a href="https://ml.uplang.dev"><img src="https://img.shields.io/badge/docs-ml.uplang.dev-555555?style=flat&labelColor=222222" alt="Docs" /></a>
</p>

<p align="center">
  <img src="./docs/assets/demo_dark.svg#gh-dark-mode-only" width="680" alt="up.ml demo" />
  <img src="./docs/assets/demo_light.svg#gh-light-mode-only" width="680" alt="up.ml demo" />
</p>

`up.ml` compiles directly to native machine code through LLVM 18 (`-O3`) with reverse-mode autograd, CNN/RNN/Transformer layers, HuggingFace safetensors and GGUF loaders, LoRA fine-tuning, RL, distributed collectives, INT8/INT4 edge serving, and scoped MPS, TPU, CUDA, ROCm, Vulkan, and XPU device contexts — with zero Python runtime overhead. Browse docs and interactive demos at [ml.uplang.dev](https://ml.uplang.dev).

## Installation

Install `up.ml` with [upkg](https://upkg.uplang.dev):

```bash
up pkg add up.ml
```

Or declare it in `upkg.toml` and run `up pkg install`:

```toml
[dependencies]
"up.ml" = "0.1.0"
```

## Quick Start

Train a 2-layer SiLU MLP with Huber loss, AdamW, and cosine warmup in `main.up`:

```up
import up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    fc1 = LinearLayer(eng, 4, 16)
    fc2 = LinearLayer(eng, 16, 1)
    params = List<Tensor>()
    params.extend(fc1.params())
    params.extend(fc2.params())

    opt = AdamWOptimizer(params, 0.025, 0.9, 0.999, 1e-8, 0.01)
    sched = CosineAnnealingScheduler(5, 40, 0.025, 0.002)

    xs = eng.makeTensor([4, 4], [1.0, 0.0, 0.5, -0.5, 0.0, 1.0, -0.5, 0.5, 1.0, 1.0, 0.2, 0.2, -1.0, 0.5, 0.0, 1.0], false)
    ys = eng.makeTensor([4, 1], [1.5, -0.5, 2.0, -1.0], false)

    firstLoss = 0.0
    lastLoss = 0.0
    for step in range(40) {
        eng.clearTape()
        opt.zeroGrad()
        loss = eng.huberLoss(fc2.forward(eng, eng.silu(fc1.forward(eng, xs))), ys, 1.0)
        if step == 0 { firstLoss = loss.item() }
        lastLoss = loss.item()
        eng.backward(loss)
        _ = clipGradNorm(params, 1.0)
        _ = sched.stepAdamW(opt)
        opt.step()
    }
    print("start_loss=" + formatFloat(firstLoss, 4), "final_loss=" + formatFloat(lastLoss, 4))
}
```

Run with optimization enabled:

```bash
up run -O3 main.up
```

## Architecture

`up.ml` layers a reverse-mode autograd tape, standard neural modules, packed BF16/INT8/INT4 LLM inference, LoRA/DPO/GRPO alignment, and an OpenAI-compatible edge serving engine into one standalone native binary:

![up.ml end-to-end architecture](./docs/assets/ml_architecture_dark.svg#gh-dark-mode-only)
![up.ml end-to-end architecture](./docs/assets/ml_architecture_light.svg#gh-light-mode-only)

<details>
<summary>LoRA low-rank adaptation and KV-Cache inference diagram</summary>

![LoRA and KV-Cache architecture](./docs/assets/lora_kvcache_dark.svg#gh-dark-mode-only)
![LoRA and KV-Cache architecture](./docs/assets/lora_kvcache_light.svg#gh-light-mode-only)

</details>

## Examples Showcase

Every demo lives in its own runnable folder under [examples/](./examples/README.md) with generated charts and verified stdout.

| Autograd MLP ([`01_autograd_mlp`](./examples/01_autograd_mlp/)) | LLM Decode ([`03_llm_architectures`](./examples/03_llm_architectures/)) |
| :---: | :---: |
| <img src="./examples/01_autograd_mlp/loss_curve_dark.svg#gh-dark-mode-only" width="420" alt="Autograd MLP loss curve" /><img src="./examples/01_autograd_mlp/loss_curve_light.svg#gh-light-mode-only" width="420" alt="Autograd MLP loss curve" /> | <img src="./examples/03_llm_architectures/llm_decode_dark.svg#gh-dark-mode-only" width="420" alt="Llama, Qwen, and Gemma KV-Cache decode" /><img src="./examples/03_llm_architectures/llm_decode_light.svg#gh-light-mode-only" width="420" alt="Llama, Qwen, and Gemma KV-Cache decode" /> |

| LoRA and RL ([`04_lora_and_rl`](./examples/04_lora_and_rl/)) | Edge Serving ([`06_edge_serving`](./examples/06_edge_serving/)) |
| :---: | :---: |
| <img src="./examples/04_lora_and_rl/lora_rl_dark.svg#gh-dark-mode-only" width="420" alt="LoRA convergence and RL" /><img src="./examples/04_lora_and_rl/lora_rl_light.svg#gh-light-mode-only" width="420" alt="LoRA convergence and RL" /> | <img src="./examples/06_edge_serving/quant_compression_dark.svg#gh-dark-mode-only" width="420" alt="INT8 and INT4 compression ratios" /><img src="./examples/06_edge_serving/quant_compression_light.svg#gh-light-mode-only" width="420" alt="INT8 and INT4 compression ratios" /> |

Additional folders: [CNN, LSTM, GRU, and Transformer](./examples/02_cnn_and_rnn/) and [Classical ML (PCA, KMeans, KNN)](./examples/05_classical_ml/). Explore all interactive case studies at [ml.uplang.dev/examples](https://ml.uplang.dev/examples).

## Benchmarks

> [!NOTE]
> **Benchmarking environment:** Collected on an isolated ephemeral **GCP `n2-standard-8` (Intel Ice Lake Xeon @ 2.60 GHz, 8 vCPU, 32 GiB RAM, Ubuntu 24.04 LTS)** with OS page caches dropped before every suite and identical FP64 checksums verified across C++20, Rust, Go, Java 21, and PyTorch 2.16.0+cpu ([CI run](https://github.com/KennethanCeyer/up/actions/runs/49846533007)).
>
> **Empirical validation posture:** Benchmarks reflect single-thread CPU kernel execution without external BLAS or GPU offloading. On large dense batched GEMMs, vendor BLAS/CUDA backends remain faster, while `up.ml` minimizes memory footprint (23.8 MB vs 410.5 MB RSS) and eliminates Python/interpreter overhead for edge and embedded inference. Please report workload findings via [issues](https://github.com/KennethanCeyer/up.ml/issues).

![up.ml GCP n2-standard-8 benchmarks](./docs/assets/bench_n2_dark.svg#gh-dark-mode-only)
![up.ml GCP n2-standard-8 benchmarks](./docs/assets/bench_n2_light.svg#gh-light-mode-only)

<details>
<summary>Full measured results table on GCP n2-standard-8 (median us / MB, lower is better)</summary>

| Kernel | `up.ml` (`-O3`) | PyTorch 2.16.0+cpu | C++20 (`-O3 native`) | Rust (`-O3 native`) | Go | Java 21 JIT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2-Layer MLP Step (Fwd + Bwd + AdamW) | **350.0 us** | 586.7 us | 297.4 us | 635.2 us | 1108.8 us | 622.9 us |
| INT8 Quantized GEMV (4x 512x512) | **496.0 us** | - | 1194.9 us | 1230.2 us | 1235.5 us | 1248.7 us |
| AdamW Parameter Sweep (65,536 FP64) | **210.0 us** | 184.6 us | 374.0 us | 384.2 us | 388.6 us | 189.7 us |
| RMSNorm + Causal Multi-Head Attention | **314.0 us** | - | 104.1 us | 183.2 us | 1189.1 us | 507.9 us |
| Peak Process RSS | **23.8 MB** | 410.5 MB | - | - | - | - |

</details>

## Documentation

| Guide | What it covers |
| --- | --- |
| [User Guide](./docs/GUIDE.md) | Reverse-mode tape lifecycle, neural layers, optimizers, HuggingFace/GGUF LLM inference, LoRA/DPO, RL, and edge serving |
| [Training & Fine-Tuning](./docs/guides/training_and_finetuning.md) | Gradient clipping, cosine annealing, LoRA rank/alpha selection, and weight merging |
| [LLM Architectures](./docs/guides/llm_architectures.md) | Llama 3, Qwen 2.5/3, and Gemma 2/3 GQA, RoPE, QK-Norm, SwiGLU/GeGLU, and KV-Cache decoding |
| [Reinforcement Learning](./docs/guides/reinforcement_learning.md) | DQN replay buffers, GAE, PPO clipping, and GRPO group-relative advantages |
| [Hardware Backends](./docs/guides/hardware_backends.md) | Scoped `DeviceContext` placement across CPU, CUDA, MPS, TPU, ROCm, Vulkan, and XPU |
| [Distributed Training](./docs/guides/distributed_training.md) | `ProcessGroup` collectives (`allReduceMean`, `broadcast`, `allGather`), DDP, and `ZeroShard` |
| [Edge Serving](./docs/guides/edge_serving.md) | INT8 per-channel & INT4 group-32 quantization, dynamic batching, and OpenAI SSE streaming |
| [API Reference](./docs/REFERENCE.md) | Complete module, class, method, and function signatures across `up.ml` |
| [Interactive Website](https://ml.uplang.dev) | Browser demos, benchmarks, and searchable API docs at [ml.uplang.dev](https://ml.uplang.dev) |

## License

Apache-2.0. See [LICENSE](./LICENSE).
