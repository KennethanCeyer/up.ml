<p align="center">
  <img src="./docs/assets/logo_dark.svg#gh-dark-mode-only" width="440" alt="up.ml logo" />
  <img src="./docs/assets/logo_light.svg#gh-light-mode-only" width="440" alt="up.ml logo" />
</p>

<p align="center">
  Native machine learning, deep learning, Llama, Qwen, and Gemma LLM inference, LoRA, RL, and edge serving for <a href="https://uplang.dev">up</a>.
</p>

<p align="center">
  <a href="https://github.com/KennethanCeyer/up.ml/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/KennethanCeyer/up.ml/ci.yml?branch=main&style=flat&label=CI&labelColor=222222" alt="CI" /></a>
  <a href="https://github.com/KennethanCeyer/up.ml/releases"><img src="https://img.shields.io/github/v/release/KennethanCeyer/up.ml?style=flat&label=release&labelColor=222222&color=555555" alt="Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/KennethanCeyer/up.ml?style=flat&label=license&labelColor=222222&color=555555" alt="License" /></a>
  <a href="https://ml.uplang.dev"><img src="https://img.shields.io/badge/docs-live-555555?style=flat&labelColor=222222" alt="Live Docs" /></a>
</p>

![up.ml demo](./docs/assets/demo_dark.svg#gh-dark-mode-only)
![up.ml demo](./docs/assets/demo_light.svg#gh-light-mode-only)

`up.ml` compiles directly to native machine code through LLVM 18 (`-O3`) with reverse-mode autograd, CNN/RNN/Transformer layers, HuggingFace safetensors and GGUF loaders, LoRA fine-tuning, RL, distributed collectives, INT8/INT4 edge serving, and scoped MPS, TPU, CUDA, ROCm, Vulkan, and XPU device contexts. Browse docs and interactive demos at [ml.uplang.dev](https://ml.uplang.dev).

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

Train a 2 layer SiLU MLP with Huber loss, AdamW, and cosine warmup in `main.up`:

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

## Examples Showcase

Every demo lives in its own runnable folder under [examples/](./examples/README.md) with generated charts and stdout.

| Autograd MLP ([`01_autograd_mlp`](./examples/01_autograd_mlp/)) | LLM Decode ([`03_llm_architectures`](./examples/03_llm_architectures/)) |
| :---: | :---: |
| <img src="./examples/01_autograd_mlp/loss_curve_dark.svg#gh-dark-mode-only" width="400" alt="Autograd MLP loss curve" /><img src="./examples/01_autograd_mlp/loss_curve_light.svg#gh-light-mode-only" width="400" alt="Autograd MLP loss curve" /> | <img src="./examples/03_llm_architectures/llm_decode_dark.svg#gh-dark-mode-only" width="400" alt="Llama, Qwen, and Gemma KV-Cache decode" /><img src="./examples/03_llm_architectures/llm_decode_light.svg#gh-light-mode-only" width="400" alt="Llama, Qwen, and Gemma KV-Cache decode" /> |

| LoRA and RL ([`04_lora_and_rl`](./examples/04_lora_and_rl/)) | Edge Serving ([`06_edge_serving`](./examples/06_edge_serving/)) |
| :---: | :---: |
| <img src="./examples/04_lora_and_rl/lora_rl_dark.svg#gh-dark-mode-only" width="400" alt="LoRA convergence and RL" /><img src="./examples/04_lora_and_rl/lora_rl_light.svg#gh-light-mode-only" width="400" alt="LoRA convergence and RL" /> | <img src="./examples/06_edge_serving/quant_compression_dark.svg#gh-dark-mode-only" width="400" alt="INT8 and INT4 compression ratios" /><img src="./examples/06_edge_serving/quant_compression_light.svg#gh-light-mode-only" width="400" alt="INT8 and INT4 compression ratios" /> |

Additional folders: [CNN, LSTM, GRU, and Transformer](./examples/02_cnn_and_rnn/) and [Classical ML (PCA, KMeans, KNN)](./examples/05_classical_ml/). Explore all interactive case studies at [ml.uplang.dev/examples](https://ml.uplang.dev/examples).

## Benchmarks

Measured on an isolated ephemeral GCP `n2-standard-8` VM (Intel Ice Lake Xeon 2.60GHz, 8 vCPU, 32 GB RAM, Ubuntu 24.04) with verified FP64 checksums across C++20, Rust, Go, Java 21, and PyTorch 2.16.0+cpu ([CI run](https://github.com/KennethanCeyer/up/actions/runs/49846533007)).

<p align="center">
  <img src="./docs/assets/bench_n2_dark.svg#gh-dark-mode-only" width="820" alt="up.ml GCP n2-standard-8 benchmarks" />
  <img src="./docs/assets/bench_n2_light.svg#gh-light-mode-only" width="820" alt="up.ml GCP n2-standard-8 benchmarks" />
</p>

<details>
<summary><strong>Full Measured Results on GCP n2-standard-8</strong> (median us, lower is better)</summary>

| Kernel | `up.ml` (`-O3`) | PyTorch 2.16.0+cpu | C++20 (`-O3 native`) | Rust (`-O3 native`) | Go | Java 21 JIT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 Layer MLP Step (Fwd + Bwd + AdamW) | **350.0 us** | 586.7 us | 297.4 us | 635.2 us | 1108.8 us | 622.9 us |
| INT8 Quantized GEMV (4x 512x512) | **496.0 us** | - | 1194.9 us | 1230.2 us | 1235.5 us | 1248.7 us |
| AdamW Parameter Sweep (65,536 FP64) | **210.0 us** | 184.6 us | 374.0 us | 384.2 us | 388.6 us | 189.7 us |
| RMSNorm + Causal Multi-Head Attention | **314.0 us** | - | 104.1 us | 183.2 us | 1189.1 us | 507.9 us |
| Peak Process RSS | **23.8 MB** | 410.5 MB | - | - | - | - |

</details>

## Documentation

| Resource | Link |
| --- | --- |
| Live Website | [ml.uplang.dev](https://ml.uplang.dev) |
| Examples Gallery | [examples/](./examples/README.md) |
| User Guide | [docs/GUIDE.md](./docs/GUIDE.md) |
| Topic Guides (LLM, Fine-Tuning, RL, Distributed, Edge, Backends) | [docs/guides/](./docs/guides/) |
| API Reference (100% Coverage) | [docs/REFERENCE.md](./docs/REFERENCE.md) |
| Interactive Benchmarks | [ml.uplang.dev/benchmarks](https://ml.uplang.dev/benchmarks) |

## License

Apache-2.0. See [LICENSE](./LICENSE).
