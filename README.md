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

`up.ml` compiles directly to native machine code through LLVM 18 (`-O3`) with **5 `up`-native architectural pillars**: **Type Receiver Extensions (`[float].toTensor()`, fluent N-D `Tensor` autograd)**, **Trailing-Block Scopes (`noGradScope { ... }`, `autocastScope("bf16") { ... }`, `sequential { ... }`)**, **multi-threaded `upflow` parallelism (`MlFlowPool`, `AsyncDataLoader`, parallel RL rollouts, async `.safetensors` checkpoints)**, **zero-intermediate `LazyTensor` fusion & JAX-style `jit`**, and **reactive `WatchScalar` / `.stream()` `ReactiveTrainer` telemetry**. It adds full **PyTorch `nn` + JAX (`grad`, `jacrev`, `jacfwd`, `vmap`, `scan`, `PyTree`, `PRNGKey`) parity**, a **native `.upgraph` model graph format with bidirectional ONNX Protobuf IR v9 conversion (up to 7.76x smaller than ONNX)**, **atomic `CheckpointManager` with FNV-64a resume**, **remote experiment tracking (`JSONL` / HTTP / MLflow / W&B) and standalone interactive HTML5 model artifact reports**, **external HuggingFace & Kaggle Model Hub loaders** for **Llama, Qwen, and Gemma**, **PEFT & LLM Alignment**, **RL**, **HPO**, **Distributed Parallelism**, and INT8/INT4 edge serving. Browse docs and interactive demos at [ml.uplang.dev](https://ml.uplang.dev) and see the full 1:1 parity matrix in [docs/jax_pytorch_parity.md](./docs/jax_pytorch_parity.md).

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

Train a 2-layer GELU MLP with fluent receiver extensions, declarative `sequential { ... }`, `AdamW`, `WarmupCosineLR`, and reactive `ReactiveTrainer` streams in `main.up`:

```up
import up.ml

func main() {
    model = sequential { s =>
        _ = s.add(Linear(4, 16, seed = 42).asModule())
             .add(siluModule())
             .add(Linear(16, 1, seed = 43).asModule())
    }
    opt = AdamW(model.parameters(), lr = 0.025, weightDecay = 0.01)
    sched = WarmupCosineLR(0.025, warmupSteps = 5, totalSteps = 40, minLr = 0.002)
    lossFn = HuberLoss(delta = 1.0)
    trainer = ReactiveTrainer().enableEarlyStopping(patience = 10).enableNanGuard()

    xs = [[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -0.5, 0.5], [1.0, 1.0, 0.2, 0.2], [-1.0, 0.5, 0.0, 1.0]].toTensor()
    ys = [[1.5], [-0.5], [2.0], [-1.0]].toTensor()

    firstLoss = 0.0
    lastLoss = 0.0
    for step in range(40) {
        lr = sched.step()
        opt.setLr(lr)
        opt.zeroGrad()
        loss = lossFn.forward(model.forward(xs), ys)
        if step == 0 { firstLoss = loss.item() }
        lastLoss = loss.item()
        loss.backward()
        gNorm = clipGradNorm(model.parameters(), 1.0)
        opt.step()
        trainer.recordStep(step, lastLoss, lr, gNorm)
        if trainer.shouldStop { break }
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

| LoRA and RL ([`04_lora_and_rl`](./examples/04_lora_and_rl/)) | `.upgraph` & ONNX Export ([`13_inference_and_graph_export`](./examples/13_inference_and_graph_export/)) |
| :---: | :---: |
| <img src="./examples/04_lora_and_rl/lora_rl_dark.svg#gh-dark-mode-only" width="420" alt="LoRA convergence and RL" /><img src="./examples/04_lora_and_rl/lora_rl_light.svg#gh-light-mode-only" width="420" alt="LoRA convergence and RL" /> | <img src="./examples/13_inference_and_graph_export/graph_formats_dark.svg#gh-dark-mode-only" width="420" alt=".upgraph vs ONNX vs Safetensors compression" /><img src="./examples/13_inference_and_graph_export/graph_formats_light.svg#gh-light-mode-only" width="420" alt=".upgraph vs ONNX vs Safetensors compression" /> |

| Checkpointing & Resume ([`12_checkpointing_and_resume`](./examples/12_checkpointing_and_resume/)) | Experiment Tracking & Web Report ([`14_experiment_tracking_and_report`](./examples/14_experiment_tracking_and_report/)) |
| :---: | :---: |
| <img src="./examples/12_checkpointing_and_resume/ckpt_resume_dark.svg#gh-dark-mode-only" width="420" alt="Atomic checkpointing and training resume" /><img src="./examples/12_checkpointing_and_resume/ckpt_resume_light.svg#gh-light-mode-only" width="420" alt="Atomic checkpointing and training resume" /> | <img src="./examples/14_experiment_tracking_and_report/tracking_report_dark.svg#gh-dark-mode-only" width="420" alt="Experiment tracking and HTML artifact report" /><img src="./examples/14_experiment_tracking_and_report/tracking_report_light.svg#gh-light-mode-only" width="420" alt="Experiment tracking and HTML artifact report" /> |

Additional folders: [CNN, LSTM, GRU, and Transformer](./examples/02_cnn_and_rnn/), [Classical ML (PCA, KMeans, KNN)](./examples/05_classical_ml/), [Edge Serving & INT8/INT4](./examples/06_edge_serving/), [Open-Weight LLM Hub (Llama/Qwen/Gemma)](./examples/07_llm_hub_llama_qwen_gemma/), [Live Progress Bar & Visualization](./examples/08_training_viz_and_progress/), [Expanded RL & LLM Alignment](./examples/09_rl_and_llm_alignment/), [Distributed Parallelism](./examples/10_distributed_parallelism/), and [Hyperparameter Optimization (HPO)](./examples/11_hpo_tuning/). Explore all 14 interactive case studies at [ml.uplang.dev/examples](https://ml.uplang.dev/examples).

## Open-Weight LLM Hub Examples (`termrec`)

Weights are fetched externally on demand into `~/.cache/up.ml/{huggingface,kaggle}` via `up.ml.hub.huggingface` and `up.ml.hub.kaggle` so zero `.safetensors` files bloat the repository.

<details>
<summary>Llama (<code>HuggingFaceTB/SmolLM2-135M-Instruct</code> via <code>up.ml.hub.huggingface</code>)</summary>

```bash
up run -O3 examples/07_llm_hub_llama_qwen_gemma/llama_hf.up
```

<img src="./examples/07_llm_hub_llama_qwen_gemma/termrec_llama_dark.svg#gh-dark-mode-only" width="680" alt="Llama HF Hub termrec recording" />
<img src="./examples/07_llm_hub_llama_qwen_gemma/termrec_llama_light.svg#gh-light-mode-only" width="680" alt="Llama HF Hub termrec recording" />

</details>

<details>
<summary>Qwen 2.5 (<code>Qwen/Qwen2.5-0.5B-Instruct</code> via <code>up.ml.hub.huggingface</code>)</summary>

```bash
up run -O3 examples/07_llm_hub_llama_qwen_gemma/qwen_hf.up
```

<img src="./examples/07_llm_hub_llama_qwen_gemma/termrec_qwen_dark.svg#gh-dark-mode-only" width="680" alt="Qwen HF Hub termrec recording" />
<img src="./examples/07_llm_hub_llama_qwen_gemma/termrec_qwen_light.svg#gh-light-mode-only" width="680" alt="Qwen HF Hub termrec recording" />

</details>

<details>
<summary>Gemma 3 (<code>unsloth/gemma-3-270m-it</code> via <code>up.ml.hub.huggingface</code> / <code>up.ml.hub.kaggle</code>)</summary>

```bash
up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_hf.up
# Or from Kaggle Models:
KAGGLE_USERNAME=... KAGGLE_KEY=... up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_kaggle.up
```

<img src="./examples/07_llm_hub_llama_qwen_gemma/termrec_gemma_dark.svg#gh-dark-mode-only" width="680" alt="Gemma 3 HF Hub termrec recording" />
<img src="./examples/07_llm_hub_llama_qwen_gemma/termrec_gemma_light.svg#gh-light-mode-only" width="680" alt="Gemma 3 HF Hub termrec recording" />

</details>

<details>
<summary>Live <code>for</code>-Loop Progress Bar Animation, ASCII Loss Chart &amp; <code>up.num</code> Interop</summary>

```bash
UP_ML_DEMO_ANIM=1 up run -O3 examples/08_training_viz_and_progress/main.up
```

<img src="./examples/08_training_viz_and_progress/termrec_progress_dark.svg#gh-dark-mode-only" width="680" alt="Live for-loop ProgressBar and ASCII chart recording" />
<img src="./examples/08_training_viz_and_progress/termrec_progress_light.svg#gh-light-mode-only" width="680" alt="Live for-loop ProgressBar and ASCII chart recording" />

</details>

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
| 2 Layer MLP Step (Fwd + Bwd + AdamW) | **350.0 us** | 586.7 us | 297.4 us | 635.2 us | 1108.8 us | 622.9 us |
| INT8 Quantized GEMV (4x 512x512) | **496.0 us** | - | 1194.9 us | 1230.2 us | 1235.5 us | 1248.7 us |
| AdamW Parameter Sweep (65,536 FP64) | **210.0 us** | 184.6 us | 374.0 us | 384.2 us | 388.6 us | 189.7 us |
| RMSNorm + Causal Multi-Head Attention | **314.0 us** | - | 104.1 us | 183.2 us | 1189.1 us | 507.9 us |
| Peak Process RSS | **23.8 MB** | 410.5 MB | - | - | - | - |

</details>

## Documentation

| Guide | What it covers |
| --- | --- |
| [User Guide](./docs/GUIDE.md) | Reverse-mode tape lifecycle, neural layers, optimizers, external Hub LLMs, PEFT/Alignment, RL, HPO, distributed parallelism, and visualization |
| [PyTorch Cross-Comparison & Migration](./docs/guides/pytorch_comparison.md) | Complete 12 pillar PyTorch User Guide parity matrix, honest architectural differences, and end-to-end training migration guide |
| [Autograd, Init, Optimizers & AMP (LaTeX)](./docs/guides/autograd_and_mechanics.md) | Mathematical LaTeX derivations and step-by-step code for VJP autograd, LogSumExp/BCE stability, `gradcheck`, Xavier/Kaiming init, AdamW, OneCycleLR, and `GradScaler` |
| [Model Hub (HuggingFace & Kaggle)](./docs/guides/model_hub.md) | `up.ml.hub.huggingface` & `up.ml.hub.kaggle` external weight fetching, caching, `HF_TOKEN`, and `kaggle.json` |
| [LLM Architectures](./docs/guides/llm_architectures.md) | Llama 3, Qwen 2.5/3, and Gemma 2/3 GQA, RoPE, QK-Norm, SwiGLU/GeGLU, KV-Cache decoding, and verified open-weight runs |
| [Training, PEFT & LLM Alignment](./docs/guides/training_and_finetuning.md) | LoRA, DoRA, QLoRA, SFT masking, Reward Models, RLHF/PPO KL control, DPO/cDPO, IPO, KTO, ORPO, SimPO, CPO, GRPO, DAPO, and Best-of-N |
| [Reinforcement Learning](./docs/guides/reinforcement_learning.md) | GridWorld/CartPole/Pendulum, Q-Learning, SARSA, Double DQN + PER, REINFORCE, A2C, PPO, TD3, SAC, and GRPO |
| [Hyperparameter Optimization (HPO)](./docs/guides/hpo.md) | `SearchSpace`, Grid, Random, TPE Bayesian, GP-UCB, `MedianPruner`, Successive Halving/ASHA, Hyperband, and PBT |
| [Distributed & Parallel Training](./docs/guides/distributed_training.md) | Collectives, DDP, ZeRO-1/2/3 FSDP, Megatron TP (Column/Row), PP (GPipe/1F1B), Ring CP, MoE EP, 3D `DeviceMesh`, and memory planner |
| [Visualization & Live Progress](./docs/guides/visualization_and_progress.md) | Live `for`-loop `ProgressBar` animation, sparklines, ASCII charts, confusion matrices, SVG/CSV export, and `up.num` `NdArrayView` interop |
| [Hardware Backends](./docs/guides/hardware_backends.md) | Scoped `DeviceContext` placement across CPU, CUDA, MPS, TPU, ROCm, Vulkan, and XPU |
| [Native Model Graph (`.upgraph`) & ONNX](./docs/guides/model_graph_and_onnx.md) | Symbolic shapes, `If`/`Loop` control flow, operator fusion, adaptive INT4/INT8/FP16/SparseCSR compression (up to 7.76x smaller than ONNX), and pure-`up` ONNX IR v9 import/export |
| [Checkpointing & Standalone Inference](./docs/guides/checkpointing_and_inference.md) | Atomic `CheckpointManager` (weights, optimizer states, LR, RNG seed, FNV-64a digests, best-K rotation) and zero-tape `GraphInferenceSession` |
| [Experiment Tracking & Web Model Artifacts](./docs/guides/experiment_tracking_and_artifacts.md) | Local JSONL + remote HTTP/MLflow/W&B telemetry sinks with offline fallback, verified `ArtifactRegistry`, and interactive single-file HTML5 training reports |
| [Edge Serving](./docs/guides/edge_serving.md) | INT8 per-channel & INT4 group-32 quantization, dynamic batching, and OpenAI SSE streaming |
| [API Reference](./docs/REFERENCE.md) | Complete module, class, method, and function signatures across `up.ml` (100% docstring coverage) |
| [Interactive Website](https://ml.uplang.dev) | Browser demos, benchmarks, and searchable API docs at [ml.uplang.dev](https://ml.uplang.dev) |

## License

Apache-2.0. See [LICENSE](./LICENSE).
