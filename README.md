<p align="center">
  <img src="./docs/assets/logo_dark.svg#gh-dark-mode-only" width="144" alt="up.ml logo" />
  <img src="./docs/assets/logo_light.svg#gh-light-mode-only" width="144" alt="up.ml logo" />
</p>

<h1 align="center">up.ml</h1>

<p align="center">
  Machine learning, reverse-mode autograd, model graphs, checkpointing, LLM inference, and edge serving for <a href="https://uplang.dev">up</a>.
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

`up.ml` compiles machine learning workloads directly to standalone executables through LLVM 18 without a Python runtime. It includes reverse-mode autograd, neural network modules, functional transforms (`grad`, `jacrev`, `jacfwd`, `vmap`, `scan`), lazy fusion with cached `jit`, `.upgraph` model graphs with bidirectional ONNX IR v9 conversion, atomic checkpointing, remote tracking with HTML5 model reports, Llama/Qwen/Gemma Model Hub loaders, RL, HPO, distributed parallelism, and INT8/INT4 edge serving. Try live browser demos at [ml.uplang.dev/demos](https://ml.uplang.dev/demos) and runnable examples at [ml.uplang.dev/examples](https://ml.uplang.dev/examples).

## Install

Add `up.ml` to your project with [upkg](https://upkg.uplang.dev):

```bash
up pkg add up.ml
```

Or declare it in `upkg.toml` (requires `up` v0.5.10+) and run `up pkg install`:

```toml
[toolchain]
up = "0.5.10"

[dependencies]
"up.ml" = "0.1.0"
```

## Training an Autograd MLP

Define a 2 layer SiLU network with `sequential { ... }`, optimize with `AdamW` and `WarmupCosineLR`, clip gradients, and track convergence in `main.up`:

```up
import { AdamW, HuberLoss, Linear, ReactiveTrainer, WarmupCosineLR, clipGradNorm, sequential, siluModule, toTensor } from up.ml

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

Run with optimization enabled (`up run -O3 main.up`):

```text
start_loss=0.4286 final_loss=0.0001
```

## Model Graph (.upgraph), Fusion, and ONNX Conversion

`.upgraph` (`UPGR v1`) stores symbolic dynamic shapes, control-flow subgraphs (`If`, `Loop`, `Scan`), fused operators (`FusedLinearBiasAct`, `FusedResidualRMSNorm`), adaptive weight packing (FP16, BF16, INT8, INT4, Sparse CSR, Delta RLE), training metadata, and an FNV-64a integrity checksum trailer. Exporting via `saveOnnx()` lowers fused nodes back into standard ONNX Opset 18 operators automatically.

```up
import { GraphDType, GraphNode, ModelGraph, loadInferenceSession, optimizeModelGraph, saveOnnx, saveUpGraph } from up.ml
import file

func main() {
    g = ModelGraph("edge_classifier", 18)
    _ = g.addInput("x", GraphDType.F32, [-1, 4], ["batch", ""])
    _ = g.addOutput("y", GraphDType.F32, [-1, 2], ["batch", ""])
    _ = g.addWeight("w", [4, 2], [0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3])
    _ = g.addWeight("b", [2], [0.05, -0.05])
    _ = g.addNode(GraphNode("mm", "MatMul", ["x", "w"], ["h"]))
    _ = g.addNode(GraphNode("ad", "Add", ["h", "b"], ["hb"]))
    _ = g.addNode(GraphNode("ac", "Gelu", ["hb"], ["y"]))

    gOpt = optimizeModelGraph(g, "fp16")
    upPath = file.tempDir() + "/readme_edge.upgraph"
    onnxPath = file.tempDir() + "/readme_edge.onnx"
    _ = saveUpGraph(upPath, gOpt)
    _ = saveOnnx(onnxPath, gOpt)

    sess = loadInferenceSession(upPath)
    feed = Map<str, List<float>>()
    feed["x"] = [0.5, -0.2, 0.8, 0.1]
    out = sess.run(feed)["y"]
    print("fused_nodes=" + str(len(gOpt.nodes)) + " y0=" + formatFloat(out[0], 4))
    _ = file.remove(upPath)
    _ = file.remove(onnxPath)
}
```

Measured output from [`examples/13_inference_and_graph_export/main.up`](./examples/13_inference_and_graph_export/main.up) (3 layer classifier):

```text
nodes_before_opt=6 nodes_after_fusion=3
onnx_bytes=75239 safetensors_json_bytes=76192
upgraph_lossless_bytes=74048 (1.02x vs ONNX)
upgraph_fp16_bytes=37713 (2.00x vs ONNX)
upgraph_int8_bytes=19029 (3.95x vs ONNX)
upgraph_int4_bytes=9697 (7.76x vs ONNX)
infer x[0..2]=[0.00, 0.10, 0.19] -> upgraph_class=0 (logit=0.0233) onnx_class=0 (logit=0.0228)
parity_max_diff_upgraph=0.002816 parity_max_diff_onnx=0.000001
expressivity_score_upgraph=76 vs_onnx=52
```

## Checkpointing, Remote Tracking, and HTML5 Model Reports

`CheckpointManager` writes atomic `.safetensors` and `.json` snapshots with FNV-64a digests and best-K rotation. `ExperimentTracker` logs scalar metrics and system telemetry to local NDJSON and remote HTTP, MLflow, or W&B endpoints with offline replay fallback, and `ArtifactRegistry.publish()` renders a standalone monochrome HTML5 training report.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/artifact_report_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/artifact_report_light.png">
    <img src="./docs/assets/artifact_report_light.png" alt="Rendered up.ml standalone HTML5 model artifact report" width="760">
  </picture>
</p>

The report rendered above is produced directly by [`examples/14_experiment_tracking_and_report/main.up`](./examples/14_experiment_tracking_and_report/main.up). It opens offline in any browser with Light and Dark mode switching, animated training and validation loss curves, hyperparameter and metric tables, and verified FNV-64a file digests for attached `.upgraph` and `.onnx` artifacts.

## Examples

Live animated captures from real model runs (try them interactively at [ml.uplang.dev/examples](https://ml.uplang.dev/examples)) and runnable CLI folders under [examples/](./examples/README.md):

| 2D MLP Boundary ([`01_autograd_mlp`](./examples/01_autograd_mlp/)) | INT8 Digit Classifier ([`06_edge_serving`](./examples/06_edge_serving/)) |
| :---: | :---: |
| <img src="./docs/assets/demos/mlp_boundary_dark.webp#gh-dark-mode-only" width="420" alt="2D MLP decision boundary training" /><img src="./docs/assets/demos/mlp_boundary_light.webp#gh-light-mode-only" width="420" alt="2D MLP decision boundary training" /> | <img src="./docs/assets/demos/digit_inference_dark.webp#gh-dark-mode-only" width="420" alt="INT8 handwritten digit inference" /><img src="./docs/assets/demos/digit_inference_light.webp#gh-light-mode-only" width="420" alt="INT8 handwritten digit inference" /> |

| Conv2d Feature Map ([`02_cnn_and_rnn`](./examples/02_cnn_and_rnn/)) | `.upgraph` Fusion ([`13_inference_and_graph_export`](./examples/13_inference_and_graph_export/)) |
| :---: | :---: |
| <img src="./docs/assets/demos/conv2d_features_dark.webp#gh-dark-mode-only" width="420" alt="Conv2d Sobel ReLU feature map scan" /><img src="./docs/assets/demos/conv2d_features_light.webp#gh-light-mode-only" width="420" alt="Conv2d Sobel ReLU feature map scan" /> | <img src="./docs/assets/demos/graph_fusion_dark.webp#gh-dark-mode-only" width="420" alt=".upgraph operator fusion and INT4 compression" /><img src="./docs/assets/demos/graph_fusion_light.webp#gh-light-mode-only" width="420" alt=".upgraph operator fusion and INT4 compression" /> |

| Causal Attention ([`03_llm_architectures`](./examples/03_llm_architectures/)) | Checkpoint Resume ([`12_checkpointing_and_resume`](./examples/12_checkpointing_and_resume/)) |
| :---: | :---: |
| <img src="./docs/assets/demos/llm_attention_dark.webp#gh-dark-mode-only" width="420" alt="Causal multi-head attention stream" /><img src="./docs/assets/demos/llm_attention_light.webp#gh-light-mode-only" width="420" alt="Causal multi-head attention stream" /> | <img src="./docs/assets/demos/checkpoint_resume_dark.webp#gh-dark-mode-only" width="420" alt="Atomic checkpoint save and resume" /><img src="./docs/assets/demos/checkpoint_resume_light.webp#gh-light-mode-only" width="420" alt="Atomic checkpoint save and resume" /> |

Additional examples cover [CNN, LSTM, GRU, and Transformer](./examples/02_cnn_and_rnn/), [Llama 3, Qwen 3, and Gemma 3 Decode](./examples/03_llm_architectures/), [LoRA, DPO, PPO, and GRPO](./examples/04_lora_and_rl/), [Classical ML](./examples/05_classical_ml/), [Edge Serving and Quantization](./examples/06_edge_serving/), [Open-Weight Model Hub](./examples/07_llm_hub_llama_qwen_gemma/), [Live Progress Bar and Visualization](./examples/08_training_viz_and_progress/), [RL and LLM Alignment](./examples/09_rl_and_llm_alignment/), [Distributed Parallelism](./examples/10_distributed_parallelism/), and [HPO Tuning](./examples/11_hpo_tuning/).

<details>
<summary>Open-weight Model Hub terminal recordings (Llama, Qwen, Gemma, and live progress bar)</summary>

Weights download on demand into `~/.cache/up.ml/{huggingface,kaggle}` via `up.ml.hub.huggingface` and `up.ml.hub.kaggle`.

```bash
up run -O3 examples/07_llm_hub_llama_qwen_gemma/llama_hf.up
up run -O3 examples/07_llm_hub_llama_qwen_gemma/qwen_hf.up
up run -O3 examples/07_llm_hub_llama_qwen_gemma/gemma_hf.up
UP_ML_DEMO_ANIM=1 up run -O3 examples/08_training_viz_and_progress/main.up
```

<img src="./examples/07_llm_hub_llama_qwen_gemma/termrec_llama_dark.svg#gh-dark-mode-only" width="680" alt="Llama HF Hub recording" />
<img src="./examples/07_llm_hub_llama_qwen_gemma/termrec_llama_light.svg#gh-light-mode-only" width="680" alt="Llama HF Hub recording" />

<img src="./examples/08_training_viz_and_progress/termrec_progress_dark.svg#gh-dark-mode-only" width="680" alt="Live ProgressBar recording" />
<img src="./examples/08_training_viz_and_progress/termrec_progress_light.svg#gh-light-mode-only" width="680" alt="Live ProgressBar recording" />

</details>

## Architecture

`up.ml` compiles autograd, neural modules, `.upgraph` serialization, checkpointing, packed BF16 LLM inference, alignment, and edge serving into one executable:

![up.ml architecture](./docs/assets/ml_architecture_dark.svg#gh-dark-mode-only)
![up.ml architecture](./docs/assets/ml_architecture_light.svg#gh-light-mode-only)

## Benchmarks

> [!NOTE]
> Collected on an isolated ephemeral **GCP `n2-standard-8` (Intel Ice Lake Xeon @ 2.60 GHz, 8 vCPU, 31.3 GiB RAM, Ubuntu 24.04.5 LTS)** with OS page caches dropped before every suite, warmup of at least 5 iterations, median of 15 to 19 timed runs, and numerical parity verified (`maxAbsDiff <= 1.3e-5`) across `up.ml`, PyTorch 2.16.0+cpu, JAX 0.12.1, TensorFlow 2.22.0, ONNX Runtime 1.32.0, and C++20 Eigen 3.4.0 ([CI run 50138682270](https://github.com/KennethanCeyer/up/actions/runs/50138682270)).
>
> All frameworks execute on 1 CPU thread unless noted otherwise. With zero-dependency AVX-512/AVX2/NEON SIMD kernels, FP32 tensor storage, LIFO tape recycling, and fused lazy/jit execution, `up.ml` leads all 7 benchmark workloads against PyTorch, JAX, TensorFlow, ONNX Runtime, and C++20 Eigen, running 1.07x to 27.26x faster than Eigen and 1.62x to 16.06x faster than PyTorch, with 5.5 MB peak resident memory (12.9x to 143.6x lower than Python and ONNX Runtime peers) and `.upgraph` files up to 7.76x smaller than ONNX.

![up.ml GCP n2-standard-8 benchmarks](./docs/assets/bench_n2_dark.svg#gh-dark-mode-only)
![up.ml GCP n2-standard-8 benchmarks](./docs/assets/bench_n2_light.svg#gh-light-mode-only)

<details>
<summary>Full measured results on GCP n2-standard-8 (median us / MB / KB, lower is better)</summary>

| Workload | `up.ml` (`-O3`) | C++20 Eigen 3.4.0 (`-O3`) | ONNX Runtime 1.32.0 CPU | JAX 0.12.1 CPU jit | PyTorch 2.16.0 CPU | TensorFlow 2.22.0 CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 Layer MLP Step (Fwd + Bwd + AdamW) | **34.8 us** | 37.1 us | 163.5 us | 180.8 us | 558.8 us | 327.5 us |
| RMSNorm + Causal MHA (1 thread / 4t) | **30.0 us** (40.0 us 4t) | 34.4 us | 55.5 us | 53.7 us | 87.1 us | 222.2 us |
| INT8 Quantized GEMV (4x 512x512) | **46.0 us** | 1253.8 us | 927.3 us | 271.0 us | 279.3 us | 354.4 us |
| AdamW Sweep (65,536 Weights) | **28.0 us** | 30.9 us | 202.6 us | 235.5 us | 235.3 us | 282.1 us |
| 128x128 Linear + Bias + GELU (lazy/jit) | **54.0 us** | 58.5 us | 75.5 us | 104.5 us | 87.7 us | 209.9 us |
| Peak Process RSS | **5.5 MB** | 6.2 MB | 71.1 MB | 260.9 MB | 316.5 MB | 789.8 MB |

| Graph Format (3 Layer Classifier) | Serialized Size | Ratio vs ONNX |
| --- | ---: | ---: |
| `.upgraph` (INT4) | **9.47 KB** | **7.76x smaller** |
| `.upgraph` (INT8) | **18.58 KB** | **3.95x smaller** |
| `.upgraph` (FP16) | **36.83 KB** | **2.00x smaller** |
| `.upgraph` (Lossless FP32) | **72.31 KB** | **1.02x smaller** |
| ONNX Protobuf (IR v9) | 73.48 KB | 1.00x baseline |
| Safetensors + JSON | 74.41 KB | 0.99x baseline |

</details>

## Documentation

| Guide | What it covers |
| --- | --- |
| [User Guide](./docs/GUIDE.md) | Tape lifecycle, neural modules, optimizers, Hub LLMs, alignment, RL, HPO, distributed parallelism, and visualization |
| [Functional Transforms, Lazy Fusion, and Concurrency](./docs/guides/functional_and_fusion.md) | Receiver extensions, scoped blocks, stateless `PRNGKey`, `PyTree`, `grad`/`jacrev`/`jacfwd`/`vmap`/`scan`, `LazyTensor` + `jit`, `upflow`, and `ReactiveTrainer` |
| [Model Graph (.upgraph) and ONNX](./docs/guides/model_graph_and_onnx.md) | Symbolic shapes, control flow, operator fusion, adaptive compression, and bidirectional ONNX IR v9 conversion |
| [Checkpointing and Standalone Inference](./docs/guides/checkpointing_and_inference.md) | Atomic `CheckpointManager`, FNV-64a digests, best-K rotation, exact resume, and `GraphInferenceSession` |
| [Experiment Tracking and Web Model Artifacts](./docs/guides/experiment_tracking_and_artifacts.md) | Local NDJSON and remote HTTP/MLflow/W&B sinks, verified `ArtifactRegistry`, and standalone HTML5 training reports |
| [Autograd, Init, Optimizers, and AMP](./docs/guides/autograd_and_mechanics.md) | Mathematical derivations for VJP autograd, LogSumExp/BCE stability, `gradcheck`, initializers, AdamW, OneCycleLR, and `GradScaler` |
| [Model Hub](./docs/guides/model_hub.md) | External HuggingFace and Kaggle weight fetching, caching, and credentials |
| [LLM Architectures](./docs/guides/llm_architectures.md) | Llama 3, Qwen 2.5/3, and Gemma 2/3 GQA, RoPE, QK-Norm, SwiGLU/GeGLU, and KV-Cache decoding |
| [Training, PEFT, and LLM Alignment](./docs/guides/training_and_finetuning.md) | LoRA, DoRA, QLoRA, SFT masking, Reward Models, RLHF/PPO, DPO/cDPO, IPO, KTO, ORPO, SimPO, CPO, GRPO, and DAPO |
| [Reinforcement Learning](./docs/guides/reinforcement_learning.md) | GridWorld, CartPole, Pendulum, Q-Learning, SARSA, Double DQN + PER, REINFORCE, A2C, PPO, TD3, SAC, and GRPO |
| [Hyperparameter Optimization](./docs/guides/hpo.md) | `SearchSpace`, Grid, Random, TPE, GP-UCB, `MedianPruner`, Successive Halving/ASHA, Hyperband, and PBT |
| [Distributed and Parallel Training](./docs/guides/distributed_training.md) | Collectives, DDP, ZeRO-1/2/3 FSDP, Megatron TP, GPipe/1F1B PP, Ring CP, MoE EP, and 3D `DeviceMesh` |
| [Visualization and Live Progress](./docs/guides/visualization_and_progress.md) | Animated `ProgressBar`, sparklines, ASCII charts, confusion matrices, SVG/CSV export, and `up.num` interop |
| [Hardware Backends](./docs/guides/hardware_backends.md) | Scoped `DeviceContext` placement across CPU, CUDA, MPS, TPU, ROCm, Vulkan, and XPU |
| [Edge Serving](./docs/guides/edge_serving.md) | INT8 and INT4 quantization, dynamic batching, and OpenAI SSE streaming |
| [API Reference](./docs/REFERENCE.md) | Complete module, class, method, and function reference (100% docstring coverage) |

## License

Apache-2.0. See [LICENSE](./LICENSE).
