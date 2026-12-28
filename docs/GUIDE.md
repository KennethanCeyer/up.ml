# up.ml User Guide

This guide explains the execution architecture and developer workflows of `up.ml`: reverse-mode automatic differentiation, tape memory lifecycle, neural layers and optimizers, packed HuggingFace/GGUF LLM inference, LoRA/DPO alignment, reinforcement learning, distributed collectives, and quantized edge serving.

## Installation

Add `up.ml` to your project with [upkg](https://upkg.uplang.dev):

```bash
up pkg add up.ml
```

Or declare it in `upkg.toml` (requires `up` v0.5.11+):

```toml
[toolchain]
up = "0.5.11"

[dependencies]
"up.ml" = "0.1.0"
```

Always compile training and inference programs with `-O3` (`up run -O3` / `up build -O3`) for full LLVM 18 loop vectorization.

## Architecture Overview

![up.ml end-to-end architecture](./assets/ml_architecture_dark.svg#gh-dark-mode-only)
![up.ml end-to-end architecture](./assets/ml_architecture_light.svg#gh-light-mode-only)

| Layer | Modules | Core Capabilities |
| --- | --- | --- |
| **N-D Dynamic Autograd, Receiver Extensions & Scopes** | `autograd_core.up`, `autograd_ops.up`, `autograd_reduce.up`, `autograd_bwd.up`, `autograd_bwd_nn.up`, `tensor.up`, `device.up`, `context.up` | `[float].toTensor()` / `NdArrayView.toTensor()`, fluent N-D broadcasting (`add`/`sub`/`mul`/`div`/`pow`/`matmul`/`bmm`/`einsum`), indexing (`sliceAxis`/`gather`/`scatter`/`indexSelect`/`maskedFill`/`whereTensor`/`cat`/`stack`/`chunk`/`splitAxis`/`expand`/`repeatTensor`), `softmax`/`logSoftmax`/`layerNorm`/`rmsNorm`/`topk`/`sortTensor`, `gradCheck`, `noGradScope` / `enableGradScope` / `withDeviceScope` / `autocastScope` |
| **Functional Transforms, Lazy Fusion, `upflow`, and Reactive** | `functional.up`, `lazy.up`, `parallel.up`, `reactive.up` | `PRNGKey`, `PyTree`, `grad`, `valueAndGrad`, `jacrev`, `jacfwd`, `vmap`, `scan`; zero-intermediate `LazyTensor` fusion and `jit(fn)`; multi-threaded `MlFlowPool`, `AsyncDataLoader`, `parallelRolloutEpisodes`, `saveCheckpointAsync`; `WatchScalar` / `MetricStream` and `ReactiveTrainer` |
| **Neural Network Modules, Losses, and Optimizers** | `nn_modules.up`, `nn_conv.up`, `nn_transformer.up`, `losses_v2.up`, `optim_v2.up`, `nn.up`, `optim.up`, `training.up` | `Module`, `Sequential` (`sequential { ... }`), `ModuleList`, `Linear`, `Conv1d`/`Conv2d`/`ConvTranspose2d`, `BatchNorm1d`/`2d`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `Dropout`, `Embedding`, `RoPE`, `ScaledDotProductAttention` (Flash-tiled), `MultiheadAttention`, `SwiGLU`, `TransformerEncoderLayer`/`DecoderLayer`, `LSTM`/`GRU`, `MaxPool2d`/`AvgPool2d`/`AdaptiveAvgPool2d`, `Flatten`, `Residual`; 9 losses; `SGD`/`Adam`/`AdamW`/`RMSprop`/`Lion`/`Adafactor`; 5 LR schedulers; Xavier/Kaiming/Orthogonal init |
| **External Hub & LLM Inference** | `hub/huggingface.up`, `hub/kaggle.up`, `llm.up`, `weights.up` | External HF & Kaggle Hub download/cache, packed BF16 `CompactLlmModel` (Llama 3, Qwen 2.5/3, Gemma 2/3), `HfTokenizer`, safetensors & GGUF |
| **PEFT, Alignment & RL** | `finetune.up`, `rl.up` | LoRA, DoRA, QLoRA, SFT mask, RM, RLHF-KL, DPO/cDPO, IPO, KTO, ORPO, SimPO, CPO, GRPO, DAPO, Best-of-N; Q-Learning, SARSA, Double DQN, PER, REINFORCE, A2C, PPO, TD3, SAC |
| **HPO, Distributed & Visualization** | `hpo.up`, `distributed.up`, `viz.up`, `serving.up` | Grid/Random/TPE/GP-UCB/Hyperband/PBT HPO; DDP/ZeRO-3 FSDP/Megatron TP/GPipe+1F1B PP/Ring CP/MoE EP/`DeviceMesh`; live `ProgressBar` & SVG/ASCII charts; INT8/INT4 OpenAI SSE serving |
| **Model Graph (`.upgraph`), ONNX, Checkpointing & Artifacts** | `graph_ir.up`, `graph_codec.up`, `graph_opt.up`, `onnx_codec.up`, `checkpoint.up`, `tracking.up`, `artifacts.up` | Symbolic-shape `ModelGraph`, control-flow subgraphs, operator fusion (`FusedLinearBiasAct`), UPGR v1 compression (up to 7.76x smaller than ONNX), bidirectional ONNX IR v9 codec, `GraphInferenceSession`, atomic `CheckpointManager`, remote `ExperimentTracker`, and interactive HTML5 `ArtifactRegistry` reports |

## Reverse-Mode Autograd and Tape Lifecycle

For functional transforms, lazy fusion, and training lifecycle mechanics, see [Functional Transforms, Lazy Fusion, and Concurrency](./guides/functional_and_fusion.md) and [Autograd, Initialization, Optimizers, and AMP Mechanics](./guides/autograd_and_mechanics.md).

`AutogradEngine` records differentiable tensor operations onto an append-only tape during the forward pass. Calling `eng.backward(loss)` walks the tape in reverse topological order and accumulates gradients into each leaf tensor's `grad` buffer.

Because `up` uses deterministic scope-based memory management, always follow this 3 step training loop discipline:
1. **`eng.clearTape()`** at the start of every training iteration so intermediate activation nodes are released immediately instead of growing linearly across steps.
2. **`opt.zeroGrad()`** before `backward(loss)` (unless intentionally accumulating gradients across micro-batches).
3. **`noGrad(eng)`** during evaluation and token generation to skip tape node allocation completely (`guard = noGrad(eng); ...; guard.close()`).

```up
import { AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = eng.makeTensor([2, 2], [1.0, 2.0, 3.0, 4.0], true)
    w = eng.makeTensor([2, 1], [0.5, -0.5], true)

    loss = eng.mean(eng.gelu(eng.matmul(x, w)))
    eng.backward(loss)
    print("loss:", formatFloat(loss.item(), 4))
}
```

## Neural Networks, Regularization, and Optimizers

The `nn` module provides `LinearLayer`, `BatchNorm1dLayer`, `DropoutLayer`, `LayerNormLayer`, `RmsNormLayer`, `EmbeddingLayer`, `Conv1dLayer`, `Conv2dLayer`, `SimpleCnn`, `RnnLayer`, `LstmLayer`, `GruLayer`, `SelfAttentionLayer`, `MultiHeadAttentionLayer`, `SwiGluLayer`, and `TransformerBlock`.

Each module exposes `params()` returning its trainable leaf tensors. Combine `AdamWOptimizer` (decoupled weight decay) with `clipGradNorm(params, maxNorm)` and `cosineWarmupLr` for stable Transformer training:

```up
import { AdamWOptimizer, AutogradEngine, TransformerBlock, clipGradNorm, cosineWarmupLr, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 7)
    blk = TransformerBlock(eng, 32, 64)
    opt = AdamWOptimizer(blk.params(), 0.002, 0.9, 0.999, 1e-8, 0.01)

    xs = eng.randnTensor([16, 32], 0.5, false)
    ys = eng.randnTensor([16, 32], 0.5, false)
    for step in range(20) {
        eng.clearTape()
        opt.zeroGrad()
        loss = eng.mseLoss(blk.forward(eng, xs), ys)
        eng.backward(loss)
        _ = clipGradNorm(blk.params(), 1.0)
        opt.lr = cosineWarmupLr(step, 4, 20, 0.002, 0.0002)
        opt.step()
    }
}
```

## LLM Inference and HuggingFace Checkpoints

`loadCompactLlm` and `loadHfTokenizer` load Llama 3, Qwen 2/2.5/3, and Gemma 2/3 models directly from standard HuggingFace directories (`config.json`, `model.safetensors`, `tokenizer.json`) or GGUF files.

- **Packed BF16 execution**: `CompactLlmModel` stores weights in compact raw byte buffers and decodes BF16 via a precomputed 65,536 entry lookup table during matrix-vector products, keeping peak resident memory compact on CPU deployments.
- **Architecture parity**: Supports Grouped-Query Attention (GQA), Rotary Position Embeddings (RoPE with configurable theta), Qwen3 QK-Norm, Gemma3 Pre+Post RMSNorm (`+1` offset), SwiGLU/GeGLU MLPs, and incremental `KvCache` decoding with greedy, Top-K, and Top-P sampling.

```up
import file
import { compactGenerateGreedy, deviceCpu, llmInitWeights, loadCompactLlm, loadHfTokenizer, saveSafetensorsF32 } from up.ml

func main() {
    dir = file.tempDir() + "/upml_guide_compact_llm"
    file.mkdirAll(dir)
    file.writeAll(dir + "/config.json", "{\"model_type\":\"llama\",\"vocab_size\":16,\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,\"tie_word_embeddings\":true}")
    file.writeAll(dir + "/tokenizer.json", "{\"model\":{\"vocab\":{\"<bos>\":0,\"<eos>\":1,\"Explain\":2,\"Ġautograd\":3,\"Ġtensors\":4}}}")
    names = ["model.embed_tokens.weight", "model.norm.weight", "model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight", "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight", "model.layers.0.mlp.down_proj.weight"]
    shapes = [[16, 8], [8], [8], [8], [8, 8], [4, 8], [4, 8], [8, 8], [16, 8], [16, 8], [8, 16]]
    datas = [llmInitWeights(128, 1), listFill(8, 1.0), listFill(8, 1.0), listFill(8, 1.0), llmInitWeights(64, 2), llmInitWeights(32, 3), llmInitWeights(32, 4), llmInitWeights(64, 5), llmInitWeights(128, 6), llmInitWeights(128, 7), llmInitWeights(128, 8)]
    _ = saveSafetensorsF32(dir + "/model.safetensors", names, shapes, datas)

    tk = loadHfTokenizer(dir + "/tokenizer.json")
    model = loadCompactLlm(dir, deviceCpu())
    ids = [model.cfg.bosTokenId]
    ids.extend(tk.encode("Explain autograd"))
    outIds = compactGenerateGreedy(model, ids, 6)
    print("arch=" + model.cfg.arch + " decoded=" + str(len(outIds)) + " text=" + tk.decode(outIds))
}
```

See [docs/guides/llm_architectures.md](./guides/llm_architectures.md) for architecture-specific details.

## LoRA Fine-Tuning and Preference Alignment (DPO / GRPO)

![LoRA and KV-Cache architecture](./assets/lora_kvcache_dark.svg#gh-dark-mode-only)
![LoRA and KV-Cache architecture](./assets/lora_kvcache_light.svg#gh-light-mode-only)

`LoRALinear` freezes the base weight matrix `W` and trains a rank-`r` decomposition `W' = W + (alpha / r) * (B @ A)`, where `A` is Kaiming-initialized and `B` is zero-initialized so the adapter starts as an exact identity perturbation. After training, `mergeIntoBase()` folds the low-rank update directly into `W` for zero inference latency penalty.

```up
import { AdamWOptimizer, AutogradEngine, LoRALinear, deviceCpu, dpoLossScalar } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    baseWeight = eng.randnTensor([32, 32], 0.05, false)
    lora = LoRALinear(eng, baseWeight, 8, 16.0)
    opt = AdamWOptimizer(lora.trainableParams(), 0.001, 0.9, 0.999, 1e-8, 0.0)
    x = eng.randnTensor([4, 32], 0.5, false)
    y = eng.randnTensor([4, 32], 0.5, false)
    eng.clearTape()
    opt.zeroGrad()
    loss = eng.mseLoss(lora.forward(eng, x), y)
    eng.backward(loss)
    opt.step()
    merged = lora.mergeIntoBase()
    dpo = dpoLossScalar(-1.2, -3.4, -1.5, -3.0, 0.1)
    print("merged:", merged.rows(), "x", merged.cols(), "dpo:", formatFloat(dpo, 4))
}
```

See [docs/guides/training_and_finetuning.md](./guides/training_and_finetuning.md) for rank tuning and alignment schedules.

## Reinforcement Learning

`rl.up` covers tabular control (`GridWorldEnv`, `QLearningAgent`, `SarsaAgent`), value-based deep RL (`DqnAgent`, `DoubleDqnAgent`, `ReplayBuffer`, `PrioritizedReplayBuffer`, `EpsilonGreedySchedule`), on-policy policy gradient and actor-critic (`ReinforceAgent`, `A2cAgent`, `PpoAgent`, `computeGae`, `ppoClippedLoss`), continuous control (`ContinuousPendulumEnv`, `Td3Agent`, `SacAgent`), and LLM reasoning RL (`grpoGroupAdvantages`, `grpoLoss`). See [docs/guides/reinforcement_learning.md](./guides/reinforcement_learning.md).

## Hyperparameter Optimization (HPO)

`hpo.up` provides `SearchSpace`, `GridSampler`, `RandomSampler`, `TpeSampler` (Tree-structured Parzen Estimator), `BayesianGpSampler` (RBF Gaussian Process + UCB), `MedianPruner`, `SuccessiveHalvingScheduler`, `HyperbandScheduler`, `PbtScheduler`, and `HpoStudy` (`paramImportance()`). See [docs/guides/hpo.md](./guides/hpo.md).

## Visualization, `up.num` Interop, and Live Progress Bars

`viz.up` offers an in-place animated `ProgressBar` for `for` loops, Unicode `sparkline`, terminal `asciiLineChart`, `confusionMatrixAscii`, dual-series `exportLossCurveSvg`, `exportMetricsCsv`, and zero-copy `tensorToNdArrayView` / `ndArrayViewToTensor` interop with `up.num`. See [docs/guides/visualization_and_progress.md](./guides/visualization_and_progress.md).

## Distributed Parallelism and Hardware Backends

`deviceAuto()` probes CUDA, Apple MPS, Cloud TPU, ROCm, Intel XPU, and Vulkan before falling back to LLVM `-O3` CPU execution. Scope placement cleanly with `DeviceContext` and `withDevice`. For multi-device scaling, `distributed.up` implements `ProcessGroup` collectives (`allReduceMean`, `allReduceSum`, `reduceScatterMean`, `broadcast`, `allGather`, `allToAll`, `sendRecv`), `GradAccumulator`, `ddpSyncGrads`, `ZeroShard` / `ZeroOptimizerShard` (ZeRO-1/2/3 FSDP), Megatron-LM `ColumnParallelLinear` / `RowParallelLinear` (TP), `pipelineScheduleGpipe` / `pipelineSchedule1f1b` (PP), `ringAttentionStep` (CP), `ExpertParallelRouter` (MoE EP), `DeviceMesh`, and `estimateParallelMemoryMb`. See [docs/guides/hardware_backends.md](./guides/hardware_backends.md) and [docs/guides/distributed_training.md](./guides/distributed_training.md).

## Edge Serving and Quantization

`QuantizedLinearInt8` (per-channel symmetric int8, ~3.9x smaller than FP32) and `QuantizedLinearInt4` (group-32 packed int4, ~6.4x smaller than FP32) reduce weight memory bandwidth for edge inference. Combine them with `EdgeServingEngine`, `BatchInferenceQueue`, and `LatencyTelemetry` to emit OpenAI-compatible `chat.completion` JSON responses and Server-Sent Events (SSE) token streams with p50/p95/p99 latency tracking. See [docs/guides/edge_serving.md](./guides/edge_serving.md).

For every exported type and signature, see [REFERENCE.md](./REFERENCE.md) or [ml.uplang.dev/reference](https://ml.uplang.dev/reference).
