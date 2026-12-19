# up.ml API Reference

Complete API reference across all 55 modules in `up.ml`.

## Modules

- [Entry Point (`src/mod.up`)](#mod): Unified module re-exports and package version query.
- [Devices & Backends (`src/device.up`)](#device): Hardware backend probing (CPU, CUDA, MPS, TPU, ROCm, Vulkan, XPU) and lexical device scopes.
- [Native SIMD Kernel Backend (`src/native_backend.up`)](#native-backend): Optional runtime C11/AVX-512/AVX2/NEON SIMD kernel accelerator with automatic pure-up fallback and Padé tanh.
- [Tensor Core Storage & Views (`src/tensor_core.up`)](#tensor-core): Core N-dimensional Tensor class, contiguous/strided metadata, FP32/FP64 buffers, OpKind, and TapeNode.
- [Tensor Diagnostics, Binary & JSON IO (`src/tensor_io.up`)](#tensor-io): Shape diagnostic formatting, OOM element checks, UPTN binary serialization, and JSON export.
- [Tensor Broadcasting & Strided Indexing (`src/tensor_index.up`)](#tensor-index): N-D broadcast shape/stride calculation, zero-copy transpose views, contiguous materialization, slicing, gather, and scatter.
- [Tape Autograd Backward Kernels (`src/tensor_bwd.up`)](#tensor-bwd): Modular reverse-mode VJP kernels for tape arithmetic, matmul, activations, norms, spatial ops, and losses.
- [Autograd & Tensors (Core Tape) (`src/tensor.up`)](#tensor): Reverse-mode tape AutogradEngine and scoped NoGradGuard.
- [N-D Dynamic Autograd Core (`src/autograd_core.up`)](#autograd-core): Fluent Tensor receiver extensions ([float].toTensor, NdArrayView.toTensor), scoped trailing blocks (noGradScope, autocastScope, withDeviceScope), N-D broadcasting arithmetic, matmul, bmm, and einsum.
- [N-D Shape, Indexing & Activations (`src/autograd_ops.up`)](#autograd-ops): Differentiable N-D reshape, transpose, permute, squeeze/unsqueeze, sliceAxis, gather, scatter, indexSelect, maskedFill, whereTensor, cat, stack, chunk, splitAxis, expand, repeatTensor, and math/activations.
- [N-D Softmax, Norms & Reductions (`src/autograd_reduce.up`)](#autograd-reduce): Differentiable N-D softmax, logSoftmax, layerNorm, rmsNorm, sum, mean, variance, std, norm, argmax, argmin, topk, and sortTensor.
- [Dynamic DAG Backward & gradCheck (`src/autograd_bwd.up`)](#autograd-bwd): Topological reverse-mode Tensor.backward() engine and finite-difference vs analytic gradCheck verifier.
- [NN & Loss Backward Kernels (`src/autograd_bwd_nn.up`)](#autograd-bwd-nn): Reverse-mode VJP kernels for Conv1d, Conv2d, ConvTranspose2d, MaxPool2d, AvgPool2d, FlashAttention-2, and loss functions.
- [FlashAttention SDPA & Paged KV-Cache (`src/attention.up`)](#attention): O(N) block-tiled FlashAttention SDPA with causal masking, GQA/MQA, sliding window, full FlashAttention-2 backward, and vLLM-style PagedKvCache.
- [Functional Transforms & Neural Dispatch (`src/functional.up`)](#functional): Stateless PRNGKey, PyTree, grad, valueAndGrad, jacrev, jacfwd, vmap, scan, and unified neural functional dispatch (fnLinear, fnConv1d/2d/Transpose2d, fnLayerNorm/RmsNorm/GroupNorm, fnSdpa).
- [Lazy Fusion Graph & jit (`src/lazy.up`)](#lazy): Zero-intermediate LazyTensor operator fusion (FMA, linear+bias+act, residual+LayerNorm, logSoftmax+NLL), FusedBufferPool, and cached JIT compiler.
- [upflow Parallelism & Async Pipelines (`src/parallel.up`)](#parallel): Multi-threaded MlFlowPool (parallelMatmul, parallelBatchedMatmul, parallelMultiHeadAttention, parallelGradAccum), MlPipe, AsyncDataLoader, parallel RL rollouts, and async .safetensors checkpointing.
- [Reactive watch / .stream() Telemetry (`src/reactive.up`)](#reactive): WatchScalar, MetricStream (.filter/.map/.ema/.windowMean/.takeEvery/.onNaN/.subscribe), and ReactiveTrainer.
- [Scoped Runtime & NdArray Interop (`src/context.up`)](#context): MlRuntime scoped noGradBlock/enableGrad/autocast contexts and up.num-compatible NdArrayView.
- [Neural Network Modules (`src/nn_modules.up`)](#nn-modules): Module, Sequential (trailing-block sequential { ... }), ModuleList, Linear, LayerNorm, RMSNorm, GroupNorm, BatchNorm1d, BatchNorm2d, Dropout, Embedding, Flatten, and Residual.
- [Convolutions & Pooling (`src/nn_conv.up`)](#nn-conv): Conv1d, Conv2d, ConvTranspose2d, MaxPool2d, AvgPool2d, and AdaptiveAvgPool2d with full N-D autograd.
- [Attention, Transformers & RNNs (`src/nn_transformer.up`)](#nn-transformer): RoPE, ScaledDotProductAttention (standard + tiled FlashAttention path), MultiheadAttention, SwiGLU, TransformerEncoderLayer, TransformerDecoderLayer, LSTM, and GRU.
- [Loss Functions (`src/losses_v2.up`)](#losses-v2): CrossEntropyLoss (label smoothing + ignoreIndex), BCEWithLogitsLoss, MSELoss, L1Loss, SmoothL1Loss, HuberLoss, KLDivLoss, FocalLoss, CTCLoss, CosineEmbeddingLoss, and InfoNCELoss.
- [Data Pipeline & Distributed Sampling (`src/dataloader.up`)](#dataloader): PyTorch-style Dataset, IterableDataset, DistributedSampler, custom collateFn, and multi-worker upflow BatchDataLoader.
- [Mixed Precision (AMP), Checkpointing & GradAccum (`src/amp.up`)](#amp): FP16/BF16 Tensor casting, AmpGradScaler with dynamic loss scaling and NaN/Inf skip, activation-recomputing gradCheckpoint, and DynamicGradAccumulator.
- [Post-Training Quantization (INT8 / Q4_0) (`src/quant.up`)](#quant): INT8 per-tensor/per-channel PTQ, packed INT4/Q4_0 block quantization (group 32/128), dynamic activation quantization, GGUF/Safetensors integration, cosine similarity, SQNR, and perplexity metrics.
- [Optimizers, Schedulers & Initializers (`src/optim_v2.up`)](#optim-v2): SGD (momentum/nesterov), Adam, AdamW, RMSprop, Lion, Adafactor, StepLR, CosineAnnealingLR, WarmupCosineLR, OneCycleLR, ReduceLROnPlateau, and Xavier/Kaiming/Orthogonal initializers.
- [Legacy Tape Neural Networks (`src/nn.up`)](#nn): Tape-engine LinearLayer, LayerNormLayer, RmsNormLayer, EmbeddingLayer, Conv1d/2d, CNN, RNN, LSTM, GRU, MultiHeadAttentionLayer, SwiGluLayer, and TransformerBlock.
- [Legacy Optimizers & Schedules (`src/optim.up`)](#optim): Tape-engine SgdOptimizer, RmsPropOptimizer, AdamWOptimizer, clipGradNorm/clipGradValue, and schedulers.
- [Training Utilities, Init & Checkpointing (`src/training.up`)](#training): Xavier/Kaiming nn.init, finite-difference gradcheck, safetensors StateDict, EarlyStopping, ModelEma, AMP GradScaler, TensorDataset, WeightedRandomSampler, and StepProfiler.
- [LLM Inference (`src/llm.up`)](#llm): Llama, Qwen2/2.5/3, and Gemma2/3 decoder architectures with RoPE, GQA, SwiGLU/GeGLU, KV-Cache, and BF16 runner.
- [Weights & Tokenizers (`src/weights.up`)](#weights): HuggingFace safetensors (F32/F16/BF16), GGUF v2/v3 headers, and linear-time tokenizer.json BPE/SentencePiece engine.
- [Model Hub (`src/hub/mod.up`)](#hub): Unified external model hub entry point supporting HuggingFace Hub and Kaggle Models.
- [HuggingFace Hub (`src/hub/huggingface.up`)](#hub-huggingface): External HuggingFace Hub URL resolution, local snapshot caching, HF_TOKEN auth, and open-weight LLM loaders.
- [Kaggle Models Hub (`src/hub/kaggle.up`)](#hub-kaggle): External Kaggle Models handle parser, kaggle.json/env credential loader, archive extractor, and LLM loaders.
- [Fine-Tuning & LLM Alignment (`src/finetune.up`)](#finetune): LoRA, DoRA, QLoRA, SFT masking, Reward Models, RLHF/PPO KL control, DPO/cDPO, IPO, KTO, ORPO, SimPO, CPO, DAPO, and Best-of-N.
- [Classical ML (`src/regression.up`)](#regression): StandardScaler, PCA, KNN, Ridge/Lasso LinearRegression, LogisticRegression, KMeans, DataLoader, and metrics.
- [RL Environments, Replay & Advantage Estimators (`src/rl_envs.up`)](#rl-envs): BanditEnv, CartPoleEnv, GridWorldEnv, ContinuousPendulumEnv, ReplayBuffer, PrioritizedReplayBuffer, GAE, PPO/GRPO losses, and exploration schedules.
- [Reinforcement Learning Agents (`src/rl.up`)](#rl): Q-Learning, SARSA, DQN, Double DQN, REINFORCE, A2C, PPO, TD3, and SAC agents.
- [Distributed & Parallel Training (`src/distributed.up`)](#distributed): ProcessGroup collectives (AllReduce, ReduceScatter, AllGather, AllToAll, P2P), DDP, ZeRO-1/2/3 FSDP, Megatron TP, GPipe/1F1B PP, Ring CP, MoE EP, and 3D DeviceMesh.
- [Hyperparameter Optimization (HPO) (`src/hpo.up`)](#hpo): SearchSpace, Grid, Random, TPE Bayesian, GP-UCB/EI, MedianPruner, Successive Halving/ASHA, Hyperband, and PBT.
- [Visualization & Live Progress (`src/viz.up`)](#viz): In-place animated for-loop ProgressBar, Unicode sparklines, terminal ASCII line charts, confusion matrices, SVG/CSV exporters, and up.num interop.
- [Edge Serving & Quantization (`src/serving.up`)](#serving): INT8/INT4 post-training linear quantization, dynamic batching, latency telemetry, and OpenAI JSON/SSE serving.
- [Native Model Graph IR (.upgraph) (`src/graph_ir.up`)](#graph-ir): Symbolic-shape N-D ModelGraph IR supporting static/dynamic shapes, control-flow subgraphs (If/Loop/Scan), fused LLM ops, quantization, and training metadata.
- [High-Compression .upgraph Codec (`src/graph_codec.up`)](#graph-codec): Binary UPGR v1 container with string interning, varint encoding, FP16/BF16/INT8/INT4/SparseCSR/DeltaRLE adaptive compression, and FNV-64a integrity verification.
- [Graph Optimizer & InferenceSession (`src/graph_opt.up`)](#graph-opt): Dead-node elimination, operator fusion (FusedLinearBiasAct, FusedResidualRMSNorm), adaptive weight compression, and standalone zero-tape GraphInferenceSession.
- [Bidirectional ONNX Protobuf Codec (`src/onnx_codec.up`)](#onnx-codec): Pure-up ONNX IR v9 / Opset 18 binary Protobuf encoder and decoder with automatic fused-op lowering and cross-format compression benchmarks.
- [ONNX OpSet 18 Interoperability Facade (`src/onnx.up`)](#onnx): High-level ONNX OpSet 18 model exporters (MLP/LayerNorm, Conv2d, RoPE/Attention/Slice/Concat/Reshape/Transpose), operator catalog, and numerical equivalence verifier.
- [Production Checkpointing Manager (`src/checkpoint.up`)](#checkpoint): Atomic safetensors+JSON checkpoint bundles (model weights, optimizer moments, LR, RNG seed), FNV-64a integrity checks, best-metric tracking, and keep-last-K rotation.
- [Experiment Tracking & Remote Telemetry (`src/tracking.up`)](#tracking): Structured local JSONL and remote HTTP Webhook / MLflow / W&B-compatible metric, hyperparameter, and system telemetry tracking with offline queue fallback.
- [Model Artifacts & Web Training Reports (`src/artifacts.up`)](#artifacts): Versioned ModelArtifact registry, ModelCard provenance, FNV-64a file manifests, and self-contained interactive HTML5 monochrome training report dashboards.
- [Web Demos: Classical ML Kernels (`src/web_demos_classical.up`)](#web-demos-classical): Browser & native isomorphic classical ML live demo kernels (LinearRegression, LogisticRegression, KMeans, PCA, KNN).
- [Web Demos: Neural Network Kernels (`src/web_demos_nn.up`)](#web-demos-nn): Browser & native isomorphic MLP, Sequential, SimpleCnn, and RNN/LSTM/GRU live demo kernels.
- [Web Demos: LLM, PEFT, RL & Graph Kernels (`src/web_demos_llm.up`)](#web-demos-llm): Browser & native isomorphic Transformer, Llama/Qwen/Gemma, PEFT, RL, Quant Serving, and .upgraph live demo kernels.
- [Isomorphic Web Inference Demos (`src/web_demos.up`)](#web-demos): Unified live inference demo facade compiling natively via up (LLVM) and to ES2022 browser bundles via uptrans with verified cross-runtime numerical parity.

## Entry Point {#mod}

Source: `src/mod.up`. Unified module re-exports and package version query.

```up
import { upMlVersion, randn, Linear } from up.ml

func main() {
    print("up.ml version:", upMlVersion())
    layer = Linear(4, 2)
    y = layer.forward(randn([3, 4], 42))
    print("output shape:", len(y.data))
}
```

### `func upMlVersion() -> str`

Return the semantic version string of the up.ml package.

Returns: Package version string (for example, "0.1.0").

```up
import { upMlVersion } from up.ml
func main() {
    print(upMlVersion())
}
```

## Devices & Backends {#device}

Source: `src/device.up`. Hardware backend probing (CPU, CUDA, MPS, TPU, ROCm, Vulkan, XPU) and lexical device scopes.

```up
import { DeviceContext, deviceCpu, deviceAuto, listAvailableDevices, withDevice } from up.ml

func main() {
    dev = deviceAuto()
    ctx = DeviceContext()
    scope = withDevice(ctx, deviceCpu())
    print("Active backend:", dev.deviceId(), "scoped:", ctx.current.deviceId(), "available:", len(listAvailableDevices()))
    scope.close()
}
```

### `enum BackendKind`

Hardware backend kind identifier for device placement and probing.

```up
import { BackendKind } from up.ml

func main() {
    mode = BackendKind.Cpu # also: BackendKind.Cuda, BackendKind.Mps
    print("selected:", mode)
}
```

Variants: `Cpu`, `Cuda`, `Mps`, `Tpu`, `Rocm`, `Vulkan`, `Xpu`, `Web`

### `class Device`

Compute device descriptor holding backend kind, index, capability flags, and availability.

Parameters:

- `kind` (`int`): BackendKind enum value.
- `index` (`int`): Zero-based device ordinal.
- `name` (`str`): Human-readable backend name.
- `available` (`bool`): Whether the backend is currently available on this host.
- `fp16` (`bool`): Whether FP16 arithmetic is supported.
- `bf16` (`bool`): Whether BF16 arithmetic is supported.
- `int8` (`bool`): Whether INT8 quantized inference is supported.

```up
import { Device } from up.ml

func main() {
    obj = Device(8, 8, "demo", false, false, false, false)
    res = obj.deviceId()
    print(res)
}
```

#### `Device.init(kind: int, index: int, name: str, available: bool, fp16: bool, bf16: bool, int8: bool)`

Construct a Device descriptor with backend metadata and precision flags.

Parameters:

- `kind` (`int`): BackendKind enum value.
- `index` (`int`): Zero-based device ordinal.
- `name` (`str`): Human-readable backend name.
- `available` (`bool`): Whether the backend is currently available on this host.
- `fp16` (`bool`): Whether FP16 arithmetic is supported.
- `bf16` (`bool`): Whether BF16 arithmetic is supported.
- `int8` (`bool`): Whether INT8 quantized inference is supported.

#### `Device.deviceId() -> str`

Return the canonical device string identifier such as "cpu", "web:0", or "cuda:0".

Returns: Canonical device string.

#### `Device.toStr() -> str => this.deviceId()`

Format the device as a canonical string identifier such as "cpu" or "cuda:0".

Returns: Canonical device string.

#### `Device.toString() -> str => this.deviceId()`

Alias for deviceId() for JavaScript / uptrans .upx string conversion interoperability.

Returns: Canonical device string.

#### `Device.isAccelerator() -> bool`

Return true when this device is a hardware accelerator rather than CPU.

Returns: True for GPU, TPU, or NPU backends; false for CPU or Web JS.

### `func probeCudaAvailable() -> bool`

Probe whether NVIDIA CUDA runtime libraries or device nodes are present on the host.

Returns: True if CUDA is available or forced via UP_ML_FORCE_CUDA=1.

```up
import { probeCudaAvailable } from up.ml

func main() {
    out = probeCudaAvailable()
    print(out)
}
```

### `func probeMpsAvailable() -> bool`

Probe whether Apple Metal / MPS frameworks and Accelerate AMX are present on macOS.

Returns: True if MPS is available or forced via UP_ML_FORCE_MPS=1.

```up
import { probeMpsAvailable } from up.ml

func main() {
    out = probeMpsAvailable()
    print(out)
}
```

### `func probeTpuAvailable() -> bool`

Probe whether Google Cloud TPU / PJRT runtime is present on the host.

Returns: True if TPU is available or forced via UP_ML_FORCE_TPU=1.

```up
import { probeTpuAvailable } from up.ml

func main() {
    out = probeTpuAvailable()
    print(out)
}
```

### `func probeRocmAvailable() -> bool`

Probe whether AMD ROCm / hipBLAS libraries or KFD device nodes are present on Linux.

Returns: True if ROCm is available or forced via UP_ML_FORCE_ROCM=1.

```up
import { probeRocmAvailable } from up.ml

func main() {
    out = probeRocmAvailable()
    print(out)
}
```

### `func probeVulkanAvailable() -> bool`

Probe whether Vulkan Compute shared libraries are present on Linux or Windows.

Returns: True if Vulkan is available or forced via UP_ML_FORCE_VULKAN=1.

```up
import { probeVulkanAvailable } from up.ml

func main() {
    out = probeVulkanAvailable()
    print(out)
}
```

### `func probeXpuAvailable() -> bool`

Probe whether Intel XPU / LevelZero loader is present on Linux.

Returns: True if Intel XPU is available or forced via UP_ML_FORCE_XPU=1.

```up
import { probeXpuAvailable } from up.ml

func main() {
    out = probeXpuAvailable()
    print(out)
}
```

### `func probeWebAvailable() -> bool`

Probe whether code is running inside a browser / uptrans ES2022 web runtime.

Returns: True when os.platform() == "web" or forced via UP_ML_FORCE_WEB=1.

```up
import { probeWebAvailable } from up.ml

func main() {
    out = probeWebAvailable()
    print(out)
}
```

### `func deviceCpu() -> Device`

Create a CPU device descriptor backed by LLVM O3 native execution.

Returns: CPU Device instance.

```up
import { deviceCpu } from up.ml

func main() {
    out = deviceCpu()
    print(out)
}
```

### `func deviceWeb() -> Device`

Create a Web Browser device descriptor for uptrans-transpiled ES2022 execution.

Returns: Web Device instance.

```up
import { deviceWeb } from up.ml

func main() {
    out = deviceWeb()
    print(out)
}
```

### `func deviceCuda(index: int) -> Device`

Create an NVIDIA CUDA device descriptor for the given ordinal.

Parameters:

- `index` (`int`): Zero-based CUDA device index.

Returns: CUDA Device instance.

```up
import { deviceCuda } from up.ml

func main() {
    out = deviceCuda(8)
    print(out)
}
```

### `func deviceMps() -> Device`

Create an Apple Silicon MPS / Metal device descriptor.

Returns: MPS Device instance.

```up
import { deviceMps } from up.ml

func main() {
    out = deviceMps()
    print(out)
}
```

### `func deviceActiveBackend() -> str => mlAccelBackend()`

Return the active compute kernel backend string ("cuda-cublas", "mps-accelerate", "native-simd", "pure-up", or "web-es2022").

Returns: Canonical active backend identifier.

```up
import { deviceActiveBackend } from up.ml

func main() {
    out = deviceActiveBackend()
    print(out)
}
```

### `func deviceTpu(index: int) -> Device`

Create a Google Cloud TPU / PJRT-XLA device descriptor for the given ordinal.

Parameters:

- `index` (`int`): Zero-based TPU device index.

Returns: TPU Device instance.

```up
import { deviceTpu } from up.ml

func main() {
    out = deviceTpu(8)
    print(out)
}
```

### `func deviceRocm(index: int) -> Device`

Create an AMD ROCm / hipBLAS device descriptor for the given ordinal.

Parameters:

- `index` (`int`): Zero-based ROCm device index.

Returns: ROCm Device instance.

```up
import { deviceRocm } from up.ml

func main() {
    out = deviceRocm(8)
    print(out)
}
```

### `func deviceVulkan(index: int) -> Device`

Create a Vulkan Compute device descriptor for the given ordinal.

Parameters:

- `index` (`int`): Zero-based Vulkan device index.

Returns: Vulkan Device instance.

```up
import { deviceVulkan } from up.ml

func main() {
    out = deviceVulkan(8)
    print(out)
}
```

### `func deviceXpu(index: int) -> Device`

Create an Intel XPU / LevelZero device descriptor for the given ordinal.

Parameters:

- `index` (`int`): Zero-based XPU device index.

Returns: XPU Device instance.

```up
import { deviceXpu } from up.ml

func main() {
    out = deviceXpu(8)
    print(out)
}
```

### `func deviceAuto() -> Device`

Select the highest-priority available compute device on this host, falling back to CPU.

Returns: Selected Device instance.

```up
import { deviceAuto } from up.ml
func main() {
    dev = deviceAuto()
    print(dev.toStr())
}
```

### `func listAvailableDevices() -> List<Device>`

Enumerate all compute devices currently available on the host, always including CPU.

Returns: List of available Device descriptors.

```up
import { listAvailableDevices } from up.ml

func main() {
    out = listAvailableDevices()
    print(out)
}
```

### `class DeviceContext`

Mutable stack tracking the active compute device for scoped placement.

```up
import { DeviceContext } from up.ml

func main() {
    obj = DeviceContext()
    obj.push(deviceCpu())
}
```

#### `DeviceContext.init()`

Initialize a DeviceContext defaulting to CPU.

#### `DeviceContext.push(dev: Device) -> nil`

Push the current device onto the stack and activate a new device.

Parameters:

- `dev` (`Device`): Device to activate.

#### `DeviceContext.pop() -> nil`

Restore the previously active device from the stack.

### `class DeviceScope`

Lexical scope guard that activates a device on entry and restores the prior device on close.

Parameters:

- `ctx` (`DeviceContext`): Target DeviceContext.
- `dev` (`Device`): Device to activate inside the scope.

```up
import { DeviceScope, deviceCpu } from up.ml

func main() {
    obj = DeviceScope(ctx, deviceCpu())
    obj.close()
}
```

#### `DeviceScope.init(ctx: DeviceContext, dev: Device)`

Enter a device scope by pushing dev onto ctx.

Parameters:

- `ctx` (`DeviceContext`): Target DeviceContext.
- `dev` (`Device`): Device to activate inside the scope.

#### `DeviceScope.close() -> nil`

Exit the scope and restore the previous active device on ctx.

### `func mlClamp(x: float, lo: float, hi: float) -> float`

Clamp a floating-point value to the inclusive interval [lo, hi].

Parameters:

- `x` (`float`): Input scalar value.
- `lo` (`float`): Lower bound.
- `hi` (`float`): Upper bound.

Returns: Value clamped to [lo, hi].

```up
import { mlClamp } from up.ml

func main() {
    out = mlClamp(0.5, 0.5, 0.5)
    print(out)
}
```

### `func withDevice(ctx: DeviceContext, dev: Device) -> DeviceScope`

Create a lexical DeviceScope for use with scoped device placement.

Parameters:

- `ctx` (`DeviceContext`): Target DeviceContext.
- `dev` (`Device`): Device to activate while the scope is open.

Returns: DeviceScope guard whose close method restores the previous device.

```up
import { DeviceContext, deviceAuto, withDevice } from up.ml
func main() {
    ctx = DeviceContext()
    scope = withDevice(ctx, deviceAuto())
    print(ctx.current.toStr())
    scope.close()
}
```

## Native SIMD Kernel Backend {#native-backend}

Source: `src/native_backend.up`. Optional runtime C11/AVX-512/AVX2/NEON SIMD kernel accelerator with automatic pure-up fallback and Padé tanh.

```up
import { mlNativeIsAvailable, mlNativeBackend, mlPadeTanh } from up.ml

func main() {
    print("SIMD backend:", mlNativeBackend(), "enabled:", mlNativeIsAvailable())
    print("Padé tanh(0.5):", mlPadeTanh(0.5))
}
```

### `func extUpmlNativeVersion() -> int32`

External native version probe symbol.

Returns: Returns a `int32` value.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlNativeVersion() -> int32
```

### `func extUpmlAccelKind() -> int32`

External hardware accelerator kind query (0 = CPU SIMD, 1 = NVIDIA CUDA/cuBLAS, 2 = Apple Accelerate AMX + Metal/MPS).

Returns: Returns a `int32` value.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAccelKind() -> int32
```

### `func extUpmlAccelCudaAvailable() -> int32`

External runtime probe returning 1 when NVIDIA CUDA/cuBLAS is initialized and active.

Returns: Returns a `int32` value.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAccelCudaAvailable() -> int32
```

### `func extUpmlAccelMpsAvailable() -> int32`

External runtime probe returning 1 when Apple Metal/MPS and Accelerate AMX are active.

Returns: Returns a `int32` value.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAccelMpsAvailable() -> int32
```

### `func extUpmlAccelName(buf: Ptr, cap: int32) -> int32`

External hardware accelerator name writer returning string byte length.

Parameters:

- `buf` (`Ptr`): Input parameter of type `Ptr`.
- `cap` (`int32`): Input parameter of type `int32`.

Returns: Returns a `int32` value.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAccelName(buf: Ptr, cap: int32) -> int32
```

### `func extUpmlAccelDispatchCount() -> int64`

External counter of GEMM/Conv2D/MHA dispatches executed on a hardware accelerator.

Returns: Returns a `int64` value.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAccelDispatchCount() -> int64
```

### `func extUpmlAccelResetStats() -> nil`

External reset routine for hardware accelerator dispatch telemetry.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAccelResetStats() -> nil
```

### `func extUpmlAccelSetGpuThreshold(threshold: int64) -> nil`

External runtime setter for the minimum m*n*k work threshold before CUDA GPU offload.

Parameters:

- `threshold` (`int64`): Input parameter of type `int64`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAccelSetGpuThreshold(threshold: int64) -> nil
```

### `func extUpmlConv2dF64(batch: int32, cin: int32, h: int32, w: int32, cout: int32, kh: int32, kw: int32, stride: int32, pad: int32, inp: Ptr, weight: Ptr, out: Ptr) -> nil`

External native im2col + accelerated GEMM 2D convolution kernel for float64 tensors.

Parameters:

- `batch` (`int32`): Input parameter of type `int32`.
- `cin` (`int32`): Input parameter of type `int32`.
- `h` (`int32`): Input parameter of type `int32`.
- `w` (`int32`): Input parameter of type `int32`.
- `cout` (`int32`): Input parameter of type `int32`.
- `kh` (`int32`): Input parameter of type `int32`.
- `kw` (`int32`): Input parameter of type `int32`.
- `stride` (`int32`): Input parameter of type `int32`.
- `pad` (`int32`): Input parameter of type `int32`.
- `inp` (`Ptr`): Input parameter of type `Ptr`.
- `weight` (`Ptr`): Input parameter of type `Ptr`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlConv2dF64(batch: int32, cin: int32, h: int32, w: int32, cout: int32, kh: int32, kw: int32, stride: int32, pad: int32, inp: Ptr, weight: Ptr, out: Ptr) -> nil
```

### `func extUpmlZeroF64(n: int64, dst: Ptr) -> nil`

External native zero-fill routine for contiguous float64 buffers.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `dst` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlZeroF64(n: int64, dst: Ptr) -> nil
```

### `func extUpmlGemmF64(m: int32, n: int32, k: int32, transA: int32, transB: int32, alpha: float64, beta: float64, a: Ptr, b: Ptr, cBuf: Ptr) -> nil`

External native cache-blocked GEMM C = alpha * op(A) @ op(B) + beta * C.

Parameters:

- `m` (`int32`): Input parameter of type `int32`.
- `n` (`int32`): Input parameter of type `int32`.
- `k` (`int32`): Input parameter of type `int32`.
- `transA` (`int32`): Input parameter of type `int32`.
- `transB` (`int32`): Input parameter of type `int32`.
- `alpha` (`float64`): Input parameter of type `float64`.
- `beta` (`float64`): Input parameter of type `float64`.
- `a` (`Ptr`): Input parameter of type `Ptr`.
- `b` (`Ptr`): Input parameter of type `Ptr`.
- `cBuf` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlGemmF64(m: int32, n: int32, k: int32, transA: int32, transB: int32, alpha: float64, beta: float64, a: Ptr, b: Ptr, cBuf: Ptr) -> nil
```

### `func extUpmlLinearBiasActF64(m: int32, n: int32, k: int32, x: Ptr, w: Ptr, bias: Ptr, hasBias: int32, actTag: int32, out: Ptr) -> nil`

External native fused affine projection plus optional bias and activation.

Parameters:

- `m` (`int32`): Input parameter of type `int32`.
- `n` (`int32`): Input parameter of type `int32`.
- `k` (`int32`): Input parameter of type `int32`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `w` (`Ptr`): Input parameter of type `Ptr`.
- `bias` (`Ptr`): Input parameter of type `Ptr`.
- `hasBias` (`int32`): Input parameter of type `int32`.
- `actTag` (`int32`): Input parameter of type `int32`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlLinearBiasActF64(m: int32, n: int32, k: int32, x: Ptr, w: Ptr, bias: Ptr, hasBias: int32, actTag: int32, out: Ptr) -> nil
```

### `func extUpmlLinearBwdF64(m: int32, n: int32, k: int32, x: Ptr, w: Ptr, dOut: Ptr, needBias: int32, dBias: Ptr, needDx: int32, dX: Ptr, needDw: int32, dW: Ptr) -> nil`

External native fused linear/matmul backward kernel (dBias, dX, dW).

Parameters:

- `m` (`int32`): Input parameter of type `int32`.
- `n` (`int32`): Input parameter of type `int32`.
- `k` (`int32`): Input parameter of type `int32`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `w` (`Ptr`): Input parameter of type `Ptr`.
- `dOut` (`Ptr`): Input parameter of type `Ptr`.
- `needBias` (`int32`): Input parameter of type `int32`.
- `dBias` (`Ptr`): Input parameter of type `Ptr`.
- `needDx` (`int32`): Input parameter of type `int32`.
- `dX` (`Ptr`): Input parameter of type `Ptr`.
- `needDw` (`int32`): Input parameter of type `int32`.
- `dW` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlLinearBwdF64(m: int32, n: int32, k: int32, x: Ptr, w: Ptr, dOut: Ptr, needBias: int32, dBias: Ptr, needDx: int32, dX: Ptr, needDw: int32, dW: Ptr) -> nil
```

### `func extUpmlGeluF64(n: int64, x: Ptr, out: Ptr) -> nil`

External native vectorized Padé GELU activation.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlGeluF64(n: int64, x: Ptr, out: Ptr) -> nil
```

### `func extUpmlReluFwdF64(n: int64, x: Ptr, out: Ptr) -> nil`

External native vectorized ReLU forward pass.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlReluFwdF64(n: int64, x: Ptr, out: Ptr) -> nil
```

### `func extUpmlReluBwdF64(n: int64, x: Ptr, dOut: Ptr, dIn: Ptr) -> nil`

External native vectorized ReLU backward accumulation.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `dOut` (`Ptr`): Input parameter of type `Ptr`.
- `dIn` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlReluBwdF64(n: int64, x: Ptr, dOut: Ptr, dIn: Ptr) -> nil
```

### `func extUpmlMseFwdF64(n: int64, pred: Ptr, tgt: Ptr) -> float64`

External native vectorized MSE loss forward pass.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `pred` (`Ptr`): Input parameter of type `Ptr`.
- `tgt` (`Ptr`): Input parameter of type `Ptr`.

Returns: Returns a `float64` value.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlMseFwdF64(n: int64, pred: Ptr, tgt: Ptr) -> float64
```

### `func extUpmlMseBwdF64(n: int64, pred: Ptr, tgt: Ptr, scale: float64, dPred: Ptr) -> nil`

External native vectorized MSE loss backward gradient accumulation.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `pred` (`Ptr`): Input parameter of type `Ptr`.
- `tgt` (`Ptr`): Input parameter of type `Ptr`.
- `scale` (`float64`): Input parameter of type `float64`.
- `dPred` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlMseBwdF64(n: int64, pred: Ptr, tgt: Ptr, scale: float64, dPred: Ptr) -> nil
```

### `func extUpmlAddBias2dF64(m: int32, n: int32, x: Ptr, bias: Ptr, out: Ptr) -> nil`

External native 2D row-broadcast bias addition.

Parameters:

- `m` (`int32`): Input parameter of type `int32`.
- `n` (`int32`): Input parameter of type `int32`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `bias` (`Ptr`): Input parameter of type `Ptr`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAddBias2dF64(m: int32, n: int32, x: Ptr, bias: Ptr, out: Ptr) -> nil
```

### `func extUpmlResidualLayerNormF64(rows: int32, cols: int32, x: Ptr, res: Ptr, gamma: Ptr, beta: Ptr, eps: float64, out: Ptr) -> nil`

External native fused residual addition and LayerNorm.

Parameters:

- `rows` (`int32`): Input parameter of type `int32`.
- `cols` (`int32`): Input parameter of type `int32`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `res` (`Ptr`): Input parameter of type `Ptr`.
- `gamma` (`Ptr`): Input parameter of type `Ptr`.
- `beta` (`Ptr`): Input parameter of type `Ptr`.
- `eps` (`float64`): Input parameter of type `float64`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlResidualLayerNormF64(rows: int32, cols: int32, x: Ptr, res: Ptr, gamma: Ptr, beta: Ptr, eps: float64, out: Ptr) -> nil
```

### `func extUpmlRmsNormF64(rows: int32, cols: int32, x: Ptr, weight: Ptr, eps: float64, out: Ptr) -> nil`

External native vectorized RMSNorm.

Parameters:

- `rows` (`int32`): Input parameter of type `int32`.
- `cols` (`int32`): Input parameter of type `int32`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `weight` (`Ptr`): Input parameter of type `Ptr`.
- `eps` (`float64`): Input parameter of type `float64`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlRmsNormF64(rows: int32, cols: int32, x: Ptr, weight: Ptr, eps: float64, out: Ptr) -> nil
```

### `func extUpmlMhaHeadsF64(seqLen: int32, dModel: int32, headDim: int32, h0: int32, h1: int32, causal: int32, q: Ptr, k: Ptr, v: Ptr, out: Ptr) -> nil`

External native Flash-style tiled causal/full Multi-Head Attention over head range [h0, h1).

Parameters:

- `seqLen` (`int32`): Input parameter of type `int32`.
- `dModel` (`int32`): Input parameter of type `int32`.
- `headDim` (`int32`): Input parameter of type `int32`.
- `h0` (`int32`): Input parameter of type `int32`.
- `h1` (`int32`): Input parameter of type `int32`.
- `causal` (`int32`): Input parameter of type `int32`.
- `q` (`Ptr`): Input parameter of type `Ptr`.
- `k` (`Ptr`): Input parameter of type `Ptr`.
- `v` (`Ptr`): Input parameter of type `Ptr`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlMhaHeadsF64(seqLen: int32, dModel: int32, headDim: int32, h0: int32, h1: int32, causal: int32, q: Ptr, k: Ptr, v: Ptr, out: Ptr) -> nil
```

### `func extUpmlInt8GemvF64(outDim: int32, inDim: int32, qBytes: Ptr, scales: Ptr, x: Ptr, out: Ptr) -> nil`

External native 1-byte INT8 quantized GEMV kernel.

Parameters:

- `outDim` (`int32`): Input parameter of type `int32`.
- `inDim` (`int32`): Input parameter of type `int32`.
- `qBytes` (`Ptr`): Input parameter of type `Ptr`.
- `scales` (`Ptr`): Input parameter of type `Ptr`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlInt8GemvF64(outDim: int32, inDim: int32, qBytes: Ptr, scales: Ptr, x: Ptr, out: Ptr) -> nil
```

### `func extUpmlAdamwStepF64M32(n: int64, p: Ptr, g: Ptr, m: Ptr, v: Ptr, b1: float64, om1: float64, b2: float64, om2: float64, effStep: float64, effEps: float64, decay: float64) -> nil`

External native fused bias-corrected AdamW parameter sweep with compact FP32 moments.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `p` (`Ptr`): Input parameter of type `Ptr`.
- `g` (`Ptr`): Input parameter of type `Ptr`.
- `m` (`Ptr`): Input parameter of type `Ptr`.
- `v` (`Ptr`): Input parameter of type `Ptr`.
- `b1` (`float64`): Input parameter of type `float64`.
- `om1` (`float64`): Input parameter of type `float64`.
- `b2` (`float64`): Input parameter of type `float64`.
- `om2` (`float64`): Input parameter of type `float64`.
- `effStep` (`float64`): Input parameter of type `float64`.
- `effEps` (`float64`): Input parameter of type `float64`.
- `decay` (`float64`): Input parameter of type `float64`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAdamwStepF64M32(n: int64, p: Ptr, g: Ptr, m: Ptr, v: Ptr, b1: float64, om1: float64, b2: float64, om2: float64, effStep: float64, effEps: float64, decay: float64) -> nil
```

### `func extUpmlAdamwStepF64Mv32(n: int64, p: Ptr, g: Ptr, mv: Ptr, b1: float64, om1: float64, b2: float64, om2: float64, effStep: float64, effEps: float64, decay: float64) -> nil`

External native 2x-unrolled L2-resident AdamW parameter sweep with interleaved FP32 (m, v) tile buffer.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `p` (`Ptr`): Input parameter of type `Ptr`.
- `g` (`Ptr`): Input parameter of type `Ptr`.
- `mv` (`Ptr`): Input parameter of type `Ptr`.
- `b1` (`float64`): Input parameter of type `float64`.
- `om1` (`float64`): Input parameter of type `float64`.
- `b2` (`float64`): Input parameter of type `float64`.
- `om2` (`float64`): Input parameter of type `float64`.
- `effStep` (`float64`): Input parameter of type `float64`.
- `effEps` (`float64`): Input parameter of type `float64`.
- `decay` (`float64`): Input parameter of type `float64`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAdamwStepF64Mv32(n: int64, p: Ptr, g: Ptr, mv: Ptr, b1: float64, om1: float64, b2: float64, om2: float64, effStep: float64, effEps: float64, decay: float64) -> nil
```

### `func extUpmlSgdStepF64(n: int64, p: Ptr, g: Ptr, vel: Ptr, lr: float64, momentum: float64, weightDecay: float64) -> nil`

External native fused SGD parameter update with momentum and weight decay.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `p` (`Ptr`): Input parameter of type `Ptr`.
- `g` (`Ptr`): Input parameter of type `Ptr`.
- `vel` (`Ptr`): Input parameter of type `Ptr`.
- `lr` (`float64`): Input parameter of type `float64`.
- `momentum` (`float64`): Input parameter of type `float64`.
- `weightDecay` (`float64`): Input parameter of type `float64`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlSgdStepF64(n: int64, p: Ptr, g: Ptr, vel: Ptr, lr: float64, momentum: float64, weightDecay: float64) -> nil
```

### `func extUpmlZeroF32(n: int64, dst: Ptr) -> nil`

External native zero-fill routine for contiguous float32 buffers.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `dst` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlZeroF32(n: int64, dst: Ptr) -> nil
```

### `func extUpmlF64ToF32(n: int64, src: Ptr, dst: Ptr) -> nil`

External native vectorized float64-to-float32 buffer conversion.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `src` (`Ptr`): Input parameter of type `Ptr`.
- `dst` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlF64ToF32(n: int64, src: Ptr, dst: Ptr) -> nil
```

### `func extUpmlF32ToF64(n: int64, src: Ptr, dst: Ptr) -> nil`

External native vectorized float32-to-float64 buffer conversion.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `src` (`Ptr`): Input parameter of type `Ptr`.
- `dst` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlF32ToF64(n: int64, src: Ptr, dst: Ptr) -> nil
```

### `func extUpmlSumF32(n: int64, src: Ptr) -> float64`

External native vectorized FP64-accumulated sum over a contiguous float32 buffer.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `src` (`Ptr`): Input parameter of type `Ptr`.

Returns: Returns a `float64` value.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlSumF32(n: int64, src: Ptr) -> float64
```

### `func extUpmlReadF32Elem(src: Ptr, idx: int64) -> float64`

External native single-element float32 read helper.

Parameters:

- `src` (`Ptr`): Input parameter of type `Ptr`.
- `idx` (`int64`): Input parameter of type `int64`.

Returns: Returns a `float64` value.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlReadF32Elem(src: Ptr, idx: int64) -> float64
```

### `func extUpmlWriteF32Elem(dst: Ptr, idx: int64, val: float64) -> nil`

External native single-element float32 write helper.

Parameters:

- `dst` (`Ptr`): Input parameter of type `Ptr`.
- `idx` (`int64`): Input parameter of type `int64`.
- `val` (`float64`): Input parameter of type `float64`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlWriteF32Elem(dst: Ptr, idx: int64, val: float64) -> nil
```

### `func extUpmlLinearBiasActF32(m: int32, n: int32, k: int32, x: Ptr, w: Ptr, bias: Ptr, hasBias: int32, actTag: int32, out: Ptr) -> nil`

External native direct FP32 fused linear + bias + activation kernel.

Parameters:

- `m` (`int32`): Input parameter of type `int32`.
- `n` (`int32`): Input parameter of type `int32`.
- `k` (`int32`): Input parameter of type `int32`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `w` (`Ptr`): Input parameter of type `Ptr`.
- `bias` (`Ptr`): Input parameter of type `Ptr`.
- `hasBias` (`int32`): Input parameter of type `int32`.
- `actTag` (`int32`): Input parameter of type `int32`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlLinearBiasActF32(m: int32, n: int32, k: int32, x: Ptr, w: Ptr, bias: Ptr, hasBias: int32, actTag: int32, out: Ptr) -> nil
```

### `func extUpmlLinearBwdF32(m: int32, n: int32, k: int32, x: Ptr, w: Ptr, dOut: Ptr, needBias: int32, dBias: Ptr, needDx: int32, dX: Ptr, needDw: int32, dW: Ptr) -> nil`

External native direct FP32 linear backward kernel (dBias, dX, dW).

Parameters:

- `m` (`int32`): Input parameter of type `int32`.
- `n` (`int32`): Input parameter of type `int32`.
- `k` (`int32`): Input parameter of type `int32`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `w` (`Ptr`): Input parameter of type `Ptr`.
- `dOut` (`Ptr`): Input parameter of type `Ptr`.
- `needBias` (`int32`): Input parameter of type `int32`.
- `dBias` (`Ptr`): Input parameter of type `Ptr`.
- `needDx` (`int32`): Input parameter of type `int32`.
- `dX` (`Ptr`): Input parameter of type `Ptr`.
- `needDw` (`int32`): Input parameter of type `int32`.
- `dW` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlLinearBwdF32(m: int32, n: int32, k: int32, x: Ptr, w: Ptr, dOut: Ptr, needBias: int32, dBias: Ptr, needDx: int32, dX: Ptr, needDw: int32, dW: Ptr) -> nil
```

### `func extUpmlReluFwdF32(n: int64, x: Ptr, out: Ptr) -> nil`

External native direct FP32 ReLU forward kernel.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `out` (`Ptr`): Input parameter of type `Ptr`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlReluFwdF32(n: int64, x: Ptr, out: Ptr) -> nil
```

### `func extUpmlReluBwdF32(n: int64, x: Ptr, dOut: Ptr, dIn: Ptr, overwrite: int32) -> nil`

External native direct FP32 ReLU backward kernel with overwrite mode.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `x` (`Ptr`): Input parameter of type `Ptr`.
- `dOut` (`Ptr`): Input parameter of type `Ptr`.
- `dIn` (`Ptr`): Input parameter of type `Ptr`.
- `overwrite` (`int32`): Input parameter of type `int32`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlReluBwdF32(n: int64, x: Ptr, dOut: Ptr, dIn: Ptr, overwrite: int32) -> nil
```

### `func extUpmlMseFwdF32(n: int64, pred: Ptr, tgt: Ptr) -> float64`

External native direct FP32 MSE loss forward kernel.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `pred` (`Ptr`): Input parameter of type `Ptr`.
- `tgt` (`Ptr`): Input parameter of type `Ptr`.

Returns: Returns a `float64` value.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlMseFwdF32(n: int64, pred: Ptr, tgt: Ptr) -> float64
```

### `func extUpmlMseBwdF32(n: int64, pred: Ptr, tgt: Ptr, scale: float64, dPred: Ptr, overwrite: int32) -> nil`

External native direct FP32 MSE loss backward kernel with overwrite mode.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `pred` (`Ptr`): Input parameter of type `Ptr`.
- `tgt` (`Ptr`): Input parameter of type `Ptr`.
- `scale` (`float64`): Input parameter of type `float64`.
- `dPred` (`Ptr`): Input parameter of type `Ptr`.
- `overwrite` (`int32`): Input parameter of type `int32`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlMseBwdF32(n: int64, pred: Ptr, tgt: Ptr, scale: float64, dPred: Ptr, overwrite: int32) -> nil
```

### `func extUpmlAdamwStepF32(n: int64, p: Ptr, g: Ptr, mv: Ptr, b1: float64, om1: float64, b2: float64, om2: float64, effStep: float64, effEps: float64, decay: float64) -> nil`

External native direct FP32 L2-resident bias-corrected AdamW parameter sweep.

Parameters:

- `n` (`int64`): Input parameter of type `int64`.
- `p` (`Ptr`): Input parameter of type `Ptr`.
- `g` (`Ptr`): Input parameter of type `Ptr`.
- `mv` (`Ptr`): Input parameter of type `Ptr`.
- `b1` (`float64`): Input parameter of type `float64`.
- `om1` (`float64`): Input parameter of type `float64`.
- `b2` (`float64`): Input parameter of type `float64`.
- `om2` (`float64`): Input parameter of type `float64`.
- `effStep` (`float64`): Input parameter of type `float64`.
- `effEps` (`float64`): Input parameter of type `float64`.
- `decay` (`float64`): Input parameter of type `float64`.

```up
# Low-level FFI binding invoked automatically by up.ml SIMD kernels
# Signature: func extUpmlAdamwStepF32(n: int64, p: Ptr, g: Ptr, mv: Ptr, b1: float64, om1: float64, b2: float64, om2: float64, effStep: float64, effEps: float64, decay: float64) -> nil
```

### `func mlNativeProbeMode() -> int`

Probe and cache availability of the optional native C/SIMD kernel library at runtime. Honors UP_ML_NO_NATIVE=1 to force pure-up execution and UP_ML_NATIVE_LIB=/path/to/lib for custom builds.

Returns: Mode code: 2 when native SIMD kernels are active, or 1 for pure-up fallback.

```up
import { mlNativeProbeMode } from up.ml

func main() {
    out = mlNativeProbeMode()
    print(out)
}
```

### `func mlResetNativeProbe() -> nil`

Reset the cached native SIMD backend probe state (useful after toggling UP_ML_NO_NATIVE or UP_ML_NATIVE_LIB).

```up
import { mlResetNativeProbe } from up.ml

func main() {
    mlResetNativeProbe()
}
```

### `func mlSetForcePureUp(force: bool) -> nil`

Force pure-up execution (when force is true) or re-enable runtime native SIMD probing (when force is false).

Parameters:

- `force` (`bool`): True to bypass native SIMD kernels and execute pure-up fallbacks.

```up
import { mlSetForcePureUp } from up.ml

func main() {
    mlSetForcePureUp(false)
}
```

### `func mlNativeIsAvailable() -> bool => mlNativeProbeMode() >= 2 ## Return the active up.ml CPU kernel backend identifier ("native-simd" or "pure-up"). ## @return Active backend name. func mlNativeBackend() -> str`

Return true when the optional native C/SIMD kernel library is loaded and active.

Returns: True when native SIMD kernels are active.

```up
import { mlNativeIsAvailable } from up.ml

func main() {
    out = mlNativeIsAvailable()
    print(out)
}
```

### `func mlNativeBackend() -> str`

Return the active up.ml CPU kernel backend identifier ("native-simd" or "pure-up").

Returns: Active backend name.

```up
import { mlNativeBackend } from up.ml

func main() {
    out = mlNativeBackend()
    print(out)
}
```

### `func mlAccelKind() -> int`

Return the active hardware accelerator kind (0 = CPU SIMD or pure-up, 1 = CUDA cuBLAS, 2 = Apple Accelerate AMX / MPS).

Returns: Integer accelerator kind code.

```up
import { mlAccelKind } from up.ml

func main() {
    out = mlAccelKind()
    print(out)
}
```

### `func mlNativeHasCuda() -> bool`

Return true when real NVIDIA CUDA + cuBLAS compute acceleration is initialized in the native backend.

Returns: True when CUDA cuBLAS is active.

```up
import { mlNativeHasCuda } from up.ml

func main() {
    out = mlNativeHasCuda()
    print(out)
}
```

### `func mlNativeHasMps() -> bool`

Return true when Apple Silicon Metal/MPS + Accelerate AMX compute acceleration is initialized in the native backend.

Returns: True when Apple Accelerate AMX / Metal MPS is active.

```up
import { mlNativeHasMps } from up.ml

func main() {
    out = mlNativeHasMps()
    print(out)
}
```

### `func mlAccelBackend() -> str`

Return the active execution backend identifier ("web-es2022", "cuda-cublas", "mps-accelerate", "native-simd", or "pure-up").

Returns: Canonical active execution backend string.

```up
import { mlAccelBackend } from up.ml

func main() {
    out = mlAccelBackend()
    print(out)
}
```

### `func mlAccelName() -> str`

Return the human-readable hardware accelerator name detected at runtime.

Returns: Detected hardware backend name (for example, GPU or CPU SIMD model).

```up
import { mlAccelName } from up.ml

func main() {
    out = mlAccelName()
    print(out)
}
```

### `func mlAccelDispatchCount() -> int`

Return the cumulative count of GEMM, Linear, Conv2D, and Attention calls dispatched to CUDA cuBLAS or Apple Accelerate AMX.

Returns: Hardware accelerator dispatch count.

```up
import { mlAccelDispatchCount } from up.ml

func main() {
    out = mlAccelDispatchCount()
    print(out)
}
```

### `func mlAccelResetStats() -> nil`

Reset the hardware accelerator dispatch counter to zero.

```up
import { mlAccelResetStats } from up.ml

func main() {
    mlAccelResetStats()
}
```

### `func mlAccelSetGpuThreshold(threshold: int) -> nil`

Set the minimum m*n*k GEMM operation count threshold before offloading to NVIDIA CUDA cuBLAS.

Parameters:

- `threshold` (`int`): Minimum m*n*k work count (clamped to >= 1).

```up
import { mlAccelSetGpuThreshold } from up.ml

func main() {
    mlAccelSetGpuThreshold(4)
}
```

### `func mlPadeTanh(x: float) -> float`

Evaluate the Padé [9/8] rational hyperbolic tangent approximation (max error < 3e-7 across all reals).

Parameters:

- `x` (`float`): Scalar real input.

Returns: Approximated tanh(x) in [-1.0, 1.0].

```up
import { mlPadeTanh } from up.ml

func main() {
    out = mlPadeTanh(0.5)
    print(out)
}
```

## Tensor Core Storage & Views {#tensor-core}

Source: `src/tensor_core.up`. Core N-dimensional Tensor class, contiguous/strided metadata, FP32/FP64 buffers, OpKind, and TapeNode.

```up
import { Tensor, deviceCpu } from up.ml

func main() {
    x = Tensor(-1, [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], true, deviceCpu())
    print("numel:", x.numel(), "contiguous:", x.isContiguous())
}
```

### `enum OpKind`

Operation tag recorded on the reverse-mode autograd tape.

```up
import { OpKind } from up.ml

func main() {
    mode = OpKind.Add # also: OpKind.Sub, OpKind.Mul
    print("selected:", mode)
}
```

Variants: `Add`, `Sub`, `Mul`, `Scale`, `Matmul`, `AddBias`, `Linear`, `Relu`, `Gelu`, `Silu`, `Sigmoid`, `Tanh`, `Sum`, `Mean`, `Reshape`, `Transpose2D`, `Softmax`, `LayerNorm`, `RmsNorm`, `Embedding`, `Conv2d`, `MaxPool2d`, `MseLoss`, `HuberLoss`, `CrossEntropy`, `LeakyRelu`, `LogSoftmax`, `ConcatRows`, `L1Loss`, `BceWithLogits`, `KlDiv`

### `func mlComputeSize(shape: List<int>) -> int`

Compute the total number of scalar elements for a given tensor shape.

Parameters:

- `shape` (`List<int>`): Dimension sizes along each axis.

Returns: Product of all dimension sizes.

```up
import { mlComputeSize } from up.ml

func main() {
    out = mlComputeSize([2, 4])
    print(out)
}
```

### `func mlComputeStrides(shape: List<int>) -> List<int>`

Compute contiguous row-major strides for a given tensor shape.

Parameters:

- `shape` (`List<int>`): Dimension sizes along each axis.

Returns: Stride list matching the rank of shape.

```up
import { mlComputeStrides } from up.ml

func main() {
    out = mlComputeStrides([2, 4])
    print(out)
}
```

### `func mlIsContiguousStrides(shape: List<int>, strides: List<int>) -> bool`

Return true when a stride list matches standard contiguous row-major layout for shape.

Parameters:

- `shape` (`List<int>`): Tensor shape dimensions.
- `strides` (`List<int>`): Strides along each dimension.

Returns: True if contiguous in C-order.

```up
import { mlIsContiguousStrides } from up.ml

func main() {
    out = mlIsContiguousStrides([2, 4], [1, 2, 3, 4])
    print(out)
}
```

### `func mlIdentityTensor(t: Tensor) -> Tensor`

Stateless identity helper used as default no-op checkpoint callback on normal Tensor instances.

Parameters:

- `t` (`Tensor`): Input Tensor.

Returns: Same Tensor unchanged.

```up
import { mlIdentityTensor, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = mlIdentityTensor(x)
    print(out)
}
```

### `class Tensor`

N-dimensional floating-point tensor carrying shape, strides, data, gradient buffer, dynamic autograd DAG links, dtype, and device placement.

Parameters:

- `id` (`int`): AutogradEngine tensor identifier (-1 for standalone dynamic-graph tensors).
- `shape` (`List<int>`): Tensor dimensions.
- `data` (`List<float>`): Flat row-major element values.
- `requiresGrad` (`bool`): Whether gradients should be accumulated during backward.
- `dev` (`Device`): Compute device descriptor.

```up
import { Tensor, deviceCpu } from up.ml

func main() {
    x = Tensor(-1, [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], true, deviceCpu())
    print("numel:", x.numel(), "contiguous:", x.isContiguous())
}
```

#### `Tensor.init(id: int, shape: List<int>, data: List<float>, requiresGrad: bool, dev: Device)`

Construct a Tensor with an explicit tape ID, shape, backing buffer, and device.

Parameters:

- `id` (`int`): AutogradEngine tensor identifier (-1 for standalone dynamic-graph tensors).
- `shape` (`List<int>`): Tensor dimensions.
- `data` (`List<float>`): Flat row-major element values.
- `requiresGrad` (`bool`): Whether gradients should be accumulated during backward.
- `dev` (`Device`): Compute device descriptor.

#### `Tensor.gradF32Ptr() -> Ptr => this.gradF32.ptr().offset(128)`

Return the 128-byte staggered native pointer to the FP32 gradient buffer (avoids 4KB L1D aliasing with dataF32).

Returns: Native pointer to the first float32 gradient element.

#### `Tensor.isContiguous() -> bool`

Return true when this tensor has contiguous row-major strides.

Returns: Contiguity flag.

#### `Tensor.toF32() -> Tensor`

Convert this tensor in place to compact 4-byte native IEEE-754 FP32 storage when native SIMD is active.

Returns: This tensor (chainable).

#### `Tensor.toF64() -> Tensor`

Materialize native FP32 data and gradient buffers back into List<float> FP64 storage.

Returns: This tensor (chainable).

#### `Tensor.setDataF32(vals: List<float>) -> nil`

Populate tensor values from a List<float> into native FP32 storage (or FP64 when pure-up fallback is active).

Parameters:

- `vals` (`List<float>`): Flat row-major element values matching tensor size.

#### `Tensor.setGradF32(vals: List<float>) -> nil`

Populate tensor gradients from a List<float> into native FP32 storage (or FP64 when pure-up fallback is active).

Parameters:

- `vals` (`List<float>`): Flat row-major gradient values matching tensor size.

#### `Tensor.zeroGrad() -> nil`

Reset every element of the gradient buffer to 0.0.

#### `Tensor.ensureGrad() -> nil`

Ensure the gradient buffer is allocated with length matching size.

#### `Tensor.ndim() -> int`

Return the number of dimensions (rank) of the tensor.

Returns: Tensor rank.

#### `Tensor.numel() -> int`

Return the total number of scalar elements in the tensor.

Returns: Element count.

#### `Tensor.item() -> float`

Return the first scalar element of the tensor (or 0.0 if empty).

Returns: Scalar float value.

#### `Tensor.sumValue() -> float`

Return the FP64-accumulated sum of all elements in the tensor (works in both FP32 and FP64 modes).

Returns: Scalar sum of all tensor elements.

#### `Tensor.to(dev: Device) -> Tensor`

Clone the tensor and its gradient buffer onto a target compute device.

Parameters:

- `dev` (`Device`): Destination Device descriptor.

Returns: New Tensor placed on dev.

#### `Tensor.detach() -> Tensor`

Return a cloned Tensor detached from the autograd graph with requiresGrad set to false.

Returns: Detached Tensor copy.

#### `Tensor.rows() -> int`

Return the size of dimension 0 (or 0 for empty shapes).

Returns: Row count.

#### `Tensor.cols() -> int`

Return the size of dimension 1 (or 1 for 1D tensors).

Returns: Column count.

### `class TapeNode`

Single recorded forward operation on the reverse-mode autograd tape.

Parameters:

- `op` (`int`): OpKind enum value.
- `a` (`int`): First input tensor ID.
- `b` (`int`): Second input tensor ID (or -1 if unary).
- `outId` (`int`): Output tensor ID.
- `sc` (`float`): Auxiliary scalar constant.
- `ints` (`List<int>`): Auxiliary integer metadata (shapes, indices).
- `floats` (`List<float>`): Auxiliary float metadata (cached activations or stats).

```up
import { TapeNode } from up.ml

func main() {
    obj = TapeNode(4, 4, 4, 8, 0.5, [1, 2, 3, 4], [0.1, 0.2, 0.3, 0.4])
    print(obj)
}
```

#### `TapeNode.init(op: int, a: int, b: int, outId: int, sc: float, ints: List<int>, floats: List<float>)`

Construct a TapeNode capturing input IDs, output ID, and auxiliary backward metadata.

Parameters:

- `op` (`int`): OpKind enum value.
- `a` (`int`): First input tensor ID.
- `b` (`int`): Second input tensor ID (or -1 if unary).
- `outId` (`int`): Output tensor ID.
- `sc` (`float`): Auxiliary scalar constant.
- `ints` (`List<int>`): Auxiliary integer metadata (shapes, indices).
- `floats` (`List<float>`): Auxiliary float metadata (cached activations or stats).

## Tensor Diagnostics, Binary & JSON IO {#tensor-io}

Source: `src/tensor_io.up`. Shape diagnostic formatting, OOM element checks, UPTN binary serialization, and JSON export.

```up
import { randn, mlFormatShape, tensorSerializeBytes, tensorDeserializeBytes } from up.ml

func main() {
    x = randn([2, 4], 11)
    raw = tensorSerializeBytes(x)
    restored = tensorDeserializeBytes(raw)
    print("shape:", mlFormatShape(restored.shape), "bytes:", len(raw))
}
```

### `func mlFormatShape(shape: List<int>) -> str`

Format a tensor shape list as a human-readable string such as "[2, 3]".

Parameters:

- `shape` (`List<int>`): Dimension sizes along each axis.

Returns: Formatted shape string.

```up
import { mlFormatShape } from up.ml

func main() {
    out = mlFormatShape([2, 4])
    print(out)
}
```

### `func mlShapeDiagnostic(layerName: str, expected: str, actual: List<int>) -> str`

Format a standardized diagnostic message containing the layer/op name, expected shape, and actual shape.

Parameters:

- `layerName` (`str`): Name of the layer or tensor operator.
- `expected` (`str`): Human-readable expected shape specification (for example "[B, 16] (B > 0)").
- `actual` (`List<int>`): Actual runtime tensor shape.

Returns: Formatted diagnostic error message string.

```up
import { mlShapeDiagnostic } from up.ml

func main() {
    out = mlShapeDiagnostic("demo", "sample", [1, 2, 3, 4])
    print(out)
}
```

### `func mlCheckedElementCount(layerName: str, shape: List<int>, maxElements: int = 268435456) -> int`

Validate an allocation element count against a safety upper bound to produce a clear OOM diagnostic.

Parameters:

- `layerName` (`str`): Operator or allocator name.
- `shape` (`List<int>`): Requested tensor shape.
- `maxElements` (`int`): Maximum permitted element count (default 268435456).

Returns: Validated total element count.

```up
import { mlCheckedElementCount } from up.ml

func main() {
    out = mlCheckedElementCount("demo", [2, 4], 268435456)
    print(out)
}
```

### `func tensorFormatSummary(t: Tensor) -> str`

Format a compact one-line summary of a Tensor including shape, dtype, device, and min/max/mean statistics.

Parameters:

- `t` (`Tensor`): Input Tensor.

Returns: Human-readable summary string.

```up
import { tensorFormatSummary, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = tensorFormatSummary(x)
    print(out)
}
```

### `func tensorSerializeBytes(t: Tensor) -> Bytes`

Serialize a Tensor (magic "UPTN", version, rank, shape dims, F64 payload) into a compact binary Bytes buffer.

Parameters:

- `t` (`Tensor`): Source Tensor (F64 or F32).

Returns: Binary Bytes payload.

```up
import { tensorSerializeBytes, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = tensorSerializeBytes(x)
    print(out)
}
```

### `func tensorDeserializeBytes(raw: Bytes, requiresGrad: bool = false, dev: Device = deviceCpu()) -> Tensor`

Deserialize a Tensor from binary Bytes produced by tensorSerializeBytes.

Parameters:

- `raw` (`Bytes`): Serialized UPTN Bytes buffer.
- `requiresGrad` (`bool`): Whether the reconstructed tensor should track gradients.
- `dev` (`Device`): Target Device (default CPU).

Returns: Reconstructed Tensor.

```up
import { tensorDeserializeBytes, deviceCpu } from up.ml

func main() {
    out = tensorDeserializeBytes(rawBytes, false, deviceCpu())
    print(out)
}
```

### `func tensorToJson(t: Tensor) -> str`

Serialize a Tensor's metadata and flat values into a JSON string.

Parameters:

- `t` (`Tensor`): Source Tensor.

Returns: JSON string representation.

```up
import { tensorToJson, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = tensorToJson(x)
    print(out)
}
```

## Tensor Broadcasting & Strided Indexing {#tensor-index}

Source: `src/tensor_index.up`. N-D broadcast shape/stride calculation, zero-copy transpose views, contiguous materialization, slicing, gather, and scatter.

```up
import { randn, tensorBroadcastShapes, tensorTransposeView, tensorContiguous } from up.ml

func main() {
    x = randn([2, 3], 7)
    t = tensorTransposeView(x, 0, 1)
    c = tensorContiguous(t)
    bc = tensorBroadcastShapes([2, 1], [1, 3])
    print("broadcast rank:", len(bc), "transposed numel:", c.numel())
}
```

### `func tensorBroadcastShapes(shapeA: List<int>, shapeB: List<int>) -> List<int>`

Compute the NumPy/PyTorch-compatible broadcast shape for two input shapes.

Parameters:

- `shapeA` (`List<int>`): First tensor shape.
- `shapeB` (`List<int>`): Second tensor shape.

Returns: Broadcast output shape.

```up
import { tensorBroadcastShapes } from up.ml

func main() {
    out = tensorBroadcastShapes([2, 4], [2, 4])
    print(out)
}
```

### `func tensorBroadcastStrides(srcShape: List<int>, targetShape: List<int>) -> List<int>`

Compute broadcast-adjusted strides aligning a source shape to a target broadcast shape.

Parameters:

- `srcShape` (`List<int>`): Original tensor shape.
- `targetShape` (`List<int>`): Target broadcast shape of rank >= len(srcShape).

Returns: Stride list of length len(targetShape) with 0 along broadcast axes.

```up
import { tensorBroadcastStrides } from up.ml

func main() {
    out = tensorBroadcastStrides([2, 4], [2, 4])
    print(out)
}
```

### `func mlFlatToCoords(flatIdx: int, shape: List<int>) -> List<int>`

Convert a flat row-major index into multi-dimensional coordinates for shape.

Parameters:

- `flatIdx` (`int`): Non-negative flat index.
- `shape` (`List<int>`): Tensor shape dimensions.

Returns: Coordinate list matching len(shape).

```up
import { mlFlatToCoords } from up.ml

func main() {
    out = mlFlatToCoords(4, [2, 4])
    print(out)
}
```

### `func mlCoordsToFlat(coords: List<int>, strides: List<int>) -> int`

Convert multi-dimensional coordinates to a flat buffer offset using arbitrary strides.

Parameters:

- `coords` (`List<int>`): Per-axis indices.
- `strides` (`List<int>`): Per-axis strides.

Returns: Linear element offset.

```up
import { mlCoordsToFlat } from up.ml

func main() {
    out = mlCoordsToFlat([1, 2, 3, 4], [1, 2, 3, 4])
    print(out)
}
```

### `func tensorTransposeView(t: Tensor, dim0: int, dim1: int) -> Tensor`

Create a zero-copy strided transpose view swapping axes dim0 and dim1 without copying data.

Parameters:

- `t` (`Tensor`): Input Tensor.
- `dim0` (`int`): First axis index (supports negative indexing).
- `dim1` (`int`): Second axis index (supports negative indexing).

Returns: Strided (possibly non-contiguous) Tensor view sharing t.data.

```up
import { tensorTransposeView, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = tensorTransposeView(x, 8, 8)
    print(out)
}
```

### `func tensorContiguous(t: Tensor) -> Tensor`

Materialize any strided or non-contiguous Tensor into a contiguous C-order Tensor copy.

Parameters:

- `t` (`Tensor`): Input Tensor (contiguous or strided view).

Returns: Contiguous Tensor with identical logical elements.

```up
import { tensorContiguous, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = tensorContiguous(x)
    print(out)
}
```

### `func tensorSliceView(t: Tensor, axis: int, start: int, end: int, step: int = 1) -> Tensor`

Extract a strided slice along axis [start, end) with positive step and materialize a contiguous Tensor.

Parameters:

- `t` (`Tensor`): Input Tensor.
- `axis` (`int`): Target dimension index (supports negative indexing).
- `start` (`int`): Inclusive start index.
- `end` (`int`): Exclusive end index.
- `step` (`int`): Positive stride step (default 1).

Returns: Contiguous sliced Tensor.

```up
import { tensorSliceView, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = tensorSliceView(x, -1, 4, 4, 1)
    print(out)
}
```

### `func tensorGather(t: Tensor, axis: int, indices: List<int>) -> Tensor`

Gather rows or slices along axis using integer index list.

Parameters:

- `t` (`Tensor`): Source Tensor.
- `axis` (`int`): Axis to index along (supports negative indexing).
- `indices` (`List<int>`): Non-negative indices along axis.

Returns: Contiguous gathered Tensor.

```up
import { tensorGather, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = tensorGather(x, -1, [1, 2, 3, 4])
    print(out)
}
```

### `func tensorScatterAdd(dst: Tensor, axis: int, indices: List<int>, src: Tensor) -> Tensor`

Scatter-add values from src into a cloned copy of dst along axis at specified indices.

Parameters:

- `dst` (`Tensor`): Destination base Tensor.
- `axis` (`int`): Target scatter axis (supports negative indexing).
- `indices` (`List<int>`): Index per slice along axis matching src.shape[axis].
- `src` (`Tensor`): Source Tensor to add into dst.

Returns: New Tensor containing dst + scattered src.

```up
import { tensorScatterAdd, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = tensorScatterAdd(x, -1, [1, 2, 3, 4], x)
    print(out)
}
```

## Tape Autograd Backward Kernels {#tensor-bwd}

Source: `src/tensor_bwd.up`. Modular reverse-mode VJP kernels for tape arithmetic, matmul, activations, norms, spatial ops, and losses.

```up
import { AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = eng.makeTensor([2, 2], [1.0, -2.0, 3.0, 0.5], true)
    loss = eng.mean(eng.relu(x))
    eng.backward(loss)
    print("dLoss/dx[0]:", x.grad[0])
}
```

### `func mlConv2dFwdKernel(x: Tensor, w: Tensor, stride: int, pad: int, oh: int, ow: int) -> List<float>`

Pure-up + native SIMD 2D spatial convolution forward kernel for [C_in, H, W] x [C_out, C_in, KH, KW].

Parameters:

- `x` (`Tensor`): Input feature map tensor.
- `w` (`Tensor`): Kernel weight tensor.
- `stride` (`int`): Convolution stride.
- `pad` (`int`): Symmetric zero-padding.
- `oh` (`int`): Output height.
- `ow` (`int`): Output width.

Returns: Flat output buffer of length C_out * oh * ow.

```up
import { mlConv2dFwdKernel, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    weight = randn([4, 4], 2, 0.5, true)
    out = mlConv2dFwdKernel(x, weight, 1, 0, 4, 4)
    print(out)
}
```

### `func mlTapeBackwardArith(tensors: List<Tensor>, nd: TapeNode, out: Tensor, a: Tensor) -> bool`

Backward VJP helper for tape arithmetic, matmul, linear, transpose, reshape, and concat ops.

Parameters:

- `tensors` (`List<Tensor>`): Engine tensor registry list.
- `nd` (`TapeNode`): Recorded TapeNode being differentiated.
- `out` (`Tensor`): Output tensor of nd.
- `a` (`Tensor`): Primary input tensor of nd.

Returns: True if op was handled.

```up
import { mlTapeBackwardArith, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = mlTapeBackwardArith([x], nd, x, x)
    print(out)
}
```

### `func mlTapeBackwardLinear(tensors: List<Tensor>, nd: TapeNode, out: Tensor, a: Tensor) -> nil`

Backward VJP kernel for Matmul and fused Linear ops (both FP32/FP64 native SIMD and pure-up fallback).

Parameters:

- `tensors` (`List<Tensor>`): Engine tensor registry list.
- `nd` (`TapeNode`): Recorded TapeNode.
- `out` (`Tensor`): Output tensor.
- `a` (`Tensor`): Left matrix input tensor.

```up
import { mlTapeBackwardLinear, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    mlTapeBackwardLinear([x], nd, x, x)
}
```

### `func mlTapeBackwardActNorm(tensors: List<Tensor>, nd: TapeNode, out: Tensor, a: Tensor) -> bool`

Backward VJP helper for tape activations, reductions, softmax, and normalization ops.

Parameters:

- `tensors` (`List<Tensor>`): Engine tensor registry list.
- `nd` (`TapeNode`): Recorded TapeNode.
- `out` (`Tensor`): Output tensor.
- `a` (`Tensor`): Primary input tensor.

Returns: True if op was handled.

```up
import { mlTapeBackwardActNorm, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = mlTapeBackwardActNorm([x], nd, x, x)
    print(out)
}
```

### `func mlTapeBackwardSpatialLoss(tensors: List<Tensor>, nd: TapeNode, out: Tensor, a: Tensor) -> nil`

Backward VJP helper for tape embedding, spatial conv/pool, and loss ops.

Parameters:

- `tensors` (`List<Tensor>`): Engine tensor registry list.
- `nd` (`TapeNode`): Recorded TapeNode.
- `out` (`Tensor`): Output tensor.
- `a` (`Tensor`): Primary input tensor.

```up
import { mlTapeBackwardSpatialLoss, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    mlTapeBackwardSpatialLoss([x], nd, x, x)
}
```

## Autograd & Tensors (Core Tape) {#tensor}

Source: `src/tensor.up`. Reverse-mode tape AutogradEngine and scoped NoGradGuard.

```up
import { AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    w = eng.randnTensor([4, 2], 0.2, true)
    x = eng.makeTensor([2, 4], [1.0, 0.5, -0.2, 0.8, 0.3, -0.4, 0.9, 0.1], false)
    loss = eng.mean(eng.matmul(x, w))
    eng.backward(loss)
    print("loss:", loss.item(), "grad len:", len(w.grad))
}
```

### `class AutogradEngine`

Tape-based reverse-mode automatic differentiation engine and tensor factory.

Parameters:

- `dev` (`Device`): Target Device descriptor.
- `seed` (`int`): Non-zero PRNG seed (0 defaults to 42).

```up
import { AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    a = eng.makeTensor([2, 2], [1.0, 2.0, 3.0, 4.0], true)
    b = eng.makeTensor([2, 2], [0.5, -0.5, 1.0, 2.0], true)
    loss = eng.mean(eng.matmul(a, b))
    eng.backward(loss)
    print("loss:", loss.item(), "da[0]:", a.grad[0])
}
```

#### `AutogradEngine.init(dev: Device, seed: int)`

Initialize an AutogradEngine bound to a device and deterministic PRNG seed.

Parameters:

- `dev` (`Device`): Target Device descriptor.
- `seed` (`int`): Non-zero PRNG seed (0 defaults to 42).

#### `AutogradEngine.setPrecision(prec: str) -> nil`

Set default tensor storage precision ("fp32" for compact native 4-byte float32 SIMD, or "fp64" for List<float>).

Parameters:

- `prec` (`str`): Target precision identifier ("fp32" or "fp64").

#### `AutogradEngine.randFloat() -> float`

Draw a uniform pseudo-random float in [0.0, 1.0).

Returns: Uniform random float.

#### `AutogradEngine.randn() -> float`

Draw a standard normal pseudo-random float using the Box-Muller transform.

Returns: Standard normal float.

#### `AutogradEngine.clearTape() -> nil`

Clear all recorded forward operations from the autograd tape and recycle intermediate tensors LIFO.

#### `AutogradEngine.arenaStats() -> List<int>`

Return [cachedTensors, totalRecycledCount, liveTensorCount] diagnostics for the engine arena.

Returns: Three-element diagnostic list.

#### `AutogradEngine.inference(body: (AutogradEngine) -> nil) -> nil`

Execute a trailing block with gradient tracking and tape recording disabled on this engine.

Parameters:

- `body`: Trailing block invoked with inference mode active on this engine.

#### `AutogradEngine.makeTensor(shape: List<int>, data: List<float>, requiresGrad: bool) -> Tensor`

Register a new Tensor backed by data on the engine.

Parameters:

- `shape` (`List<int>`): Tensor dimensions.
- `data` (`List<float>`): Flat element buffer.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Newly registered Tensor.

#### `AutogradEngine.makeOpTensor(shape: List<int>, data: List<float>, parentsNeedGrad: bool) -> Tensor`

Wrap an op output tensor: skips gradient buffer allocation and tape registration when gradEnabled is false.

Parameters:

- `shape` (`List<int>`): Tensor dimensions.
- `data` (`List<float>`): Flat element buffer.
- `parentsNeedGrad` (`bool`): Whether any input operand requires gradients.

Returns: Tracked intermediate Tensor in training mode, or detached Tensor in inference mode.

#### `AutogradEngine.acquireTapeTensor(shape: List<int>, sz: int, requiresGrad: bool, zeroData: bool) -> Tensor`

Acquire or allocate an intermediate op output tensor eligible for O(1) LIFO recycling on clearTape().

Parameters:

- `shape` (`List<int>`): Tensor dimensions.
- `sz` (`int`): Flat element count matching shape.
- `requiresGrad` (`bool`): Whether to track gradients.
- `zeroData` (`bool`): When true, zero-initialize reused data buffers.

Returns: Registered intermediate Tensor ready to be filled in place.

#### `AutogradEngine.acquireTapeTensorF32(shape: List<int>, sz: int, requiresGrad: bool) -> Tensor`

Acquire or allocate an intermediate native FP32 op output tensor eligible for O(1) LIFO recycling.

Parameters:

- `shape` (`List<int>`): Tensor dimensions.
- `sz` (`int`): Flat element count matching shape.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Registered intermediate native FP32 Tensor ready to be filled in place.

#### `AutogradEngine.zeros(shape: List<int>, requiresGrad: bool) -> Tensor`

Allocate a zero-initialized Tensor with the specified shape.

Parameters:

- `shape` (`List<int>`): Tensor dimensions.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Zero-filled Tensor.

#### `AutogradEngine.ones(shape: List<int>, requiresGrad: bool) -> Tensor`

Allocate a one-initialized Tensor with the specified shape.

Parameters:

- `shape` (`List<int>`): Tensor dimensions.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: One-filled Tensor.

#### `AutogradEngine.randnTensor(shape: List<int>, scale: float, requiresGrad: bool) -> Tensor`

Allocate a Gaussian-initialized Tensor scaled by scale.

Parameters:

- `shape` (`List<int>`): Tensor dimensions.
- `scale` (`float`): Standard deviation multiplier.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Randomly initialized Tensor.

#### `AutogradEngine.record(op: int, a: int, b: int, out: Tensor, sc: float, ints: List<int>, floats: List<float>) -> nil`

Append a TapeNode when gradient tracking is enabled and out requires gradients.

Parameters:

- `op` (`int`): OpKind enum value.
- `a` (`int`): First input tensor ID.
- `b` (`int`): Second input tensor ID.
- `out` (`Tensor`): Output Tensor.
- `sc` (`float`): Auxiliary scalar value.
- `ints` (`List<int>`): Auxiliary integer metadata.
- `floats` (`List<float>`): Auxiliary float metadata.

#### `AutogradEngine.add(a: Tensor, b: Tensor) -> Tensor`

Compute element-wise tensor addition a + b.

Parameters:

- `a` (`Tensor`): Left operand tensor.
- `b` (`Tensor`): Right operand tensor of matching size.

Returns: Sum tensor.

#### `AutogradEngine.sub(a: Tensor, b: Tensor) -> Tensor`

Compute element-wise tensor subtraction a - b.

Parameters:

- `a` (`Tensor`): Left operand tensor.
- `b` (`Tensor`): Right operand tensor of matching size.

Returns: Difference tensor.

#### `AutogradEngine.mul(a: Tensor, b: Tensor) -> Tensor`

Compute element-wise Hadamard product a * b.

Parameters:

- `a` (`Tensor`): Left operand tensor.
- `b` (`Tensor`): Right operand tensor of matching size.

Returns: Product tensor.

#### `AutogradEngine.scale(a: Tensor, s: float) -> Tensor`

Multiply every element of tensor a by scalar s.

Parameters:

- `a` (`Tensor`): Input tensor.
- `s` (`float`): Scalar multiplier.

Returns: Scaled tensor.

#### `AutogradEngine.addBias(x: Tensor, bias: Tensor) -> Tensor`

Add a 1D bias vector [D] to every row of a 2D tensor [B, D].

Parameters:

- `x` (`Tensor`): Input 2D tensor of shape [B, D].
- `bias` (`Tensor`): 1D bias tensor of shape [D].

Returns: Bias-shifted tensor of shape [B, D].

#### `AutogradEngine.matmul(a: Tensor, b: Tensor) -> Tensor`

Compute 2D matrix multiplication a [M, K] * b [K, N] using native SIMD or hoisted AVX2 loops.

Parameters:

- `a` (`Tensor`): Left matrix tensor of shape [M, K].
- `b` (`Tensor`): Right matrix tensor of shape [K, N].

Returns: Product matrix tensor of shape [M, N].

#### `AutogradEngine.linear(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor`

Compute fused affine projection x [M, K] * weight [K, N] + bias [N] in a single pass.

Parameters:

- `x` (`Tensor`): Input matrix tensor of shape [M, K].
- `weight` (`Tensor`): Weight matrix tensor of shape [K, N].
- `bias` (`Tensor`): Bias vector tensor of shape [N].

Returns: Output matrix tensor of shape [M, N].

#### `AutogradEngine.transpose2D(a: Tensor) -> Tensor`

Transpose a 2D matrix tensor from shape [M, N] to [N, M].

Parameters:

- `a` (`Tensor`): Input 2D tensor.

Returns: Transposed tensor.

#### `AutogradEngine.reshape(a: Tensor, newShape: List<int>) -> Tensor`

Return a tensor with the same flat elements reshaped to newShape.

Parameters:

- `a` (`Tensor`): Input tensor.
- `newShape` (`List<int>`): Target shape with identical total element count.

Returns: Reshaped tensor.

#### `AutogradEngine.relu(a: Tensor) -> Tensor`

Apply the element-wise Rectified Linear Unit activation max(0, x).

Parameters:

- `a` (`Tensor`): Input tensor.

Returns: Activated tensor.

#### `AutogradEngine.gelu(a: Tensor) -> Tensor`

Apply the element-wise tanh-approximated Gaussian Error Linear Unit activation.

Parameters:

- `a` (`Tensor`): Input tensor.

Returns: Activated tensor.

#### `AutogradEngine.silu(a: Tensor) -> Tensor`

Apply the element-wise Sigmoid Linear Unit (Swish) activation x * sigmoid(x).

Parameters:

- `a` (`Tensor`): Input tensor.

Returns: Activated tensor.

#### `AutogradEngine.sigmoid(a: Tensor) -> Tensor`

Apply the element-wise logistic sigmoid activation 1 / (1 + exp(-x)).

Parameters:

- `a` (`Tensor`): Input tensor.

Returns: Activated tensor.

#### `AutogradEngine.tanhAct(a: Tensor) -> Tensor`

Apply the element-wise hyperbolic tangent activation.

Parameters:

- `a` (`Tensor`): Input tensor.

Returns: Activated tensor.

#### `AutogradEngine.sum(a: Tensor) -> Tensor`

Reduce all elements of tensor a to a scalar [1] sum tensor.

Parameters:

- `a` (`Tensor`): Input tensor.

Returns: Scalar sum tensor.

#### `AutogradEngine.mean(a: Tensor) -> Tensor`

Reduce all elements of tensor a to a scalar [1] arithmetic mean tensor.

Parameters:

- `a` (`Tensor`): Input tensor.

Returns: Scalar mean tensor.

#### `AutogradEngine.softmaxRows(a: Tensor) -> Tensor`

Apply numerically stable row-wise softmax to a 2D tensor [rows, cols].

Parameters:

- `a` (`Tensor`): Input 2D logit tensor.

Returns: Row-normalized probability tensor.

#### `AutogradEngine.rmsNorm(x: Tensor, weight: Tensor, eps: float) -> Tensor`

Apply row-wise Root Mean Square normalization scaled by weight.

Parameters:

- `x` (`Tensor`): Input 2D tensor of shape [rows, cols].
- `weight` (`Tensor`): Scale vector tensor of shape [cols].
- `eps` (`float`): Numerical stability epsilon.

Returns: Normalized tensor.

#### `AutogradEngine.layerNorm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float) -> Tensor`

Apply row-wise Layer Normalization with scale gamma and shift beta.

Parameters:

- `x` (`Tensor`): Input 2D tensor of shape [rows, cols].
- `gamma` (`Tensor`): Scale vector tensor of shape [cols].
- `beta` (`Tensor`): Shift vector tensor of shape [cols].
- `eps` (`float`): Numerical stability epsilon.

Returns: Normalized tensor.

#### `AutogradEngine.embeddingLookup(table: Tensor, indices: List<int>) -> Tensor`

Gather rows from a 2D embedding table for the specified integer indices.

Parameters:

- `table` (`Tensor`): Embedding matrix of shape [vocabSize, dim].
- `indices` (`List<int>`): Row indices to gather.

Returns: Gathered tensor of shape [len(indices), dim].

#### `AutogradEngine.conv2d(x: Tensor, w: Tensor, stride: int, pad: int) -> Tensor`

Compute 2D spatial convolution over a [C_in, H, W] input and [C_out, C_in, KH, KW] kernel.

Parameters:

- `x` (`Tensor`): Input feature map of shape [C_in, H, W].
- `w` (`Tensor`): Kernel tensor of shape [C_out, C_in, KH, KW].
- `stride` (`int`): Convolution stride.
- `pad` (`int`): Symmetric zero-padding.

Returns: Output feature map of shape [C_out, outH, outW].

#### `AutogradEngine.maxPool2d(x: Tensor, kSize: int, stride: int) -> Tensor`

Apply 2D spatial max pooling over a [C, H, W] feature map.

Parameters:

- `x` (`Tensor`): Input feature map of shape [C, H, W].
- `kSize` (`int`): Pooling window size.
- `stride` (`int`): Pooling stride.

Returns: Downsampled feature map.

#### `AutogradEngine.mseLoss(pred: Tensor, target: Tensor) -> Tensor`

Compute Mean Squared Error loss between pred and target.

Parameters:

- `pred` (`Tensor`): Predicted tensor.
- `target` (`Tensor`): Ground-truth tensor of matching size.

Returns: Scalar [1] MSE loss tensor.

#### `AutogradEngine.huberLoss(pred: Tensor, target: Tensor, delta: float) -> Tensor`

Compute Huber (smooth L1) loss between pred and target with transition threshold delta.

Parameters:

- `pred` (`Tensor`): Predicted tensor.
- `target` (`Tensor`): Ground-truth tensor of matching size.
- `delta` (`float`): Threshold separating quadratic and linear error regimes.

Returns: Scalar [1] Huber loss tensor.

#### `AutogradEngine.crossEntropyLoss(logits: Tensor, targets: List<int>) -> Tensor`

Compute mean cross-entropy loss from unnormalized 2D logits and integer class targets.

Parameters:

- `logits` (`Tensor`): Unnormalized logit tensor of shape [batch, classes].
- `targets` (`List<int>`): Ground-truth class indices of length batch.

Returns: Scalar [1] cross-entropy loss tensor.

#### `AutogradEngine.leakyRelu(a: Tensor, negativeSlope: float = 0.01) -> Tensor`

Apply elementwise LeakyReLU activation with configurable negative slope.

Parameters:

- `a` (`Tensor`): Input tensor.
- `negativeSlope` (`float`): Slope applied to negative inputs (default 0.01).

Returns: Activated tensor with the same shape as a.

#### `AutogradEngine.logSoftmaxRows(a: Tensor) -> Tensor`

Compute numerically stable row-wise log-softmax using the LogSumExp shift trick.

Parameters:

- `a` (`Tensor`): Input 2D tensor of shape [rows, cols].

Returns: Log-probability tensor of shape [rows, cols].

#### `AutogradEngine.concatRows(a: Tensor, b: Tensor) -> Tensor`

Concatenate 2 2D tensors vertically along axis 0.

Parameters:

- `a` (`Tensor`): Top 2D tensor of shape [rowsA, cols].
- `b` (`Tensor`): Bottom 2D tensor of shape [rowsB, cols].

Returns: Concatenated tensor of shape [rowsA + rowsB, cols].

#### `AutogradEngine.l1Loss(pred: Tensor, target: Tensor) -> Tensor`

Compute mean absolute error (L1) loss between prediction and target tensors.

Parameters:

- `pred` (`Tensor`): Predicted tensor.
- `target` (`Tensor`): Ground-truth target tensor of matching size.

Returns: Scalar [1] mean L1 loss tensor.

#### `AutogradEngine.bceWithLogitsLoss(logits: Tensor, targets: Tensor) -> Tensor`

Compute numerically stable binary cross-entropy with logits loss.

Parameters:

- `logits` (`Tensor`): Unnormalized logit predictions.
- `targets` (`Tensor`): Binary target probabilities in [0, 1] of matching size.

Returns: Scalar [1] mean BCE loss tensor.

#### `AutogradEngine.klDivLoss(logProbs: Tensor, targetProbs: Tensor) -> Tensor`

Compute batch-mean Kullback-Leibler divergence KL(targetProbs || exp(logProbs)).

Parameters:

- `logProbs` (`Tensor`): Predicted log-probabilities (for example from logSoftmaxRows) of shape [batch, classes].
- `targetProbs` (`Tensor`): Target probability distribution of matching shape.

Returns: Scalar [1] batch-mean KL divergence tensor.

#### `AutogradEngine.backward(loss: Tensor) -> nil`

Run reverse-mode automatic differentiation from loss across the recorded tape. Run reverse-mode automatic differentiation from loss across the recorded tape.

Parameters:

- `loss` (`Tensor`): Scalar loss tensor whose gradient is seeded to 1.0.

### `class NoGradGuard`

Scoped guard that temporarily disables autograd tape recording on an AutogradEngine.

Parameters:

- `eng` (`AutogradEngine`): Target AutogradEngine.

```up
import { NoGradGuard, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = NoGradGuard(eng)
    obj.close()
}
```

#### `NoGradGuard.init(eng: AutogradEngine)`

Disable gradient recording on eng while saving the previous state.

Parameters:

- `eng` (`AutogradEngine`): Target AutogradEngine.

#### `NoGradGuard.close() -> nil`

Restore the previous gradEnabled flag on the guarded AutogradEngine.

### `func noGrad(eng: AutogradEngine) -> NoGradGuard`

Create a NoGradGuard to disable gradient tracking during inference or evaluation.

Parameters:

- `eng` (`AutogradEngine`): Target AutogradEngine.

Returns: NoGradGuard whose close method restores gradient tracking.

```up
import { noGrad, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    out = noGrad(eng)
    print(out)
}
```

## N-D Dynamic Autograd Core {#autograd-core}

Source: `src/autograd_core.up`. Fluent Tensor receiver extensions ([float].toTensor, NdArrayView.toTensor), scoped trailing blocks (noGradScope, autocastScope, withDeviceScope), N-D broadcasting arithmetic, matmul, bmm, and einsum.

```up
import { randn, noGradScope } from up.ml

func main() {
    x = randn([2, 2], 1, 0.5, true)
    w = randn([2, 2], 42, 0.5, true)
    loss = x.matmul(w).mul(x).sum()
    loss.backward()
    print("x.grad[0]:", x.grad[0])

    noGradScope { _ =>
        pred = x.matmul(w)
        print("inference requiresGrad:", pred.requiresGrad)
    }
}
```

### `enum DynOp`

Dynamic autograd graph operation tags stored on Tensor.opTag.

```up
import { DynOp } from up.ml

func main() {
    mode = DynOp.Leaf # also: DynOp.Add, DynOp.AddScalar
    print("selected:", mode)
}
```

Variants: `Leaf`, `Add`, `AddScalar`, `Sub`, `Mul`, `Scale`, `Div`, `Pow`, `Neg`, `Matmul`, `Bmm`, `Einsum`, `Reshape`, `Transpose`, `Permute`, `Slice`, `Gather`, `Scatter`, `IndexSelect`, `MaskedFill`, `Where`, `Cat`, `Expand`, `Repeat`, `Clamp`, `Abs`, `Exp`, `Log`, `Sqrt`, `Rsqrt`, `Sin`, `Cos`, `Tanh`, `Sigmoid`, `Relu`, `LeakyRelu`, `Gelu`, `Silu`, `Dropout`, `Softmax`, `LogSoftmax`, `LayerNorm`, `RmsNorm`, `Sum`, `Mean`, `Var`, `Norm`, `Conv1d`, `Conv2d`, `ConvTranspose2d`, `MaxPool2d`, `AvgPool2d`, `CrossEntropy`, `BceWithLogits`, `MseLoss`, `L1Loss`, `SmoothL1Loss`, `KlDivLoss`, `FocalLoss`, `CtcLoss`, `FlashSdpa`, `Checkpoint`

### `func mlIsGradEnabled() -> bool`

Return true when dynamic autograd graph recording is currently enabled.

Returns: True unless inside a noGradScope or inferenceScope block.

```up
import { mlIsGradEnabled } from up.ml

func main() {
    out = mlIsGradEnabled()
    print(out)
}
```

### `func mlIsInferenceMode() -> bool`

Return true when strict inference mode is active via inferenceScope.

Returns: True inside an inferenceScope block.

```up
import { mlIsInferenceMode } from up.ml

func main() {
    out = mlIsInferenceMode()
    print(out)
}
```

### `func mlCurrentAutocast() -> str`

Return the active autocast precision string ("fp32", "bf16", or "fp16").

Returns: Active autocast dtype string.

```up
import { mlCurrentAutocast } from up.ml

func main() {
    out = mlCurrentAutocast()
    print(out)
}
```

### `func mlCurrentDevice() -> Device`

Return the active default compute Device set by withDeviceScope (defaults to CPU).

Returns: Active Device descriptor.

```up
import { mlCurrentDevice } from up.ml

func main() {
    out = mlCurrentDevice()
    print(out)
}
```

### `func noGradScope(body: (int) -> nil) -> nil`

Execute a trailing block with dynamic gradient recording temporarily disabled.

Parameters:

- `body`: Trailing block executed with gradients disabled.

```up
import { noGradScope, toTensor } from up.ml
func main() {
    noGradScope {
        t = [1.0, 2.0].toTensor(requiresGrad = true)
        y = t.scale(2.0)
        print(y.requiresGrad)
    }
}
```

### `func inferenceScope(body: (int) -> nil) -> nil`

Execute a trailing block in strict inference mode (disables autograd, enables fused eval fast paths and zero-copy views).

Parameters:

- `body`: Trailing block executed in inference mode.

```up
import { inferenceScope } from up.ml

func main() {
    inferenceScope()
}
```

### `func enableGradScope(body: (int) -> nil) -> nil`

Execute a trailing block with dynamic gradient recording explicitly enabled.

Parameters:

- `body`: Trailing block executed with gradients enabled.

```up
import { enableGradScope } from up.ml

func main() {
    enableGradScope()
}
```

### `func withDeviceScope(dev: Device, body: (int) -> nil) -> nil`

Execute a trailing block with the given Device active as default for new tensors.

Parameters:

- `dev`: Device descriptor to activate inside the block.
- `body`: Trailing block executed while dev is active.

```up
import { withDeviceScope } from up.ml

func main() {
    withDeviceScope()
}
```

### `func autocastScope(dtype: str = "bf16", body: (int) -> nil) -> nil`

Execute a trailing block with reduced-precision autocast active ("bf16", "fp16", or "fp32").

Parameters:

- `dtype`: Target autocast precision string.
- `body`: Trailing block executed under autocast.

```up
import { autocastScope } from up.ml

func main() {
    autocastScope()
}
```

### `func mlDynTensor(shape: List<int>, data: List<float>, requiresGrad: bool, op: int, parents: List<Tensor>, auxInts: List<int>, auxFloats: List<float>) -> Tensor`

Construct a standalone dynamic-graph Tensor honoring active scope (noGradScope, autocastScope, withDeviceScope).

Parameters:

- `shape` (`List<int>`): Dimension sizes along each axis.
- `data` (`List<float>`): Flat row-major element buffer.
- `requiresGrad` (`bool`): Whether to track gradients on this tensor.
- `op` (`int`): Dynamic operation tag (DynOp).
- `parents` (`List<Tensor>`): Upstream parent tensors in the dynamic DAG.
- `auxInts` (`List<int>`): Optional auxiliary integer metadata for backward.
- `auxFloats` (`List<float>`): Optional auxiliary float metadata for backward.

Returns: Newly allocated dynamic Tensor.

```up
import { mlDynTensor } from up.ml

func main() {
    out = mlDynTensor([2, 4], [0.1, 0.2, 0.3, 0.4], true, 4, [x], [1, 2, 3, 4], [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func mlWrapNoGradTensor(shape: List<int>, data: List<float>) -> Tensor`

Wrap a freshly owned float buffer into a non-differentiable Tensor without cloning when FP32 autocast is active.

Parameters:

- `shape` (`List<int>`): Target dimension sizes.
- `data` (`List<float>`): Owned flat row-major float buffer.

Returns: Non-differentiable Tensor wrapping data.

```up
import { mlWrapNoGradTensor } from up.ml

func main() {
    out = mlWrapNoGradTensor([2, 4], [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func mlNormDim(dim: int, ndim: int) -> int`

Normalize a possibly negative axis index against a given tensor rank.

Parameters:

- `dim` (`int`): Requested axis index (negative indexes from the end).
- `ndim` (`int`): Tensor rank.

Returns: Normalized axis index in [0, ndim - 1].

```up
import { mlNormDim } from up.ml

func main() {
    out = mlNormDim(8, 8)
    print(out)
}
```

### `func tensor(data: List<float>, shape: List<int>, requiresGrad: bool = false) -> Tensor`

Construct a dynamic Tensor from flat data and explicit shape.

Parameters:

- `data` (`List<float>`): Flat row-major float elements.
- `shape` (`List<int>`): Target dimension sizes.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Newly constructed Tensor.

```up
import { tensor } from up.ml

func main() {
    out = tensor([0.1, 0.2, 0.3, 0.4], [2, 4], false)
    print(out)
}
```

### `func zeros(shape: List<int>, requiresGrad: bool = false) -> Tensor`

Create a zero-filled dynamic Tensor with the given shape.

Parameters:

- `shape` (`List<int>`): Target dimension sizes.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Zero-filled Tensor.

```up
import { zeros } from up.ml

func main() {
    out = zeros([2, 4], false)
    print(out)
}
```

### `func ones(shape: List<int>, requiresGrad: bool = false) -> Tensor`

Create a one-filled dynamic Tensor with the given shape.

Parameters:

- `shape` (`List<int>`): Target dimension sizes.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: One-filled Tensor.

```up
import { ones } from up.ml

func main() {
    out = ones([2, 4], false)
    print(out)
}
```

### `func full(shape: List<int>, value: float, requiresGrad: bool = false) -> Tensor`

Create a constant-filled dynamic Tensor with the given shape and fill value.

Parameters:

- `shape` (`List<int>`): Target dimension sizes.
- `value` (`float`): Scalar fill value.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Constant-filled Tensor.

```up
import { full } from up.ml

func main() {
    out = full([2, 4], 0.5, false)
    print(out)
}
```

### `func randn(shape: List<int>, seed: int = 42, scale: float = 1.0, requiresGrad: bool = false) -> Tensor`

Create a standard-normal random dynamic Tensor scaled by scale using a deterministic Box-Muller PRNG.

Parameters:

- `shape` (`List<int>`): Target dimension sizes.
- `seed` (`int`): Deterministic integer seed.
- `scale` (`float`): Standard deviation multiplier.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Gaussian random Tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([4, 8], 42, 0.5, true)
    print("numel:", x.numel(), "requiresGrad:", x.requiresGrad)
}
```

### `func rand(shape: List<int>, seed: int = 42, requiresGrad: bool = false) -> Tensor`

Create a uniform random dynamic Tensor in [0, 1) with the given shape.

Parameters:

- `shape` (`List<int>`): Target dimension sizes.
- `seed` (`int`): Deterministic integer seed.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Uniform random Tensor.

```up
import { rand } from up.ml

func main() {
    out = rand([2, 4], 42, false)
    print(out)
}
```

### `func arange(start: float, end: float, step: float = 1.0) -> Tensor`

Create a 1D Tensor containing evenly spaced values in [start, end) with step size step.

Parameters:

- `start` (`float`): Inclusive start value.
- `end` (`float`): Exclusive upper bound.
- `step` (`float`): Increment between consecutive elements.

Returns: 1D range Tensor.

```up
import { arange } from up.ml

func main() {
    out = arange(0.5, 0.5, 1.0)
    print(out)
}
```

### `func linspace(start: float, end: float, steps: int) -> Tensor`

Create a 1D Tensor of steps linearly spaced points between start and end inclusive.

Parameters:

- `start` (`float`): Starting endpoint.
- `end` (`float`): Ending endpoint.
- `steps` (`int`): Number of points.

Returns: 1D linspace Tensor.

```up
import { linspace } from up.ml

func main() {
    out = linspace(0.5, 0.5, 4)
    print(out)
}
```

### `func eye(n: int, requiresGrad: bool = false) -> Tensor`

Create an n x n 2D identity matrix Tensor.

Parameters:

- `n` (`int`): Matrix dimension.
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Identity Tensor of shape [n, n].

```up
import { eye } from up.ml

func main() {
    out = eye(4, false)
    print(out)
}
```

### `func [float].toTensor(shape: List<int> = List<int>(), requiresGrad: bool = false) -> Tensor`

Convert a 1D List<float> directly into a dynamic Tensor via up receiver extension.

Parameters:

- `shape` (`List<int>`): Optional target shape (defaults to 1D [len(this)]).
- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Dynamic Tensor.

```up
import { toTensor } from up.ml
func main() {
    t = [1.0, 2.0, 3.0, 4.0].toTensor([2, 2], requiresGrad = true)
    print(t.shape[0], t.shape[1])
}
```

### `func [[float]].toTensor(requiresGrad: bool = false) -> Tensor`

Convert a 2D nested List<List<float>> directly into a 2D dynamic Tensor via up receiver extension.

Parameters:

- `requiresGrad` (`bool`): Whether to track gradients.

Returns: 2D dynamic Tensor of shape [rows, cols].

```up
import { Tensor } from up.ml

func main() {
    vals = [1.0, 2.0, 3.0, 4.0]
    t = vals.toTensor(false)
    print(t.numel())
}
```

### `func [int].toTensor(requiresGrad: bool = false) -> Tensor`

Convert a 1D List<int> into a float dynamic Tensor via up receiver extension.

Parameters:

- `requiresGrad` (`bool`): Whether to track gradients.

Returns: 1D dynamic Tensor.

```up
import { Tensor } from up.ml

func main() {
    vals = [1.0, 2.0, 3.0, 4.0]
    t = vals.toTensor(false)
    print(t.numel())
}
```

### `func NdArrayView.toTensor(requiresGrad: bool = false) -> Tensor`

Convert an up.num-compatible NdArrayView into a dynamic Tensor via up receiver extension.

Parameters:

- `requiresGrad` (`bool`): Whether to track gradients.

Returns: Dynamic Tensor sharing shape and data with this view.

```up
import { NdArrayView } from up.ml

func main() {
    res = obj.toTensor(false)
    print(res)
}
```

### `func Tensor.toNdArrayView() -> NdArrayView`

Wrap this Tensor's contiguous float buffer in an up.num-compatible NdArrayView.

Returns: Zero-copy NdArrayView over this Tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.toNdArrayView()
    print(y.numel())
}
```

### `func mlBroadcastShape(aShape: List<int>, bShape: List<int>) -> List<int>`

Compute the broadcasted output shape for 2 input tensor shapes.

Parameters:

- `aShape` (`List<int>`): First tensor shape.
- `bShape` (`List<int>`): Second tensor shape.

Returns: Broadcasted output shape.

```up
import { mlBroadcastShape } from up.ml

func main() {
    out = mlBroadcastShape([2, 4], [2, 4])
    print(out)
}
```

### `func mlBroadcastStrides(shape: List<int>, outNdim: int) -> List<int>`

Compute broadcasted stride vector aligned to outNdim (stride 0 on broadcast-expanded axes).

Parameters:

- `shape` (`List<int>`): Source tensor shape.
- `outNdim` (`int`): Broadcasted output rank.

Returns: Aligned stride list of length outNdim.

```up
import { mlBroadcastStrides } from up.ml

func main() {
    out = mlBroadcastStrides([2, 4], 8)
    print(out)
}
```

### `func mlAccumBroadcastGrad(dst: Tensor, gradOut: List<float>, outShape: List<int>) -> nil`

Accumulate an upstream broadcasted gradient into a source tensor's gradient buffer by summing over broadcast axes.

Parameters:

- `dst` (`Tensor`): Source tensor whose grad buffer receives the unbroadcasted gradient.
- `gradOut` (`List<float>`): Upstream gradient flat buffer of shape outShape.
- `outShape` (`List<int>`): Broadcasted output shape.

```up
import { mlAccumBroadcastGrad, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    mlAccumBroadcastGrad(x, [0.1, 0.2, 0.3, 0.4], [2, 4])
}
```

### `func Tensor.add(other: Tensor) -> Tensor`

Compute element-wise N-D broadcasted tensor addition (this + other) with full autograd.

Parameters:

- `other` (`Tensor`): Right-hand tensor (broadcastable with this).

Returns: Sum tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.add(x)
    print(y.numel())
}
```

### `func Tensor.addScalar(s: float) -> Tensor`

Add a scalar constant s to every element of this tensor with full autograd.

Parameters:

- `s` (`float`): Scalar offset.

Returns: Shifted tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.addScalar(0.5)
    print(y.numel())
}
```

### `func Tensor.sub(other: Tensor) -> Tensor`

Compute element-wise N-D broadcasted tensor subtraction (this - other) with full autograd.

Parameters:

- `other` (`Tensor`): Right-hand tensor.

Returns: Difference tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.sub(x)
    print(y.numel())
}
```

### `func Tensor.mul(other: Tensor) -> Tensor`

Compute element-wise N-D broadcasted tensor multiplication (this * other) with full autograd.

Parameters:

- `other` (`Tensor`): Right-hand tensor.

Returns: Product tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.mul(x)
    print(y.numel())
}
```

### `func Tensor.scale(s: float) -> Tensor`

Multiply every element of this tensor by scalar s with full autograd.

Parameters:

- `s` (`float`): Scalar multiplier.

Returns: Scaled tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.scale(0.5)
    print(y.numel())
}
```

### `func Tensor.div(other: Tensor) -> Tensor`

Compute element-wise N-D broadcasted tensor division (this / other) with full autograd.

Parameters:

- `other` (`Tensor`): Denominator tensor.

Returns: Quotient tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.div(x)
    print(y.numel())
}
```

### `func Tensor.pow(exp: float) -> Tensor`

Raise every element of this tensor to scalar power exp with full autograd.

Parameters:

- `exp` (`float`): Scalar exponent.

Returns: Element-wise power tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.pow(0.5)
    print(y.numel())
}
```

### `func Tensor.neg() -> Tensor`

Negate every element of this tensor (-this) with full autograd.

Returns: Negated tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.neg()
    print(y.numel())
}
```

### `func Tensor.matmul(other: Tensor) -> Tensor`

Compute general N-D matrix multiplication (1D dot, 2D GEMM, or N-D batched broadcasted matmul) with full autograd.

Parameters:

- `other` (`Tensor`): Right-hand matrix/tensor operand.

Returns: Matrix product tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.matmul(x)
    print(y.numel())
}
```

### `func Tensor.bmm(other: Tensor) -> Tensor`

Compute 3D batched matrix multiplication [B, M, K] x [B, K, N] -> [B, M, N] with full autograd.

Parameters:

- `other` (`Tensor`): Right-hand 3D tensor of shape [B, K, N].

Returns: Batched product tensor of shape [B, M, N].

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.bmm(x)
    print(y.numel())
}
```

### `func einsum(equation: str, a: Tensor, b: Tensor = zeros([1])) -> Tensor`

Evaluate common Einstein summation contractions with full autograd support. Supported equations: "ij,jk->ik", "bij,bjk->bik", "bhid,bhjd->bhij", "bhij,bhjd->bhid", "i,i->", "i,j->ij", "ij,ij->ij", "ij->ji", "bij->bji".

Parameters:

- `equation` (`str`): Einstein summation specification string.
- `a` (`Tensor`): First input tensor.
- `b` (`Tensor`): Second input tensor (ignored for unary equations like "ij->ji").

Returns: Contracted output tensor.

```up
import { einsum, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = einsum("sample", x, zeros([1]))
    print(out)
}
```

### `func mlTransposeAxes(x: Tensor, dim0: int, dim1: int) -> Tensor`

Internal helper to swap two normalized axes on any N-D tensor with full autograd.

Parameters:

- `x` (`Tensor`): Input tensor.
- `dim0` (`int`): First axis index.
- `dim1` (`int`): Second axis index.

Returns: Transposed tensor.

```up
import { mlTransposeAxes, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = mlTransposeAxes(x, 8, 8)
    print(out)
}
```

## N-D Shape, Indexing & Activations {#autograd-ops}

Source: `src/autograd_ops.up`. Differentiable N-D reshape, transpose, permute, squeeze/unsqueeze, sliceAxis, gather, scatter, indexSelect, maskedFill, whereTensor, cat, stack, chunk, splitAxis, expand, repeatTensor, and math/activations.

```up
import { randn, cat, stack } from up.ml

func main() {
    a = randn([2, 4], 1, 0.5, true)
    b = randn([2, 4], 2, 0.5, true)
    joined = cat([a, b], 0)
    stacked = stack([a, b], 0)
    act = joined.gelu()
    print("cat+gelu numel:", act.numel(), "stacked numel:", stacked.numel())
}
```

### `func Tensor.reshape(newShape: List<int>) -> Tensor`

Reshape this tensor to newShape (supports one -1 inferred dimension) with full autograd.

Parameters:

- `newShape` (`List<int>`): Target shape list.

Returns: Reshaped tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.reshape([2, 4])
    print(y.numel())
}
```

### `func Tensor.transpose(dim0: int = 0, dim1: int = 1) -> Tensor`

Swap two dimensions dim0 and dim1 on any N-D tensor with full autograd.

Parameters:

- `dim0` (`int`): First axis index (supports negative indexing).
- `dim1` (`int`): Second axis index (supports negative indexing).

Returns: Transposed tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.transpose(0, 1)
    print(y.numel())
}
```

### `func Tensor.permute(dims: List<int>) -> Tensor`

Permute all axes of this N-D tensor according to dims with full autograd.

Parameters:

- `dims` (`List<int>`): Permutation of [0, ..., ndim - 1].

Returns: Permuted tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.permute([1, 2, 3, 4])
    print(y.numel())
}
```

### `func Tensor.squeeze(dim: int = -999) -> Tensor`

Remove dimensions of size 1 (all such axes when dim == -999, or a specific axis).

Parameters:

- `dim` (`int`): Optional axis to squeeze (-999 squeezes all size-1 axes).

Returns: Squeezed tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.squeeze(-999)
    print(y.numel())
}
```

### `func Tensor.unsqueeze(dim: int) -> Tensor`

Insert a new dimension of size 1 at axis dim with full autograd.

Parameters:

- `dim` (`int`): Target insertion axis (supports negative indexing).

Returns: Unsqueezed tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.unsqueeze(8)
    print(y.numel())
}
```

### `func Tensor.flatten(startDim: int = 0, endDim: int = -1) -> Tensor`

Flatten contiguous dimensions [startDim, endDim] into a single dimension with full autograd.

Parameters:

- `startDim` (`int`): First dimension to flatten (default 0).
- `endDim` (`int`): Last dimension to flatten inclusive (default -1).

Returns: Flattened tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.flatten(0, -1)
    print(y.numel())
}
```

### `func Tensor.sliceAxis(dim: int, start: int, end: int) -> Tensor`

Slice this N-D tensor along axis dim in the half-open interval [start, end) with full autograd.

Parameters:

- `dim` (`int`): Axis to slice along.
- `start` (`int`): Inclusive start index.
- `end` (`int`): Exclusive end index.

Returns: Sliced sub-tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.sliceAxis(8, 4, 4)
    print(y.numel())
}
```

### `func Tensor.gather(dim: int, indices: List<int>, indexShape: List<int>) -> Tensor`

Gather values along axis dim using flat integer indices of shape indexShape with full autograd.

Parameters:

- `dim` (`int`): Axis along which to gather.
- `indices` (`List<int>`): Flat integer index buffer matching indexShape.
- `indexShape` (`List<int>`): Shape of the index tensor and output tensor.

Returns: Gathered tensor of shape indexShape.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.gather(8, [1, 2, 3, 4], [2, 4])
    print(y.numel())
}
```

### `func Tensor.scatter(dim: int, indices: List<int>, indexShape: List<int>, src: Tensor) -> Tensor`

Scatter values from src into a copy of this tensor along axis dim at indices with full autograd.

Parameters:

- `dim` (`int`): Axis along which to scatter.
- `indices` (`List<int>`): Flat integer destination indices along dim.
- `indexShape` (`List<int>`): Shape of indices and src.
- `src` (`Tensor`): Source tensor whose values are scattered.

Returns: Tensor with scattered values.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.scatter(8, [1, 2, 3, 4], [2, 4], x)
    print(y.numel())
}
```

### `func Tensor.indexSelect(dim: int, indices: List<int>) -> Tensor`

Select slices along axis dim specified by integer index list with full autograd.

Parameters:

- `dim` (`int`): Axis to index along.
- `indices` (`List<int>`): List of integer indices along dim.

Returns: Indexed tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.indexSelect(8, [1, 2, 3, 4])
    print(y.numel())
}
```

### `func Tensor.maskedFill(mask: List<int>, value: float) -> Tensor`

Replace elements where mask[i] != 0 with scalar value with full autograd.

Parameters:

- `mask` (`List<int>`): Integer mask list (non-zero entries are replaced; supports broadcasting across trailing/leading length).
- `value` (`float`): Fill value applied at masked positions.

Returns: Masked tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.maskedFill([1, 2, 3, 4], 0.5)
    print(y.numel())
}
```

### `func whereTensor(cond: List<int>, x: Tensor, y: Tensor) -> Tensor`

Select elements from x where cond[i] != 0 else from y with full autograd.

Parameters:

- `cond` (`List<int>`): Integer condition mask (non-zero selects x, zero selects y).
- `x` (`Tensor`): Tensor selected where cond is true.
- `y` (`Tensor`): Tensor selected where cond is false.

Returns: Selected tensor.

```up
import { whereTensor, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = whereTensor([1, 2, 3, 4], x, x)
    print(out)
}
```

### `func cat(tensors: List<Tensor>, dim: int = 0) -> Tensor`

Concatenate a list of N-D tensors along any axis dim with full autograd.

Parameters:

- `tensors` (`List<Tensor>`): Non-empty list of tensors matching on all axes except dim.
- `dim` (`int`): Axis along which to concatenate (supports negative indexing).

Returns: Concatenated tensor.

```up
import { cat } from up.ml

func main() {
    out = cat([x], 0)
    print(out)
}
```

### `func stack(tensors: List<Tensor>, dim: int = 0) -> Tensor`

Stack a list of identical-shape tensors along a newly inserted axis dim with full autograd.

Parameters:

- `tensors` (`List<Tensor>`): Non-empty list of tensors with identical shape.
- `dim` (`int`): Axis at which to insert the new stacked dimension.

Returns: Stacked tensor.

```up
import { stack } from up.ml

func main() {
    out = stack([x], 0)
    print(out)
}
```

### `func Tensor.chunk(chunks: int, dim: int = 0) -> List<Tensor>`

Split this tensor into chunks equal-sized (or last smaller) pieces along axis dim with full autograd.

Parameters:

- `chunks` (`int`): Number of chunks.
- `dim` (`int`): Axis along which to split.

Returns: List of chunk tensors.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.chunk(3, 0)
    print(y.numel())
}
```

### `func Tensor.splitAxis(splitSize: int, dim: int = 0) -> List<Tensor>`

Split this tensor into sections of size splitSize along axis dim with full autograd.

Parameters:

- `splitSize` (`int`): Size of each section along dim.
- `dim` (`int`): Axis along which to split.

Returns: List of split sub-tensors.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.splitAxis(4, 0)
    print(y.numel())
}
```

### `func Tensor.expand(targetShape: List<int>) -> Tensor`

Broadcast-expand singleton dimensions of this tensor to targetShape with full autograd.

Parameters:

- `targetShape` (`List<int>`): Broadcast-compatible destination shape.

Returns: Expanded tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.expand([2, 4])
    print(y.numel())
}
```

### `func Tensor.repeatTensor(repeats: List<int>) -> Tensor`

Tile this tensor according to per-axis repeat counts with full autograd.

Parameters:

- `repeats` (`List<int>`): Repeat count along each dimension.

Returns: Tiled tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.repeatTensor([1, 2, 3, 4])
    print(y.numel())
}
```

### `func Tensor.clamp(minVal: float = -1e30, maxVal: float = 1e30) -> Tensor`

Clamp every element of this tensor into [minVal, maxVal] with full autograd.

Parameters:

- `minVal` (`float`): Lower bound.
- `maxVal` (`float`): Upper bound.

Returns: Clamped tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.clamp(-1e30, 1e30)
    print(y.numel())
}
```

### `func Tensor.absVal() -> Tensor`

Compute element-wise absolute value |x| with full autograd.

Returns: Absolute-value tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.absVal()
    print(y.numel())
}
```

### `func Tensor.exp() -> Tensor`

Compute element-wise exponential exp(x) with full autograd.

Returns: Exponential tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.exp()
    print(y.numel())
}
```

### `func Tensor.log() -> Tensor`

Compute element-wise natural logarithm log(x) with full autograd.

Returns: Logarithm tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.log()
    print(y.numel())
}
```

### `func Tensor.sqrtVal() -> Tensor`

Compute element-wise square root sqrt(x) with full autograd.

Returns: Square-root tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.sqrtVal()
    print(y.numel())
}
```

### `func Tensor.rsqrt(eps: float = 1e-12) -> Tensor`

Compute element-wise reciprocal square root 1 / sqrt(x + eps) with full autograd.

Parameters:

- `eps` (`float`): Stability epsilon added inside sqrt (default 1e-12).

Returns: Reciprocal square-root tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.rsqrt(1e-12)
    print(y.numel())
}
```

### `func Tensor.sin() -> Tensor`

Compute element-wise sine sin(x) with full autograd.

Returns: Sine tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.sin()
    print(y.numel())
}
```

### `func Tensor.cos() -> Tensor`

Compute element-wise cosine cos(x) with full autograd.

Returns: Cosine tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.cos()
    print(y.numel())
}
```

### `func Tensor.tanh() -> Tensor`

Compute element-wise hyperbolic tangent tanh(x) with full autograd.

Returns: Tanh tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.tanh()
    print(y.numel())
}
```

### `func Tensor.sigmoid() -> Tensor`

Compute element-wise logistic sigmoid 1 / (1 + exp(-x)) with full autograd.

Returns: Sigmoid tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.sigmoid()
    print(y.numel())
}
```

### `func Tensor.relu() -> Tensor`

Apply element-wise ReLU activation max(0, x) with full autograd.

Returns: ReLU tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.relu()
    print(y.numel())
}
```

### `func Tensor.leakyRelu(negativeSlope: float = 0.01) -> Tensor`

Apply element-wise LeakyReLU activation with negativeSlope and full autograd.

Parameters:

- `negativeSlope` (`float`): Slope for negative values (default 0.01).

Returns: LeakyReLU tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.leakyRelu(0.01)
    print(y.numel())
}
```

### `func Tensor.gelu() -> Tensor`

Apply element-wise tanh-approximated GELU activation with full autograd.

Returns: GELU tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.gelu()
    print(y.numel())
}
```

### `func Tensor.silu() -> Tensor`

Apply element-wise SiLU (Swish) activation x * sigmoid(x) with full autograd.

Returns: SiLU tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.silu()
    print(y.numel())
}
```

### `func Tensor.dropout(p: float = 0.1, training: bool = true, seed: int = 42) -> Tensor`

Apply inverted dropout with drop probability p when training is true (identity during eval or p <= 0).

Parameters:

- `p` (`float`): Drop probability in [0, 1).
- `training` (`bool`): Whether dropout is active.
- `seed` (`int`): Deterministic PRNG seed for mask generation.

Returns: Dropped-out tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.dropout(0.1, true, 42)
    print(y.numel())
}
```

## N-D Softmax, Norms & Reductions {#autograd-reduce}

Source: `src/autograd_reduce.up`. Differentiable N-D softmax, logSoftmax, layerNorm, rmsNorm, sum, mean, variance, std, norm, argmax, argmin, topk, and sortTensor.

```up
import { randn, ones, zeros } from up.ml

func main() {
    x = randn([2, 6], 19, 0.5, true)
    probs = x.softmax(-1)
    normed = x.layerNorm(ones([6]), zeros([6]), 1e-5)
    print("row0 prob sum:", probs.sum(-1, false).data[0], "normed numel:", normed.numel())
}
```

### `class TopKResult`

Result returned by Tensor.topk and Tensor.sortTensor containing sorted values and corresponding integer indices.

Parameters:

- `values` (`Tensor`): Tensor of selected/sorted values.
- `indices` (`List<int>`): Flat integer indices along the reduction axis.

```up
import { TopKResult, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = TopKResult(x, [1, 2, 3, 4])
    print(obj)
}
```

#### `TopKResult.init(values: Tensor, indices: List<int>)`

Construct a TopKResult pairing value tensor and index list.

Parameters:

- `values` (`Tensor`): Tensor of selected/sorted values.
- `indices` (`List<int>`): Flat integer indices along the reduction axis.

### `func Tensor.softmax(dim: int = -1) -> Tensor`

Apply numerically stable N-D softmax along axis dim (default -1) with full autograd.

Parameters:

- `dim` (`int`): Axis along which softmax is normalized.

Returns: Probability tensor matching this.shape.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.softmax(-1)
    print(y.numel())
}
```

### `func Tensor.logSoftmax(dim: int = -1) -> Tensor`

Apply numerically stable N-D log-softmax along axis dim (default -1) with full autograd.

Parameters:

- `dim` (`int`): Axis along which log-softmax is computed.

Returns: Log-probability tensor matching this.shape.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.logSoftmax(-1)
    print(y.numel())
}
```

### `func Tensor.layerNorm(gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor`

Apply Layer Normalization over the last dimension of any N-D tensor [..., D] with full autograd.

Parameters:

- `gamma` (`Tensor`): Scale parameter tensor of shape [D].
- `beta` (`Tensor`): Shift parameter tensor of shape [D].
- `eps` (`float`): Numerical stability epsilon (default 1e-5).

Returns: Normalized tensor matching this.shape.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    bias = randn([4], 3, 0.1, true)
    y = x.layerNorm(x, bias, 1e-5)
    print(y.numel())
}
```

### `func Tensor.rmsNorm(weight: Tensor, eps: float = 1e-5) -> Tensor`

Apply RMS Normalization over the last dimension of any N-D tensor [..., D] with full autograd.

Parameters:

- `weight` (`Tensor`): Scale parameter tensor of shape [D].
- `eps` (`float`): Numerical stability epsilon (default 1e-5).

Returns: Normalized tensor matching this.shape.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    weight = randn([4, 4], 2, 0.5, true)
    y = x.rmsNorm(weight, 1e-5)
    print(y.numel())
}
```

### `func Tensor.sum(dim: int = -999, keepDim: bool = false) -> Tensor`

Sum elements over all axes (when dim == -999) or along a specific axis dim with full autograd.

Parameters:

- `dim` (`int`): Reduction axis (-999 reduces all elements to scalar [1]).
- `keepDim` (`bool`): Retain reduced dimension with size 1 when true.

Returns: Reduced sum tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.sum(-999, false)
    print(y.numel())
}
```

### `func Tensor.mean(dim: int = -999, keepDim: bool = false) -> Tensor`

Compute arithmetic mean over all axes (when dim == -999) or along axis dim with full autograd.

Parameters:

- `dim` (`int`): Reduction axis (-999 reduces all elements to scalar [1]).
- `keepDim` (`bool`): Retain reduced dimension with size 1 when true.

Returns: Reduced mean tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.mean(-999, false)
    print(y.numel())
}
```

### `func Tensor.variance(dim: int = -999, unbiased: bool = false, keepDim: bool = false) -> Tensor`

Compute variance over all elements (dim == -999) or along axis dim with full autograd.

Parameters:

- `dim` (`int`): Reduction axis (-999 reduces all elements).
- `unbiased` (`bool`): Use Bessel correction (N - 1) when true, population N when false.
- `keepDim` (`bool`): Retain reduced axis with size 1 when true.

Returns: Variance tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.variance(-999, false, false)
    print(y.numel())
}
```

### `func Tensor.std(dim: int = -999, unbiased: bool = false, keepDim: bool = false) -> Tensor`

Compute standard deviation sqrt(var + 1e-12) over all elements or along axis dim with full autograd.

Parameters:

- `dim` (`int`): Reduction axis (-999 reduces all elements).
- `unbiased` (`bool`): Use Bessel correction (N - 1) when true.
- `keepDim` (`bool`): Retain reduced axis with size 1 when true.

Returns: Standard deviation tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.std(-999, false, false)
    print(y.numel())
}
```

### `func Tensor.norm(p: float = 2.0, dim: int = -999, keepDim: bool = false) -> Tensor`

Compute Lp norm over all elements (dim == -999) or along axis dim with full autograd.

Parameters:

- `p` (`float`): Norm order (default 2.0 for Euclidean L2 norm).
- `dim` (`int`): Reduction axis (-999 reduces all elements).
- `keepDim` (`bool`): Retain reduced axis with size 1 when true.

Returns: Norm tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.norm(2.0, -999, false)
    print(y.numel())
}
```

### `func Tensor.argmax(dim: int = -1) -> List<int>`

Return indices of maximum values along axis dim (default -1).

Parameters:

- `dim` (`int`): Reduction axis.

Returns: Flat list of argmax integer indices.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.argmax(-1)
    print(y.numel())
}
```

### `func Tensor.argmin(dim: int = -1) -> List<int>`

Return indices of minimum values along axis dim (default -1).

Parameters:

- `dim` (`int`): Reduction axis.

Returns: Flat list of argmin integer indices.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.argmin(-1)
    print(y.numel())
}
```

### `func Tensor.topk(k: int, dim: int = -1, largest: bool = true) -> TopKResult`

Return the k largest (or smallest) elements and their indices along axis dim.

Parameters:

- `k` (`int`): Number of top elements to return.
- `dim` (`int`): Axis along which to select top-k.
- `largest` (`bool`): Select largest elements when true, smallest when false.

Returns: TopKResult containing values tensor and indices list.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.topk(3, -1, true)
    print(y.numel())
}
```

### `func Tensor.sortTensor(dim: int = -1, descending: bool = false) -> TopKResult`

Sort elements along axis dim in ascending or descending order.

Parameters:

- `dim` (`int`): Axis along which to sort.
- `descending` (`bool`): Sort descending when true, ascending when false.

Returns: TopKResult with sorted values tensor and permutation indices.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.sortTensor(-1, false)
    print(y.numel())
}
```

## Dynamic DAG Backward & gradCheck {#autograd-bwd}

Source: `src/autograd_bwd.up`. Topological reverse-mode Tensor.backward() engine and finite-difference vs analytic gradCheck verifier.

```up
import { Tensor, randn, gradCheck } from up.ml

func main() {
    x = randn([2, 3], 7, 0.5, true)
    rep = gradCheck(func(t: Tensor) -> Tensor { return t.mul(t).sum() }, x, 1e-5, 1e-4, 1e-3)
    print("finite-diff gradcheck passed:", rep.passed, "maxAbsErr:", rep.maxAbsError)
}
```

### `func mlTopoDfs(node: Tensor, topo: List<Tensor>) -> nil`

Recursive post-order DFS to collect a topological ordering of dynamic autograd nodes.

Parameters:

- `node` (`Tensor`): Current tensor node.
- `topo` (`List<Tensor>`): Output list populated in topological order (parents before children).

```up
import { mlTopoDfs, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    mlTopoDfs(x, [x])
}
```

### `func mlDynBwdArithMatmul(nd: Tensor) -> bool`

Accumulate reverse-mode VJP gradients for binary arithmetic, matmul, and einsum ops.

Parameters:

- `nd` (`Tensor`): Output tensor node with populated nd.grad.

Returns: True if op was handled, false otherwise.

```up
import { mlDynBwdArithMatmul, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = mlDynBwdArithMatmul(x)
    print(out)
}
```

### `func mlDynBwdShapeIndex(nd: Tensor) -> bool`

Accumulate reverse-mode VJP gradients for transpose, permute, slice, gather, scatter, mask, where, cat, and expand.

Parameters:

- `nd` (`Tensor`): Output tensor node with populated nd.grad.

Returns: True if op was handled, false otherwise.

```up
import { mlDynBwdShapeIndex, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = mlDynBwdShapeIndex(x)
    print(out)
}
```

### `func mlDynBwdElemAct(nd: Tensor) -> bool`

Accumulate reverse-mode VJP gradients for elementwise math and activation ops.

Parameters:

- `nd` (`Tensor`): Output tensor node with populated nd.grad.

Returns: True if op was handled, false otherwise.

```up
import { mlDynBwdElemAct, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = mlDynBwdElemAct(x)
    print(out)
}
```

### `func mlDynBwdNormReduce(nd: Tensor) -> bool`

Accumulate reverse-mode VJP gradients for softmax, normalization, and reduction ops.

Parameters:

- `nd` (`Tensor`): Output tensor node with populated nd.grad.

Returns: True if op was handled, false otherwise.

```up
import { mlDynBwdNormReduce, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = mlDynBwdNormReduce(x)
    print(out)
}
```

### `func Tensor.backward(gradOut: List<float> = List<float>()) -> nil`

Run reverse-mode automatic differentiation directly from this Tensor across its dynamic DAG. Seeds this.grad to 1.0 (or uses gradOut when provided) and accumulates gradients into all upstream requiresGrad tensors.

Parameters:

- `gradOut` (`List<float>`): Optional upstream gradient list matching this.size (defaults to all 1.0).

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    x.backward(List<float>())
}
```

### `func gradCheck(fn: (Tensor) -> Tensor, x: Tensor, eps: float = 1e-4, atol: float = 1e-3, rtol: float = 1e-2) -> GradCheckReport`

Numerically verify analytic autograd gradients of any scalar-valued Tensor function via central finite differences.

Parameters:

- `fn`: Differentiable scalar-valued function (Tensor) -> Tensor.
- `x`: Input tensor at which to check analytic vs finite-difference gradients.
- `eps`: Finite-difference step size (default 1e-4).
- `atol`: Absolute tolerance (default 1e-3).
- `rtol`: Relative tolerance (default 1e-2).

Returns: GradCheckReport summarizing maxAbsError, maxRelError, and pass/fail status.

```up
import { gradCheck } from up.ml

func main() {
    gradCheck()
}
```

## NN & Loss Backward Kernels {#autograd-bwd-nn}

Source: `src/autograd_bwd_nn.up`. Reverse-mode VJP kernels for Conv1d, Conv2d, ConvTranspose2d, MaxPool2d, AvgPool2d, FlashAttention-2, and loss functions.

```up
import { randn, Conv2d } from up.ml

func main() {
    conv = Conv2d(1, 4, 3, 1, 1, true, 42)
    x = randn([1, 1, 8, 8], 9, 0.5, true)
    loss = conv.forward(x).sum()
    loss.backward()
    print("conv weight grad len:", len(conv.weight.grad))
}
```

### `func mlDynBwdConvPool(nd: Tensor) -> bool`

Backward VJP for Conv1d, Conv2d, ConvTranspose2d, MaxPool2d, and AvgPool2d.

Parameters:

- `nd` (`Tensor`): Output tensor node with populated nd.grad.

Returns: True if op was handled.

```up
import { mlDynBwdConvPool, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = mlDynBwdConvPool(x)
    print(out)
}
```

### `func mlDynBwdFlashSdpa(nd: Tensor) -> nil`

Memory-efficient O(N) block-tiled FlashAttention-2 recomputation backward supporting causal masks, GQA/MQA, and sliding window.

Parameters:

- `nd` (`Tensor`): Output tensor node with opTag == DynOp.FlashSdpa and O(B*H*Tq) cached logsumexp in auxFloats.

```up
import { mlDynBwdFlashSdpa, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    mlDynBwdFlashSdpa(x)
}
```

### `func mlDynBwdLosses(nd: Tensor) -> nil`

Backward VJP for CrossEntropy, BCEWithLogits, MSE, L1, SmoothL1, KLDiv, FocalLoss, and CTCLoss.

Parameters:

- `nd` (`Tensor`): Output tensor node with populated nd.grad.

```up
import { mlDynBwdLosses, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    mlDynBwdLosses(x)
}
```

### `func mlDynBackwardNn(nd: Tensor) -> nil`

Accumulate analytic reverse-mode gradients for dynamic NN/attention/loss ops.

Parameters:

- `nd` (`Tensor`): Output tensor node whose upstream grad is populated.

```up
import { mlDynBackwardNn, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    mlDynBackwardNn(x)
}
```

## FlashAttention SDPA & Paged KV-Cache {#attention}

Source: `src/attention.up`. O(N) block-tiled FlashAttention SDPA with causal masking, GQA/MQA, sliding window, full FlashAttention-2 backward, and vLLM-style PagedKvCache.

```up
import { randn, flashSdpa, PagedKvCache } from up.ml

func main() {
    q = randn([1, 4, 8, 16], 1, 0.4, true)
    k = randn([1, 2, 8, 16], 2, 0.4, true) # GQA: 4 Q heads, 2 KV heads
    v = randn([1, 2, 8, 16], 3, 0.4, true)
    out = flashSdpa(q, k, v, true, 4, 0)
    out.sum().backward()

    cache = PagedKvCache(2, 16, 4, 32, 16)
    print("FlashAttention numel:", out.numel(), "free KV blocks:", cache.freeBlockCount())
}
```

### `func mlNormAttnShape4D(shape: List<int>) -> List<int>`

Normalize 2D [T, D], 3D [H, T, D], or 4D [B, H, T, D] Q/K/V shapes into 4D [B, H, T, D] descriptor [B, H, T, D].

Parameters:

- `shape` (`List<int>`): Input tensor shape.

Returns: Four-element list [B, H, T, D].

```up
import { mlNormAttnShape4D } from up.ml

func main() {
    out = mlNormAttnShape4D([2, 4])
    print(out)
}
```

### `func flashSdpa(q: Tensor, k: Tensor, v: Tensor, causal: bool = false, blockSize: int = 16, windowSize: int = 0) -> Tensor`

Memory-efficient O(N) block-tiled FlashAttention Scaled Dot-Product Attention supporting causal masks, GQA/MQA, sliding windows, and full FlashAttention-2 recomputation autograd.

Parameters:

- `q` (`Tensor`): Query Tensor of shape [B, H_q, Tq, D] (or [H_q, Tq, D] / [Tq, D]).
- `k` (`Tensor`): Key Tensor of shape [B, H_kv, Tk, D] where H_q is divisible by H_kv (GQA/MQA supported).
- `v` (`Tensor`): Value Tensor of shape [B, H_kv, Tk, D] matching k.
- `causal` (`bool`): Apply causal lower-triangular mask (j <= i) when true (default false).
- `blockSize` (`int`): Key/value tile block size for online softmax (default 16).
- `windowSize` (`int`): Sliding-window attention span (0 disables windowing; > 0 attends to |i - j| < windowSize).

Returns: Context Tensor matching q.shape with full O(N) FlashAttention-2 autograd backward.

```up
import { randn, flashSdpa } from up.ml

func main() {
    q = randn([1, 4, 8, 16], 1, 0.4, true)
    k = randn([1, 2, 8, 16], 2, 0.4, true) # Grouped-Query Attention (2:1)
    v = randn([1, 2, 8, 16], 3, 0.4, true)
    out = flashSdpa(q, k, v, true, 4, 0)
    out.sum().backward()
    print("out numel:", out.numel(), "dq len:", len(q.grad))
}
```

### `class PagedKvBlock`

Single physical KV-Cache page storing up to blockSize token key/value slots across numKvHeads * headDim.

Parameters:

- `blockId` (`int`): Physical block identifier in the pool.
- `blockSize` (`int`): Maximum tokens stored per block.
- `kvDim` (`int`): Total KV width (numKvHeads * headDim).

```up
import { PagedKvBlock } from up.ml

func main() {
    obj = PagedKvBlock(3, 3, 8)
    obj.writeSlot(4, [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4])
}
```

#### `PagedKvBlock.init(blockId: int, blockSize: int, kvDim: int)`

Allocate a physical PagedKvBlock.

Parameters:

- `blockId` (`int`): Physical block identifier in the pool.
- `blockSize` (`int`): Maximum tokens stored per block.
- `kvDim` (`int`): Total KV width (numKvHeads * headDim).

#### `PagedKvBlock.writeSlot(slot: int, kVec: List<float>, vVec: List<float>) -> nil`

Write a single token's K and V vectors into slot idx within this page.

Parameters:

- `slot` (`int`): Local slot index in [0, blockSize).
- `kVec` (`List<float>`): Key vector of length kvDim.
- `vVec` (`List<float>`): Value vector of length kvDim.

### `class PagedKvCache`

vLLM-style Paged & Sliding-Window KV-Cache managing physical page pools, per-sequence block tables, GQA attention, and window eviction.

Parameters:

- `numKvHeads` (`int`): Number of KV attention heads (supports GQA/MQA when query has more heads).
- `headDim` (`int`): Per-head dimension D.
- `blockSize` (`int`): Tokens per physical KV page (default 16).
- `maxBlocks` (`int`): Total physical blocks in the cache pool (default 64).
- `windowSize` (`int`): Sliding-window token limit (0 = unlimited context; > 0 evicts oldest full pages beyond windowSize).

```up
import { PagedKvCache } from up.ml

func main() {
    cache = PagedKvCache(2, 16, 4, 16, 8)
    cache.appendToken(0, listFill(32, 0.1), listFill(32, 0.2))
    print("seq tokens:", cache.seqLen(0), "free blocks:", cache.freeBlockCount())
}
```

#### `PagedKvCache.init(numKvHeads: int, headDim: int, blockSize: int = 16, maxBlocks: int = 64, windowSize: int = 0)`

Initialize a PagedKvCache with a fixed physical block pool and optional sliding-window capacity.

Parameters:

- `numKvHeads` (`int`): Number of KV attention heads (supports GQA/MQA when query has more heads).
- `headDim` (`int`): Per-head dimension D.
- `blockSize` (`int`): Tokens per physical KV page (default 16).
- `maxBlocks` (`int`): Total physical blocks in the cache pool (default 64).
- `windowSize` (`int`): Sliding-window token limit (0 = unlimited context; > 0 evicts oldest full pages beyond windowSize).

#### `PagedKvCache.freeBlockCount() -> int`

Return number of currently unallocated physical blocks in the pool.

Returns: Available block count.

#### `PagedKvCache.seqLen(seqId: int) -> int`

Return the number of active cached tokens retained for sequence seqId.

Parameters:

- `seqId` (`int`): Sequence identifier.

Returns: Cached token count.

#### `PagedKvCache.evictedCount(seqId: int) -> int`

Return total number of tokens evicted by sliding-window page reclamation for seqId.

Parameters:

- `seqId` (`int`): Sequence identifier.

Returns: Evicted token count.

#### `PagedKvCache.allocBlock() -> int`

Allocate one physical page from the free list.

Returns: Allocated physical block ID.

#### `PagedKvCache.appendToken(seqId: int, kVec: List<float>, vVec: List<float>) -> nil`

Append one token's K/V vectors (length numKvHeads * headDim) to sequence seqId, allocating new pages and reclaiming stale sliding-window pages as needed.

Parameters:

- `seqId` (`int`): Sequence identifier.
- `kVec` (`List<float>`): Key vector of length numKvHeads * headDim.
- `vVec` (`List<float>`): Value vector of length numKvHeads * headDim.

#### `PagedKvCache.freeSequence(seqId: int) -> nil`

Free all physical KV blocks owned by sequence seqId back to the pool.

Parameters:

- `seqId` (`int`): Sequence identifier.

#### `PagedKvCache.attendQuery(seqId: int, qVec: List<float>, numQHeads: int) -> List<float>`

Attend a single-token multi-head query vector qVec [numQHeads * headDim] over the paged KV blocks of seqId using GQA online softmax and optional sliding window.

Parameters:

- `seqId` (`int`): Sequence identifier.
- `qVec` (`List<float>`): Query vector of length numQHeads * headDim.
- `numQHeads` (`int`): Number of query heads (divisible by numKvHeads).

Returns: Context vector of length numQHeads * headDim.

## Functional Transforms & Neural Dispatch {#functional}

Source: `src/functional.up`. Stateless PRNGKey, PyTree, grad, valueAndGrad, jacrev, jacfwd, vmap, scan, and unified neural functional dispatch (fnLinear, fnConv1d/2d/Transpose2d, fnLayerNorm/RmsNorm/GroupNorm, fnSdpa).

```up
import { randn, fnLinear } from up.ml

func main() {
    x = randn([2, 4], 10, 0.5, true)
    w = randn([4, 3], 11, 0.5, true)
    b = randn([3], 12, 0.1, true)
    y = fnLinear(x, w, b, true)
    print("fnLinear numel:", y.numel())
}
```

### `class PRNGKey`

Stateless splittable PRNG key using SplitMix64 mixing.

Parameters:

- `s0` (`int`): Primary key state word.
- `s1` (`int`): Secondary key state word.

```up
import { PRNGKey } from up.ml

func main() {
    obj = PRNGKey(4, 4)
    res = obj.mixAt(4)
    print(res)
}
```

#### `PRNGKey.init(s0: int, s1: int)`

Construct a PRNGKey from two 64-bit state words.

Parameters:

- `s0` (`int`): Primary key state word.
- `s1` (`int`): Secondary key state word.

#### `PRNGKey.mixAt(idx: int) -> int`

Derive a deterministic child integer mix for step index idx without mutating this key.

Parameters:

- `idx` (`int`): Non-negative stream index.

Returns: Mixed 31-bit non-negative integer.

#### `PRNGKey.split(n: int = 2) -> List<PRNGKey>`

Split this PRNGKey into n statistically independent child PRNGKeys.

Parameters:

- `n` (`int`): Number of child keys to produce (default 2).

Returns: List of n independent PRNGKey instances.

#### `PRNGKey.foldIn(data: int) -> PRNGKey`

Fold an integer tag into this PRNGKey to produce a new derived key.

Parameters:

- `data` (`int`): Integer tag (for example step index or worker ID).

Returns: Derived PRNGKey.

#### `PRNGKey.uniform(shape: List<int>, lo: float = 0.0, hi: float = 1.0) -> Tensor`

Sample a uniform Tensor in [lo, hi) deterministically from this stateless key.

Parameters:

- `shape` (`List<int>`): Target tensor shape.
- `lo` (`float`): Lower bound inclusive (default 0.0).
- `hi` (`float`): Upper bound exclusive (default 1.0).

Returns: Sampled uniform Tensor.

#### `PRNGKey.normal(shape: List<int>, mean: float = 0.0, std: float = 1.0) -> Tensor`

Sample a Gaussian normal Tensor with given mean and std deterministically from this key.

Parameters:

- `shape` (`List<int>`): Target tensor shape.
- `mean` (`float`): Distribution mean (default 0.0).
- `std` (`float`): Distribution standard deviation (default 1.0).

Returns: Sampled normal Tensor.

#### `PRNGKey.randint(shape: List<int>, lo: int, hi: int) -> List<int>`

Sample integer values in [lo, hi) deterministically from this key.

Parameters:

- `shape` (`List<int>`): Target shape (flattened length determines sample count).
- `lo` (`int`): Lower bound inclusive.
- `hi` (`int`): Upper bound exclusive.

Returns: List of sampled integers.

#### `PRNGKey.bernoulli(shape: List<int>, p: float = 0.5) -> Tensor`

Sample a Bernoulli {0.0, 1.0} Tensor with success probability p from this key.

Parameters:

- `shape` (`List<int>`): Target tensor shape.
- `p` (`float`): Probability of sampling 1.0 (default 0.5).

Returns: Bernoulli mask Tensor.

### `func prngKey(seed: int) -> PRNGKey`

Construct a stateless PRNGKey from an integer seed.

Parameters:

- `seed` (`int`): Initial integer seed.

Returns: PRNGKey instance.

```up
import { prngKey } from up.ml
func main() {
    keys = prngKey(42).split(2)
    a = keys[0].normal([2, 2])
    print(a.shape[0], a.shape[1])
}
```

### `class PyTreeDef`

Structural metadata describing the named leaf keys of a flattened PyTree.

Parameters:

- `keys` (`List<str>`): Ordered leaf key paths.

```up
import { PyTreeDef } from up.ml

func main() {
    obj = PyTreeDef(["a", "b"])
    print(obj)
}
```

#### `PyTreeDef.init(keys: List<str>)`

Construct a PyTreeDef storing ordered leaf names.

Parameters:

- `keys` (`List<str>`): Ordered leaf key paths.

### `class PyTree`

Named parameter tree container supporting treeMap, treeFlatten, and treeUnflatten.

```up
import { PyTree, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = PyTree()
    res = obj.set("sample", x)
    print(res)
}
```

#### `PyTree.init()`

Initialize an empty PyTree.

#### `PyTree.set(key: str, value: Tensor) -> PyTree`

Insert or update a named Tensor leaf in this PyTree.

Parameters:

- `key` (`str`): Hierarchical leaf path (for example "layer1.weight").
- `value` (`Tensor`): Tensor leaf value.

Returns: This PyTree for fluent chaining.

#### `PyTree.get(key: str) -> Tensor`

Look up a Tensor leaf by key, throwing if missing.

Parameters:

- `key` (`str`): Leaf key path.

Returns: Stored Tensor leaf.

#### `PyTree.len() -> int`

Return the number of Tensor leaves stored in this PyTree.

Returns: Leaf count.

### `class FlattenedTree`

Result of treeFlatten pairing flattened Tensor leaves with their structural PyTreeDef.

Parameters:

- `leaves` (`List<Tensor>`): Ordered Tensor leaf list.
- `treedef` (`PyTreeDef`): Structural key metadata.

```up
import { FlattenedTree } from up.ml

func main() {
    obj = FlattenedTree([x], treedef)
    print(obj)
}
```

#### `FlattenedTree.init(leaves: List<Tensor>, treedef: PyTreeDef)`

Construct a FlattenedTree.

Parameters:

- `leaves` (`List<Tensor>`): Ordered Tensor leaf list.
- `treedef` (`PyTreeDef`): Structural key metadata.

### `func treeLeaves(tree: PyTree) -> List<Tensor>`

Extract the ordered list of Tensor leaves from a PyTree.

Parameters:

- `tree` (`PyTree`): Input PyTree.

Returns: List of leaf Tensors.

```up
import { treeLeaves } from up.ml

func main() {
    out = treeLeaves(tree)
    print(out)
}
```

### `func treeFlatten(tree: PyTree) -> FlattenedTree`

Flatten a PyTree into its ordered Tensor leaves and structural PyTreeDef.

Parameters:

- `tree` (`PyTree`): Input PyTree.

Returns: FlattenedTree containing leaves and treedef.

```up
import { treeFlatten } from up.ml

func main() {
    out = treeFlatten(tree)
    print(out)
}
```

### `func treeUnflatten(treedef: PyTreeDef, leaves: List<Tensor>) -> PyTree`

Reconstruct a PyTree from a PyTreeDef and replacement leaf Tensor list.

Parameters:

- `treedef` (`PyTreeDef`): Structural metadata from treeFlatten.
- `leaves` (`List<Tensor>`): Replacement Tensor leaves matching len(treedef.keys).

Returns: Reconstructed PyTree.

```up
import { treeUnflatten } from up.ml

func main() {
    out = treeUnflatten(treedef, [x])
    print(out)
}
```

### `func treeMap(fn: (Tensor) -> Tensor, tree: PyTree) -> PyTree`

Apply a unary Tensor transform to every leaf of a PyTree.

Parameters:

- `fn`: Leaf transformation (Tensor) -> Tensor.
- `tree`: Input PyTree.

Returns: Transformed PyTree with identical structure.

```up
import { treeMap } from up.ml

func main() {
    treeMap()
}
```

### `func treeMap2(fn: (Tensor, Tensor) -> Tensor, treeA: PyTree, treeB: PyTree) -> PyTree`

Apply a binary Tensor transform pairwise over two structurally identical PyTrees.

Parameters:

- `fn`: Pairwise leaf transform (Tensor, Tensor) -> Tensor.
- `treeA`: First PyTree.
- `treeB`: Second PyTree with matching keys.

Returns: Combined PyTree.

```up
import { treeMap2 } from up.ml

func main() {
    treeMap2()
}
```

### `func treeParamCount(tree: PyTree) -> int`

Count the total number of scalar parameters across all leaves of a PyTree.

Parameters:

- `tree` (`PyTree`): Input PyTree.

Returns: Total scalar parameter count.

```up
import { treeParamCount } from up.ml

func main() {
    out = treeParamCount(tree)
    print(out)
}
```

### `class ValueGradResult`

Result of valueAndGrad pairing scalar loss value with the analytic gradient Tensor.

Parameters:

- `value` (`Tensor`): Scalar output tensor.
- `gradVal` (`Tensor`): Analytic gradient tensor matching input shape.

```up
import { ValueGradResult, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = ValueGradResult(x, x)
    print(obj)
}
```

#### `ValueGradResult.init(value: Tensor, gradVal: Tensor)`

Construct a ValueGradResult.

Parameters:

- `value` (`Tensor`): Scalar output tensor.
- `gradVal` (`Tensor`): Analytic gradient tensor matching input shape.

### `func valueAndGrad(fn: (Tensor) -> Tensor, x: Tensor) -> ValueGradResult`

Evaluate both the scalar output and analytic gradient of fn at x.

Parameters:

- `fn`: Differentiable scalar-valued function (Tensor) -> Tensor.
- `x`: Input Tensor.

Returns: ValueGradResult containing value and grad.

```up
import { valueAndGrad } from up.ml

func main() {
    valueAndGrad()
}
```

### `func grad(fn: (Tensor) -> Tensor, x: Tensor) -> Tensor`

Compute the analytic gradient of scalar-valued fn with respect to x.

Parameters:

- `fn`: Differentiable scalar-valued function (Tensor) -> Tensor.
- `x`: Input Tensor.

Returns: Gradient Tensor matching x.shape.

```up
import { grad } from up.ml

func main() {
    grad()
}
```

### `class TreeValueGradResult`

Result of valueAndGradTree pairing scalar loss value with a list of parameter gradient Tensors.

Parameters:

- `value` (`Tensor`): Scalar output tensor.
- `grads` (`List<Tensor>`): List of analytic gradient Tensors matching each input parameter.

```up
import { TreeValueGradResult, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = TreeValueGradResult(x, [x])
    print(obj)
}
```

#### `TreeValueGradResult.init(value: Tensor, grads: List<Tensor>)`

Construct a TreeValueGradResult.

Parameters:

- `value` (`Tensor`): Scalar output tensor.
- `grads` (`List<Tensor>`): List of analytic gradient Tensors matching each input parameter.

### `func valueAndGradTree(fn: (List<Tensor>) -> Tensor, params: List<Tensor>) -> TreeValueGradResult`

Evaluate scalar value and analytic gradients with respect to a list of parameter Tensors across parameter tree leaves.

Parameters:

- `fn`: Scalar-valued function (List<Tensor>) -> Tensor.
- `params`: List of parameter Tensors.

Returns: TreeValueGradResult containing value and grads.

```up
import { valueAndGradTree } from up.ml

func main() {
    valueAndGradTree()
}
```

### `func jacrev(fn: (Tensor) -> Tensor, x: Tensor) -> Tensor`

Compute the exact reverse-mode Jacobian matrix [outSize, inSize] of a vector-valued function.

Parameters:

- `fn`: Differentiable function (Tensor) -> Tensor.
- `x`: Input Tensor.

Returns: 2D Jacobian Tensor of shape [outSize, x.size].

```up
import { jacrev } from up.ml

func main() {
    jacrev()
}
```

### `func jacfwd(fn: (Tensor) -> Tensor, x: Tensor, eps: float = 1e-5) -> Tensor`

Compute the forward-mode Jacobian matrix [outSize, inSize] using directional tangent JVP differences.

Parameters:

- `fn`: Differentiable function (Tensor) -> Tensor.
- `x`: Input Tensor.
- `eps`: Directional perturbation step (default 1e-5).

Returns: 2D Jacobian Tensor of shape [outSize, x.size].

```up
import { jacfwd } from up.ml

func main() {
    jacfwd()
}
```

### `func vmap(fn: (Tensor) -> Tensor, xs: Tensor, inAxis: int = 0) -> Tensor`

Vectorize a per-example function fn across batch axis inAxis, preserving autograd end-to-end.

Parameters:

- `fn`: Per-example function (Tensor) -> Tensor.
- `xs`: Batched input Tensor.
- `inAxis`: Batch axis along which to map (default 0).

Returns: Stacked output Tensor along axis 0.

```up
import { vmap } from up.ml

func main() {
    vmap()
}
```

### `class ScanStepResult`

Single step return value for recurrent scan carrying updated state and emitted per-step output.

Parameters:

- `carry` (`Tensor`): Next recurrent carry state.
- `output` (`Tensor`): Per-step emitted output Tensor.

```up
import { ScanStepResult, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = ScanStepResult(x, x)
    print(obj)
}
```

#### `ScanStepResult.init(carry: Tensor, output: Tensor)`

Construct a ScanStepResult.

Parameters:

- `carry` (`Tensor`): Next recurrent carry state.
- `output` (`Tensor`): Per-step emitted output Tensor.

### `class ScanResult`

Final return value of scan containing the final carry state and stacked per-step outputs.

Parameters:

- `carry` (`Tensor`): Final carry Tensor after all sequence steps.
- `outputs` (`Tensor`): Stacked output Tensor of shape [seqLen, ...].

```up
import { ScanResult, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = ScanResult(x, x)
    print(obj)
}
```

#### `ScanResult.init(carry: Tensor, outputs: Tensor)`

Construct a ScanResult.

Parameters:

- `carry` (`Tensor`): Final carry Tensor after all sequence steps.
- `outputs` (`Tensor`): Stacked output Tensor of shape [seqLen, ...].

### `func scan(stepFn: (Tensor, Tensor) -> ScanStepResult, initCarry: Tensor, xs: Tensor) -> ScanResult`

Scan a recurrent stepFn over axis 0 of xs carrying state from initCarry with full autograd.

Parameters:

- `stepFn`: Step function (carry: Tensor, x_t: Tensor) -> ScanStepResult.
- `initCarry`: Initial recurrent carry state.
- `xs`: Sequence input Tensor of shape [T, ...].

Returns: ScanResult containing final carry and stacked outputs [T, ...].

```up
import { scan } from up.ml

func main() {
    scan()
}
```

### `func fnLinear(x: Tensor, weight: Tensor, bias: Tensor, hasBias: bool = true) -> Tensor`

Stateless functional linear projection y = xW + b supporting arbitrary leading batch dimensions [..., inFeatures].

Parameters:

- `x` (`Tensor`): Input Tensor [..., inFeatures].
- `weight` (`Tensor`): Weight Tensor [inFeatures, outFeatures].
- `bias` (`Tensor`): Bias Tensor [outFeatures] (used when hasBias is true).
- `hasBias` (`bool`): Whether to add bias.

Returns: Projected Tensor [..., outFeatures].

```up
import { fnLinear, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    weight = randn([4, 4], 2, 0.5, true)
    bias = randn([4], 3, 0.1, true)
    out = fnLinear(x, weight, bias, true)
    print(out)
}
```

### `func fnLayerNorm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor`

Stateless functional LayerNorm over the last feature dimension.

Parameters:

- `x` (`Tensor`): Input Tensor [..., D].
- `weight` (`Tensor`): Scale gamma [D].
- `bias` (`Tensor`): Shift beta [D].
- `eps` (`float`): Numerical stability epsilon (default 1e-5).

Returns: Normalized Tensor.

```up
import { fnLayerNorm, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    weight = randn([4, 4], 2, 0.5, true)
    bias = randn([4], 3, 0.1, true)
    out = fnLayerNorm(x, weight, bias, 1e-5)
    print(out)
}
```

### `func fnRmsNorm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor`

Stateless functional RMSNorm over the last feature dimension.

Parameters:

- `x` (`Tensor`): Input Tensor [..., D].
- `weight` (`Tensor`): Scale parameter [D].
- `eps` (`float`): Numerical stability epsilon (default 1e-5).

Returns: RMS-normalized Tensor.

```up
import { fnRmsNorm, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    weight = randn([4, 4], 2, 0.5, true)
    out = fnRmsNorm(x, weight, 1e-5)
    print(out)
}
```

### `func fnGroupNorm(x: Tensor, numGroups: int, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor`

Stateless functional GroupNorm normalizing across numGroups channel groups for [B, C, ...] tensors.

Parameters:

- `x` (`Tensor`): Input Tensor [B, C, ...].
- `numGroups` (`int`): Number of channel groups dividing C.
- `weight` (`Tensor`): Affine weight [C].
- `bias` (`Tensor`): Affine bias [C].
- `eps` (`float`): Stability epsilon (default 1e-5).

Returns: Group-normalized Tensor matching x.shape.

```up
import { fnGroupNorm, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    weight = randn([4, 4], 2, 0.5, true)
    bias = randn([4], 3, 0.1, true)
    out = fnGroupNorm(x, 32, weight, bias, 1e-5)
    print(out)
}
```

### `func fnConv1d(x: Tensor, weight: Tensor, bias: Tensor, hasBias: bool = true, stride: int = 1, padding: int = 0) -> Tensor`

Stateless functional 1D convolution over [B, C_in, L] (or [C_in, L]) with full reverse-mode autograd.

Parameters:

- `x` (`Tensor`): Input feature Tensor.
- `weight` (`Tensor`): Kernel weight [C_out, C_in, K].
- `bias` (`Tensor`): Optional bias [C_out].
- `hasBias` (`bool`): Add bias when true.
- `stride` (`int`): Convolution stride (default 1).
- `padding` (`int`): Zero-padding per side (default 0).

Returns: Convolved output Tensor.

```up
import { fnConv1d, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    weight = randn([4, 4], 2, 0.5, true)
    bias = randn([4], 3, 0.1, true)
    out = fnConv1d(x, weight, bias, true, 1, 0)
    print(out)
}
```

### `func fnConv2d(x: Tensor, weight: Tensor, bias: Tensor, hasBias: bool = true, stride: int = 1, padding: int = 0) -> Tensor`

Stateless functional 2D convolution over [B, C_in, H, W] (or [C_in, H, W]) with native SIMD acceleration and full autograd.

Parameters:

- `x` (`Tensor`): Input feature map Tensor.
- `weight` (`Tensor`): Kernel weight [C_out, C_in, KH, KW].
- `bias` (`Tensor`): Optional bias [C_out].
- `hasBias` (`bool`): Add bias when true.
- `stride` (`int`): Spatial stride (default 1).
- `padding` (`int`): Symmetric zero-padding (default 0).

Returns: Convolved feature map Tensor.

```up
import { fnConv2d, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    weight = randn([4, 4], 2, 0.5, true)
    bias = randn([4], 3, 0.1, true)
    out = fnConv2d(x, weight, bias, true, 1, 0)
    print(out)
}
```

### `func fnConvTranspose2d(x: Tensor, weight: Tensor, bias: Tensor, hasBias: bool = true, stride: int = 1, padding: int = 0) -> Tensor`

Stateless functional 2D transposed convolution over [B, C_in, H, W] (or [C_in, H, W]) with full autograd.

Parameters:

- `x` (`Tensor`): Input feature map Tensor.
- `weight` (`Tensor`): Kernel weight [C_in, C_out, KH, KW].
- `bias` (`Tensor`): Optional bias [C_out].
- `hasBias` (`bool`): Add bias when true.
- `stride` (`int`): Upsampling stride (default 1).
- `padding` (`int`): Zero-padding (default 0).

Returns: Upsampled output feature map Tensor.

```up
import { fnConvTranspose2d, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    weight = randn([4, 4], 2, 0.5, true)
    bias = randn([4], 3, 0.1, true)
    out = fnConvTranspose2d(x, weight, bias, true, 1, 0)
    print(out)
}
```

### `func fnSdpa(q: Tensor, k: Tensor, v: Tensor, causal: bool = false, blockSize: int = 16, windowSize: int = 0) -> Tensor`

Stateless functional Scaled Dot-Product Attention delegating to O(N) tiled flashSdpa with causal, GQA/MQA, and sliding-window support.

Parameters:

- `q` (`Tensor`): Query Tensor.
- `k` (`Tensor`): Key Tensor.
- `v` (`Tensor`): Value Tensor.
- `causal` (`bool`): Apply causal mask when true (default false).
- `blockSize` (`int`): FlashAttention block size (default 16).
- `windowSize` (`int`): Sliding-window span (default 0 = full context).

Returns: Attended context Tensor matching q.shape.

```up
import { fnSdpa, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = fnSdpa(x, x, x, false, 16, 0)
    print(out)
}
```

## Lazy Fusion Graph & jit {#lazy}

Source: `src/lazy.up`. Zero-intermediate LazyTensor operator fusion (FMA, linear+bias+act, residual+LayerNorm, logSoftmax+NLL), FusedBufferPool, and cached JIT compiler.

```up
import { Tensor, randn, LazyTensor, jit } from up.ml

func main() {
    x = randn([4, 8], 5, 0.5, false)
    compiled = jit(func(t: Tensor) -> LazyTensor { return LazyTensor(t).fma(2.0, 0.5) })
    out = compiled.call(x)
    print("jit fused numel:", out.numel())
}
```

### `enum LazyOp`

Operation kind for stages in a LazyTensor fusion pipeline.

```up
import { LazyOp } from up.ml

func main() {
    mode = LazyOp.AddScalar # also: LazyOp.MulScalar, LazyOp.Fma
    print("selected:", mode)
}
```

Variants: `AddScalar`, `MulScalar`, `Fma`, `AddTensor`, `MulTensor`, `Relu`, `Gelu`, `Silu`, `Tanh`, `Sigmoid`, `Exp`, `LinearBias`, `LinearBiasAct`, `ResidualLayerNorm`, `LogSoftmaxNll`

### `class FusionStats`

Summary statistics describing how a LazyTensor fused its recorded stages.

Parameters:

- `originalOps` (`int`): Number of user-recorded operations before fusion.
- `fusedKernels` (`int`): Number of fused kernel launches executed.
- `eliminatedIntermediates` (`int`): Number of intermediate tensor allocations eliminated.
- `fusedPatterns` (`List<str>`): Descriptions of matched fusion patterns.

```up
import { FusionStats } from up.ml

func main() {
    obj = FusionStats(8, 3, 8, ["a", "b"])
    print(obj)
}
```

#### `FusionStats.init(originalOps: int, fusedKernels: int, eliminatedIntermediates: int, fusedPatterns: List<str>)`

Construct a FusionStats report.

Parameters:

- `originalOps` (`int`): Number of user-recorded operations before fusion.
- `fusedKernels` (`int`): Number of fused kernel launches executed.
- `eliminatedIntermediates` (`int`): Number of intermediate tensor allocations eliminated.
- `fusedPatterns` (`List<str>`): Descriptions of matched fusion patterns.

### `class FusedBufferPool`

Reusable flat float scratch buffer pool avoiding per-step heap allocations inside jit loops.

```up
import { FusedBufferPool } from up.ml

func main() {
    obj = FusedBufferPool()
    res = obj.acquireA(4)
    print(res)
}
```

#### `FusedBufferPool.init()`

Initialize an empty FusedBufferPool.

#### `FusedBufferPool.acquireA(n: int) -> List<float>`

Acquire primary scratch buffer of at least size n, reusing existing capacity when possible.

Parameters:

- `n` (`int`): Required float element count.

Returns: Scratch List<float> of length >= n.

#### `FusedBufferPool.acquireB(n: int) -> List<float>`

Acquire secondary scratch buffer of at least size n, reusing existing capacity when possible.

Parameters:

- `n` (`int`): Required float element count.

Returns: Scratch List<float> of length >= n.

### `class LazyStage`

Single operation descriptor stored inside a LazyTensor graph.

Parameters:

- `op` (`int`): LazyOp variant.
- `s1` (`float`): Primary scalar parameter.
- `s2` (`float`): Secondary scalar parameter.
- `actTag` (`int`): Fused activation tag (0=none, 1=relu, 2=gelu, 3=silu).
- `dummy` (`Tensor`): Placeholder tensor when optional tensor operands are unused.

```up
import { LazyStage, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = LazyStage(4, 0.5, 0.5, 4, x)
    print(obj)
}
```

#### `LazyStage.init(op: int, s1: float, s2: float, actTag: int, dummy: Tensor)`

Construct a LazyStage descriptor.

Parameters:

- `op` (`int`): LazyOp variant.
- `s1` (`float`): Primary scalar parameter.
- `s2` (`float`): Secondary scalar parameter.
- `actTag` (`int`): Fused activation tag (0=none, 1=relu, 2=gelu, 3=silu).
- `dummy` (`Tensor`): Placeholder tensor when optional tensor operands are unused.

### `func mlApplyScalarAct(x: float, actTag: int) -> float`

Evaluate a single scalar activation function (1=ReLU, 2=GELU, 3=SiLU, 4=Tanh, 5=Sigmoid, 6=Exp).

Parameters:

- `x` (`float`): Input scalar.
- `actTag` (`int`): Activation identifier.

Returns: Activated scalar.

```up
import { mlApplyScalarAct } from up.ml

func main() {
    out = mlApplyScalarAct(0.5, 4)
    print(out)
}
```

### `func mlIsElemLazyOp(op: int) -> bool`

Return true if a LazyOp is a pure elementwise operation eligible for single-pass loop fusion.

Parameters:

- `op` (`int`): LazyOp variant.

Returns: True when elementwise-fusible.

```up
import { mlIsElemLazyOp } from up.ml

func main() {
    out = mlIsElemLazyOp(4)
    print(out)
}
```

### `class LazyTensor`

Lazy computation graph node that fuses elementwise chains, linear+bias+activation, residual+LayerNorm, and logSoftmax+NLL.

Parameters:

- `base` (`Tensor`): Root input Tensor.

```up
import { LazyTensor, randn } from up.ml

func main() {
    bias = randn([4], 3, 0.1, true)
    obj = LazyTensor(bias)
    res = obj.fork()
    print(res)
}
```

#### `LazyTensor.init(base: Tensor)`

Construct a LazyTensor wrapping a materialized base Tensor.

Parameters:

- `base` (`Tensor`): Root input Tensor.

#### `LazyTensor.fork() -> LazyTensor`

Clone this LazyTensor stage list before appending a new operation (pure functional chaining).

Returns: Shallow-cloned LazyTensor ready for appending.

#### `LazyTensor.addScalar(s: float) -> LazyTensor`

Append scalar addition (+ s), fusing with a preceding mulScalar into a single FMA instruction.

Parameters:

- `s` (`float`): Scalar addend.

Returns: New LazyTensor.

#### `LazyTensor.mulScalar(s: float) -> LazyTensor`

Append scalar multiplication (* s).

Parameters:

- `s` (`float`): Scalar multiplier.

Returns: New LazyTensor.

#### `LazyTensor.fma(mulVal: float, addVal: float) -> LazyTensor`

Append explicit fused multiply-add (x * mulVal + addVal).

Parameters:

- `mulVal` (`float`): Scalar multiplier.
- `addVal` (`float`): Scalar addend.

Returns: New LazyTensor.

#### `LazyTensor.add(other: Tensor) -> LazyTensor`

Append element-wise tensor addition (+ other).

Parameters:

- `other` (`Tensor`): Tensor operand (broadcastable over trailing dim or matching size).

Returns: New LazyTensor.

#### `LazyTensor.mul(other: Tensor) -> LazyTensor`

Append element-wise tensor multiplication (* other).

Parameters:

- `other` (`Tensor`): Tensor operand.

Returns: New LazyTensor.

#### `LazyTensor.linear(weight: Tensor, bias: Tensor) -> LazyTensor`

Append fused affine projection (x * weight + bias), eligible for immediate activation epilogue fusion.

Parameters:

- `weight` (`Tensor`): 2D weight matrix of shape [K, N].
- `bias` (`Tensor`): 1D bias vector of shape [N].

Returns: New LazyTensor.

#### `LazyTensor.relu() -> LazyTensor`

Append ReLU activation, fusing into a preceding linear stage as a zero-allocation GEMM epilogue when possible.

Returns: New LazyTensor.

#### `LazyTensor.gelu() -> LazyTensor`

Append GELU activation, fusing into a preceding linear stage as a zero-allocation GEMM epilogue when possible.

Returns: New LazyTensor.

#### `LazyTensor.silu() -> LazyTensor`

Append SiLU activation, fusing into a preceding linear stage as a zero-allocation GEMM epilogue when possible.

Returns: New LazyTensor.

#### `LazyTensor.tanh() -> LazyTensor`

Append tanh activation to the fused elementwise chain.

Returns: New LazyTensor.

#### `LazyTensor.sigmoid() -> LazyTensor`

Append sigmoid activation to the fused elementwise chain.

Returns: New LazyTensor.

#### `LazyTensor.exp() -> LazyTensor`

Append exponential op to the fused elementwise chain.

Returns: New LazyTensor.

#### `LazyTensor.residualLayerNorm(residual: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> LazyTensor`

Append fused Residual-Add + LayerNorm kernel eliminating the intermediate residual sum tensor.

Parameters:

- `residual` (`Tensor`): Residual tensor matching current shape.
- `gamma` (`Tensor`): Scale vector of shape [D].
- `beta` (`Tensor`): Shift vector of shape [D].
- `eps` (`float`): Stability epsilon (default 1e-5).

Returns: New LazyTensor.

#### `LazyTensor.logSoftmaxNll(targets: List<int>) -> LazyTensor`

Append fused LogSoftmax + NLL Cross-Entropy loss kernel avoiding intermediate probability allocation.

Parameters:

- `targets` (`List<int>`): Ground-truth class indices matching batch rows.

Returns: New LazyTensor evaluating to scalar [1] loss.

#### `LazyTensor.fusionStats() -> FusionStats`

Compute fusion statistics reporting how many kernels and intermediate allocations are eliminated.

Returns: FusionStats report.

#### `LazyTensor.evalWithPool(pool: FusedBufferPool) -> Tensor`

Materialize this LazyTensor using a reusable FusedBufferPool to minimize heap allocations.

Parameters:

- `pool` (`FusedBufferPool`): Reusable FusedBufferPool scratch allocator.

Returns: Materialized output Tensor.

#### `LazyTensor.eval() -> Tensor`

Materialize this LazyTensor into a concrete Tensor in minimal fused passes.

Returns: Materialized output Tensor.

### `func Tensor.lazy() -> LazyTensor`

Enter lazy fused graph construction mode from any Tensor via up receiver extension.

Returns: LazyTensor wrapping this Tensor.

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.lazy()
    print(y.numel())
}
```

### `class JitCompiled`

Compiled JIT executable caching fused LazyTensor stage plans and scratch buffers across calls.

Parameters:

- `builder`: Function constructing a LazyTensor pipeline from an input Tensor.

```up
import { JitCompiled, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = JitCompiled()
    res = obj.call(x)
    print(res)
}
```

#### `JitCompiled.init(builder: (Tensor) -> LazyTensor)`

Construct a JitCompiled wrapper around a LazyTensor trace function.

Parameters:

- `builder`: Function constructing a LazyTensor pipeline from an input Tensor.

#### `JitCompiled.call(x: Tensor) -> Tensor`

Execute the compiled fused plan on input x, tracing once and reusing cached stages and buffers thereafter.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Materialized output Tensor.

#### `JitCompiled.stats() -> FusionStats`

Return FusionStats for the compiled graph (available after first call).

Returns: FusionStats report.

### `func jit(fn: (Tensor) -> LazyTensor) -> JitCompiled`

Compile a LazyTensor pipeline into a cached, buffer-reusing JitCompiled callable.

Parameters:

- `fn`: Traceable function (Tensor) -> LazyTensor.

Returns: JitCompiled executable.

```up
import { jit } from up.ml

func main() {
    jit()
}
```

## upflow Parallelism & Async Pipelines {#parallel}

Source: `src/parallel.up`. Multi-threaded MlFlowPool (parallelMatmul, parallelBatchedMatmul, parallelMultiHeadAttention, parallelGradAccum), MlPipe, AsyncDataLoader, parallel RL rollouts, and async .safetensors checkpointing.

```up
import { randn, MlFlowPool } from up.ml

func main() {
    pool = MlFlowPool(2)
    a = randn([8, 16], 1, 0.5, false)
    b = randn([16, 8], 2, 0.5, false)
    c = pool.parallelMatmul(a, b)
    print("parallelMatmul numel:", c.numel())
}
```

### `func mlParMatmulStrip(pa: Ptr, pb: Ptr, pc: Ptr, r0: int, r1: int, k: int, n: int) -> int`

Parallel row-strip GEMM worker launched via upflow over raw C double buffers.

Parameters:

- `pa` (`Ptr`): Pointer to left matrix [M, K].
- `pb` (`Ptr`): Pointer to right matrix [K, N].
- `pc` (`Ptr`): Pointer to output matrix [M, N].
- `r0` (`int`): Starting row inclusive.
- `r1` (`int`): Ending row exclusive.
- `k` (`int`): Shared inner dimension.
- `n` (`int`): Output column dimension.

Returns: Number of output rows computed.

```up
import { mlParMatmulStrip } from up.ml

func main() {
    out = mlParMatmulStrip(bufPtr, bufPtr, bufPtr, 4, 4, 3, 4)
    print(out)
}
```

### `func mlParBmmStrip(pa: Ptr, pb: Ptr, pc: Ptr, b0: int, b1: int, m: int, k: int, n: int) -> int`

Parallel batched matmul worker handling batch slice range [b0, b1).

Parameters:

- `pa` (`Ptr`): Pointer to [B, M, K].
- `pb` (`Ptr`): Pointer to [B, K, N].
- `pc` (`Ptr`): Pointer to [B, M, N].
- `b0` (`int`): Start batch index inclusive.
- `b1` (`int`): End batch index exclusive.
- `m` (`int`): Row count.
- `k` (`int`): Inner count.
- `n` (`int`): Column count.

Returns: Number of batch slices completed.

```up
import { mlParBmmStrip } from up.ml

func main() {
    out = mlParBmmStrip(bufPtr, bufPtr, bufPtr, 4, 4, 4, 3, 4)
    print(out)
}
```

### `func mlParMhaHeadWorker(pq: Ptr, pk: Ptr, pv: Ptr, po: Ptr, seqLen: int, dModel: int, headDim: int, h0: int, h1: int, causal: int) -> int`

Parallel Multi-Head Attention worker evaluating heads [h0, h1) for [T, D] Q/K/V tensors.

Parameters:

- `pq` (`Ptr`): Pointer to Q [T, D].
- `pk` (`Ptr`): Pointer to K [T, D].
- `pv` (`Ptr`): Pointer to V [T, D].
- `po` (`Ptr`): Pointer to output [T, D].
- `seqLen` (`int`): Sequence length T.
- `dModel` (`int`): Model dimension D.
- `headDim` (`int`): Per-head dimension Dh.
- `h0` (`int`): Start head index inclusive.
- `h1` (`int`): End head index exclusive.
- `causal` (`int`): Non-zero enables causal lower-triangular masking.

Returns: Number of heads evaluated.

```up
import { mlParMhaHeadWorker } from up.ml

func main() {
    out = mlParMhaHeadWorker(bufPtr, bufPtr, bufPtr, bufPtr, 4, 4, 8, 4, 4, 4)
    print(out)
}
```

### `func mlParGradAccumChunk(pAll: Ptr, pOut: Ptr, numGrads: int, n: int, i0: int, i1: int) -> int`

Parallel gradient accumulation worker averaging numGrads flat buffers across element slice [i0, i1).

Parameters:

- `pAll` (`Ptr`): Flattened buffer holding numGrads contiguous vectors of length n.
- `pOut` (`Ptr`): Destination averaged gradient buffer of length n.
- `numGrads` (`int`): Number of micro-batch / rank gradient buffers.
- `n` (`int`): Vector length.
- `i0` (`int`): Start element inclusive.
- `i1` (`int`): End element exclusive.

Returns: Number of elements reduced.

```up
import { mlParGradAccumChunk } from up.ml

func main() {
    out = mlParGradAccumChunk(bufPtr, bufPtr, 4, 4, 4, 4)
    print(out)
}
```

### `func mlParPrefetchBatchWorker(pX: Ptr, pY: Ptr, pIdx: Ptr, pOutX: Ptr, pOutY: Ptr, startIdx: int, batchSize: int, featDim: int, labelDim: int) -> int`

Parallel data prefetch worker packing a mini-batch from dataset X/Y into staging buffers.

Parameters:

- `pX` (`Ptr`): Full dataset features [N, featDim].
- `pY` (`Ptr`): Full dataset labels [N, labelDim].
- `pIdx` (`Ptr`): Shuffled sample index table [N].
- `pOutX` (`Ptr`): Staged batch features [batchSize, featDim].
- `pOutY` (`Ptr`): Staged batch labels [batchSize, labelDim].
- `startIdx` (`int`): Starting offset into pIdx.
- `batchSize` (`int`): Number of samples to stage.
- `featDim` (`int`): Feature width per sample.
- `labelDim` (`int`): Label width per sample.

Returns: Number of samples staged.

```up
import { mlParPrefetchBatchWorker } from up.ml

func main() {
    out = mlParPrefetchBatchWorker(bufPtr, bufPtr, bufPtr, bufPtr, bufPtr, 4, 8, 8, 8)
    print(out)
}
```

### `func mlParRlRolloutWorker(workerId: int, episodesPerWorker: int, maxSteps: int, seed: int, pRewards: Ptr, pSteps: Ptr) -> int`

Parallel RL rollout worker executing episodesPerWorker CartPole-like balance rollouts concurrently via upflow.

Parameters:

- `workerId` (`int`): Worker identifier.
- `episodesPerWorker` (`int`): Number of episodes to simulate.
- `maxSteps` (`int`): Maximum steps per episode.
- `seed` (`int`): Base random seed.
- `pRewards` (`Ptr`): Output buffer [numWorkers * episodesPerWorker] storing episode rewards.
- `pSteps` (`Ptr`): Output buffer [numWorkers * episodesPerWorker] storing episode lengths.

Returns: Total environment steps collected by this worker.

```up
import { mlParRlRolloutWorker } from up.ml

func main() {
    out = mlParRlRolloutWorker(3, 3, 4, 42, bufPtr, bufPtr)
    print(out)
}
```

### `func mlAsyncWriteFileWorker(path: str, pSrc: Ptr, nBytes: int) -> int`

Async binary checkpoint file writer worker launched via upflow.

Parameters:

- `path` (`str`): Destination checkpoint path.
- `pSrc` (`Ptr`): Pointer to serialized binary buffer.
- `nBytes` (`int`): Byte length to write.

Returns: Number of bytes written.

```up
import { mlAsyncWriteFileWorker } from up.ml

func main() {
    out = mlAsyncWriteFileWorker("/tmp/model.upgraph", bufPtr, 4)
    print(out)
}
```

### `class MlPipe`

Bounded FIFO batch pipe coordinating producer and consumer stages in ML data pipelines.

Parameters:

- `capacity` (`int`): Maximum queued batches (minimum 1).

```up
import { MlPipe, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = MlPipe(4)
    obj.send(x, x)
}
```

#### `MlPipe.init(capacity: int = 4)`

Initialize an MlPipe with maximum buffered batch capacity.

Parameters:

- `capacity` (`int`): Maximum queued batches (minimum 1).

#### `MlPipe.send(x: Tensor, y: Tensor) -> nil`

Push a (features, targets) Tensor batch pair into the pipe.

Parameters:

- `x` (`Tensor`): Batch feature Tensor.
- `y` (`Tensor`): Batch target Tensor.

#### `MlPipe.hasNext() -> bool`

Return true when at least one batch is queued in the pipe.

Returns: Non-empty flag.

#### `MlPipe.recv() -> List<Tensor>`

Pop and return the oldest queued batch pair [x, y] from the pipe.

Returns: Two-element List<Tensor> [x, y].

#### `MlPipe.len() -> int`

Return the number of batches currently buffered in this pipe.

Returns: Buffered batch count.

### `class MlFlowPool`

Fixed-worker upflow execution pool accelerating matmul, batched matmul, multi-head attention, and gradient reduction.

Parameters:

- `workers` (`int`): Worker thread count (default 4, minimum 1).

```up
import { MlFlowPool, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = MlFlowPool(4)
    res = obj.parallelMatmul(x, bias)
    print(res)
}
```

#### `MlFlowPool.init(workers: int = 4)`

Initialize an MlFlowPool with the requested number of upflow worker threads.

Parameters:

- `workers` (`int`): Worker thread count (default 4, minimum 1).

#### `MlFlowPool.parallelMatmul(a: Tensor, b: Tensor) -> Tensor`

Compute 2D matrix multiplication a [M, K] x b [K, N] in parallel across upflow workers.

Parameters:

- `a` (`Tensor`): Left 2D Tensor.
- `b` (`Tensor`): Right 2D Tensor.

Returns: Product Tensor of shape [M, N].

#### `MlFlowPool.parallelBatchedMatmul(a: Tensor, b: Tensor) -> Tensor`

Compute 3D batched matrix multiplication a [B, M, K] x b [B, K, N] in parallel across upflow workers.

Parameters:

- `a` (`Tensor`): Left 3D Tensor.
- `b` (`Tensor`): Right 3D Tensor.

Returns: Product Tensor of shape [B, M, N].

#### `MlFlowPool.parallelMultiHeadAttention(q: Tensor, k: Tensor, v: Tensor, numHeads: int, causal: bool = false) -> Tensor`

Compute Multi-Head Attention over Q, K, V [T, D] splitting heads concurrently across upflow workers.

Parameters:

- `q` (`Tensor`): Query Tensor [T, D].
- `k` (`Tensor`): Key Tensor [T, D].
- `v` (`Tensor`): Value Tensor [T, D].
- `numHeads` (`int`): Number of attention heads dividing D.
- `causal` (`bool`): Enable causal lower-triangular mask when true.

Returns: Attention context Tensor [T, D].

#### `MlFlowPool.parallelGradAccum(grads: List<Tensor>) -> Tensor`

Average a list of data-parallel gradient tensors across elements using parallel upflow workers.

Parameters:

- `grads` (`List<Tensor>`): List of equal-sized gradient Tensors.

Returns: Averaged gradient Tensor.

### `class ParallelRolloutBatch`

Aggregated summary of parallel RL rollouts executed concurrently across an upflow FlowGroup.

Parameters:

- `episodeRewards` (`List<float>`): Per-episode cumulative rewards.
- `episodeSteps` (`List<int>`): Per-episode lengths.
- `totalSteps` (`int`): Total environment steps collected.
- `meanReward` (`float`): Mean episode return across all workers.
- `numWorkers` (`int`): Number of concurrent rollout workers.

```up
import { ParallelRolloutBatch } from up.ml

func main() {
    obj = ParallelRolloutBatch([0.1, 0.2, 0.3, 0.4], [1, 2, 3, 4], 4, 0.5, 3)
    print(obj)
}
```

#### `ParallelRolloutBatch.init(episodeRewards: List<float>, episodeSteps: List<int>, totalSteps: int, meanReward: float, numWorkers: int)`

Construct a ParallelRolloutBatch.

Parameters:

- `episodeRewards` (`List<float>`): Per-episode cumulative rewards.
- `episodeSteps` (`List<int>`): Per-episode lengths.
- `totalSteps` (`int`): Total environment steps collected.
- `meanReward` (`float`): Mean episode return across all workers.
- `numWorkers` (`int`): Number of concurrent rollout workers.

### `func parallelRolloutEpisodes(numWorkers: int = 4, episodesPerWorker: int = 4, maxSteps: int = 100, seed: int = 42) -> ParallelRolloutBatch`

Execute parallel RL environment rollouts across numWorkers concurrent upflow worker threads.

Parameters:

- `numWorkers` (`int`): Number of concurrent upflow rollout workers.
- `episodesPerWorker` (`int`): Episodes simulated per worker.
- `maxSteps` (`int`): Maximum steps per episode (default 100).
- `seed` (`int`): Base PRNG seed (default 42).

Returns: ParallelRolloutBatch with aggregated rewards and step counts.

```up
import { parallelRolloutEpisodes } from up.ml

func main() {
    out = parallelRolloutEpisodes(4, 4, 100, 42)
    print(out)
}
```

### `class AsyncDataLoader`

Concurrent prefetching DataLoader using upflow background batch staging and MlPipe buffering.

Parameters:

- `x` (`Tensor`): Feature dataset Tensor of shape [N, ...].
- `y` (`Tensor`): Target dataset Tensor of shape [N, ...].
- `batchSize` (`int`): Mini-batch size.
- `shuffle` (`bool`): Shuffle dataset order on each epoch reset (default true).
- `dropLast` (`bool`): Drop trailing partial mini-batch when true (default false).
- `prefetchWorkers` (`int`): Concurrent upflow staging workers per epoch (default 2).
- `seed` (`int`): Deterministic shuffle seed (default 42).

```up
import { AsyncDataLoader, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = AsyncDataLoader(x, x, 8, true, false, 2, 42)
    obj.prepareEpoch()
}
```

#### `AsyncDataLoader.init(x: Tensor, y: Tensor, batchSize: int, shuffle: bool = true, dropLast: bool = false, prefetchWorkers: int = 2, seed: int = 42)`

Initialize an AsyncDataLoader over feature tensor x [N, featDim] and target tensor y [N, labelDim].

Parameters:

- `x` (`Tensor`): Feature dataset Tensor of shape [N, ...].
- `y` (`Tensor`): Target dataset Tensor of shape [N, ...].
- `batchSize` (`int`): Mini-batch size.
- `shuffle` (`bool`): Shuffle dataset order on each epoch reset (default true).
- `dropLast` (`bool`): Drop trailing partial mini-batch when true (default false).
- `prefetchWorkers` (`int`): Concurrent upflow staging workers per epoch (default 2).
- `seed` (`int`): Deterministic shuffle seed (default 42).

#### `AsyncDataLoader.prepareEpoch() -> nil`

Shuffle indices (when shuffle is true) and prefetch all mini-batches concurrently via upflow into this.pipe.

#### `AsyncDataLoader.hasNext() -> bool`

Return true when another prefetched mini-batch is ready to consume.

Returns: True if batches remain in this epoch.

#### `AsyncDataLoader.nextBatch() -> List<Tensor>`

Consume the next prefetched [xBatch, yBatch] mini-batch pair from the pipe.

Returns: Two-element List<Tensor> [xBatch, yBatch].

#### `AsyncDataLoader.remainingBatches() -> int`

Return the number of prefetched mini-batches remaining in the current epoch.

Returns: Remaining batch count.

### `func saveCheckpointAsync(sd: StateDict, path: str) -> int`

Save a StateDict checkpoint asynchronously to a standard .safetensors file via an upflow background worker.

Parameters:

- `sd` (`StateDict`): StateDict to persist in standard F32 safetensors format.
- `path` (`str`): Destination .safetensors file path.

Returns: Total bytes written once background worker settles.

```up
import { saveCheckpointAsync } from up.ml

func main() {
    out = saveCheckpointAsync(sd, "/tmp/model.upgraph")
    print(out)
}
```

### `func flashMultiHeadAttention(q: Tensor, k: Tensor, v: Tensor, numHeads: int, causal: bool = false, blockSize: int = 32) -> Tensor`

Compute Flash-style online-softmax tiled Multi-Head Attention over Q, K, V [T, D] in O(T) working memory.

Parameters:

- `q` (`Tensor`): Query Tensor of shape [seqLen, dModel].
- `k` (`Tensor`): Key Tensor of shape [seqLen, dModel].
- `v` (`Tensor`): Value Tensor of shape [seqLen, dModel].
- `numHeads` (`int`): Number of attention heads dividing dModel.
- `causal` (`bool`): Apply lower-triangular causal attention masking when true.
- `blockSize` (`int`): Key/value tile size for online-softmax accumulation (default 32).

Returns: Attention context Tensor of shape [seqLen, dModel].

```up
import { flashMultiHeadAttention, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = flashMultiHeadAttention(x, x, x, 4, false, 32)
    print(out)
}
```

### `func Tensor.flashAttention(k: Tensor, v: Tensor, causal: bool = false, blockSize: int = 32) -> Tensor`

Compute single-head Flash-style tiled scaled dot-product attention via Tensor receiver extension.

Parameters:

- `k` (`Tensor`): Key Tensor of shape [seqLen, headDim].
- `v` (`Tensor`): Value Tensor of shape [seqLen, headDim].
- `causal` (`bool`): Apply lower-triangular causal mask when true.
- `blockSize` (`int`): Key/value tile size for online softmax (default 32).

Returns: Attention context Tensor of shape [seqLen, headDim].

```up
import { randn } from up.ml

func main() {
    x = randn([2, 4], 42, 0.5, true)
    y = x.flashAttention(x, x, false, 32)
    print(y.numel())
}
```

## Reactive watch / .stream() Telemetry {#reactive}

Source: `src/reactive.up`. WatchScalar, MetricStream (.filter/.map/.ema/.windowMean/.takeEvery/.onNaN/.subscribe), and ReactiveTrainer.

```up
import { watchScalar, MetricStream } from up.ml

func main() {
    lossWatch = watchScalar(1.5)
    stream = MetricStream()
    lossWatch.set(0.82)
    stream.emit(0.82)
    print("latest loss:", lossWatch.get())
}
```

### `func mlIsNonFinite(v: float) -> bool`

Return true when a float64 value is NaN or +/-Infinity.

Parameters:

- `v` (`float`): Scalar value to inspect.

Returns: True when v is NaN or infinite.

```up
import { mlIsNonFinite } from up.ml

func main() {
    out = mlIsNonFinite(0.5)
    print(out)
}
```

### `class MetricCollector`

Sink collecting emitted scalar telemetry values from a MetricStream.

```up
import { MetricCollector } from up.ml

func main() {
    obj = MetricCollector()
    res = obj.count()
    print(res)
}
```

#### `MetricCollector.init()`

Initialize an empty MetricCollector.

#### `MetricCollector.count() -> int`

Return the number of collected metric events.

Returns: Event count.

#### `MetricCollector.last() -> float`

Return the most recently collected value (or 0.0 if empty).

Returns: Latest float value.

### `class MetricStream`

Composable reactive training telemetry stream supporting filter, map, ema, windowMean, takeEvery, onNaN, subscribe, and collect.

```up
import { MetricStream } from up.ml

func main() {
    obj = MetricStream()
    obj.emit(0.5)
}
```

#### `MetricStream.init()`

Initialize an empty MetricStream.

#### `MetricStream.emit(v: float) -> nil`

Emit a new scalar metric observation synchronously to all attached downstream subscribers.

Parameters:

- `v` (`float`): Metric value.

#### `MetricStream.subscribe(cb: (float) -> nil) -> MetricStream`

Attach a subscriber callback invoked on every emitted sample.

Parameters:

- `cb`: Callback (float) -> nil.

Returns: This MetricStream for fluent chaining.

#### `MetricStream.collect() -> MetricCollector`

Attach a MetricCollector sink capturing every emitted sample.

Returns: Populated MetricCollector handle.

#### `MetricStream.filter(pred: (float) -> bool) -> MetricStream`

Derive a downstream MetricStream forwarding only samples matching pred.

Parameters:

- `pred`: Filter predicate (float) -> bool.

Returns: Filtered MetricStream.

#### `MetricStream.map(f: (float) -> float) -> MetricStream`

Derive a downstream MetricStream transforming each emitted sample with f.

Parameters:

- `f`: Mapping transform (float) -> float.

Returns: Mapped MetricStream.

#### `MetricStream.ema(alpha: float = 0.2) -> MetricStream`

Derive a downstream MetricStream computing an Exponential Moving Average with smoothing weight alpha.

Parameters:

- `alpha` (`float`): Smoothing factor in (0, 1].

Returns: EMA MetricStream.

#### `MetricStream.windowMean(window: int = 10) -> MetricStream`

Derive a downstream MetricStream emitting the trailing sliding-window arithmetic mean.

Parameters:

- `window` (`int`): Positive sliding window size.

Returns: Window-mean MetricStream.

#### `MetricStream.takeEvery(n: int) -> MetricStream`

Derive a downstream MetricStream emitting every n-th sample (1-indexed: n, 2n, 3n, ...).

Parameters:

- `n` (`int`): Sampling stride >= 1.

Returns: Decimated MetricStream.

#### `MetricStream.anomalies() -> MetricStream`

Derive a downstream MetricStream emitting only non-finite (NaN / Inf) anomaly samples.

Returns: Anomaly MetricStream.

#### `MetricStream.onNaN(cb: (float) -> nil) -> MetricStream`

Attach a callback invoked immediately whenever a NaN or Inf sample passes through this stream.

Parameters:

- `cb`: Anomaly callback (float) -> nil.

Returns: This MetricStream for fluent chaining.

### `class WatchScalar`

Reactive watched scalar signal implementing up's watch / .stream() / .subscribe() telemetry contract.

Parameters:

- `initVal` (`float`): Starting value.

```up
import { WatchScalar } from up.ml

func main() {
    obj = WatchScalar(0.0)
    res = obj.get()
    print(res)
}
```

#### `WatchScalar.init(initVal: float = 0.0)`

Initialize a WatchScalar with an initial float64 value.

Parameters:

- `initVal` (`float`): Starting value.

#### `WatchScalar.get() -> float`

Read the current watched scalar value.

Returns: Current float64 value.

#### `WatchScalar.set(nextVal: float) -> nil`

Update the watched scalar value and notify all change subscribers and downstream .stream() pipelines.

Parameters:

- `nextVal` (`float`): Updated float64 value.

#### `WatchScalar.subscribe(cb: (float, float) -> nil) -> nil`

Subscribe to (oldVal, newVal) transitions on this watched scalar.

Parameters:

- `cb`: Transition callback (float, float) -> nil.

#### `WatchScalar.stream() -> MetricStream`

Access the composable MetricStream fed by every update to this watched scalar.

Returns: Downstream MetricStream.

### `func watchScalar(initVal: float = 0.0) -> WatchScalar`

Construct a new reactive WatchScalar initialized to initVal.

Parameters:

- `initVal` (`float`): Starting scalar value (default 0.0).

Returns: Initialized WatchScalar.

```up
import { watchScalar } from up.ml

func main() {
    out = watchScalar(0.0)
    print(out)
}
```

### `class ReactiveTrainer`

Reactive training loop orchestrator exposing watched loss, step, lr, and gradNorm streams for declarative control.

```up
import { ReactiveTrainer } from up.ml

func main() {
    obj = ReactiveTrainer()
    obj.recordStep(4, 0.5, 0.001, 0.0)
}
```

#### `ReactiveTrainer.init()`

Initialize a ReactiveTrainer with live watched loss, step, lr, and gradNorm streams.

#### `ReactiveTrainer.recordStep(stepNum: int, lossVal: float, lrVal: float, gradNormVal: float = 0.0) -> nil`

Record a completed training step, emitting live updates onto step, loss, lr, and gradNorm streams.

Parameters:

- `stepNum` (`int`): Completed training step index.
- `lossVal` (`float`): Scalar training loss value.
- `lrVal` (`float`): Active learning rate.
- `gradNormVal` (`float`): Global gradient L2 norm.

#### `ReactiveTrainer.enableEarlyStopping(patience: int = 5, minDelta: float = 1e-4) -> ReactiveTrainer`

Declaratively wire reactive early stopping onto this.loss.stream().

Parameters:

- `patience` (`int`): Number of consecutive non-improving steps before setting shouldStop = true.
- `minDelta` (`float`): Minimum required decrease in loss to count as improvement.

Returns: This ReactiveTrainer for chaining.

#### `ReactiveTrainer.enableNanGuard() -> ReactiveTrainer`

Declaratively wire NaN/Inf anomaly detection onto loss and gradNorm streams to halt diverging runs immediately.

Returns: This ReactiveTrainer for chaining.

#### `ReactiveTrainer.enableCheckpointEvery(interval: int, pathPrefix: str, sdProvider: () -> StateDict) -> ReactiveTrainer`

Declaratively trigger non-blocking upflow .safetensors checkpoints every interval steps via step.stream().

Parameters:

- `interval`: Step cadence between checkpoints.
- `pathPrefix`: File path prefix (step index and .safetensors are appended).
- `sdProvider`: Zero-arg closure returning the current model StateDict.

Returns: This ReactiveTrainer for chaining.

## Scoped Runtime & NdArray Interop {#context}

Source: `src/context.up`. MlRuntime scoped noGradBlock/enableGrad/autocast contexts and up.num-compatible NdArrayView.

```up
import { MlRuntime, noGradBlock, randn } from up.ml

func main() {
    rt = MlRuntime()
    x = randn([2, 4], 3, 0.5, true)
    noGradBlock(rt) { r =>
        y = r.tensor(x.data, x.shape, false)
        print("inside noGradBlock requiresGrad:", y.requiresGrad)
    }
}
```

### `func quantizeAutocast(x: float, dtype: str = "fp32") -> float`

Quantize a scalar float to simulate reduced-precision autocast dtypes ("bf16", "fp16", or "fp32").

Parameters:

- `x` (`float`): Input float value.
- `dtype` (`str`): Target precision string ("fp32", "bf16", or "fp16").

Returns: Precision-rounded scalar value.

```up
import { quantizeAutocast } from up.ml

func main() {
    out = quantizeAutocast(0.5, "fp32")
    print(out)
}
```

### `class MlRuntime`

Scoped ML execution context managing gradient tracking, active device, and autocast precision.

Parameters:

- `dev` (`Device`): Initial compute device (defaults to CPU).
- `gradEnabled` (`bool`): Whether autograd graph construction is active.
- `dtype` (`str`): Initial autocast dtype ("fp32", "bf16", or "fp16").

```up
import { MlRuntime, deviceCpu } from up.ml

func main() {
    obj = MlRuntime(deviceCpu(), true, "fp32")
    res = obj.tensor([0.1, 0.2, 0.3, 0.4], [2, 4], false)
    print(res)
}
```

#### `MlRuntime.init(dev: Device = deviceCpu(), gradEnabled: bool = true, dtype: str = "fp32")`

Initialize an MlRuntime with gradients enabled, CPU device, and FP32 precision.

Parameters:

- `dev` (`Device`): Initial compute device (defaults to CPU).
- `gradEnabled` (`bool`): Whether autograd graph construction is active.
- `dtype` (`str`): Initial autocast dtype ("fp32", "bf16", or "fp16").

#### `MlRuntime.tensor(data: List<float>, shape: List<int>, requiresGrad: bool = false) -> Tensor`

Create a new Tensor respecting the runtime's active device, gradEnabled flag, and autocast dtype.

Parameters:

- `data` (`List<float>`): Flat row-major element buffer.
- `shape` (`List<int>`): Target tensor shape.
- `requiresGrad` (`bool`): Requested gradient tracking flag (overridden to false when gradEnabled is false).

Returns: Newly constructed Tensor.

#### `MlRuntime.cast(x: Tensor) -> Tensor`

Cast an existing Tensor into the runtime's active autocast dtype and device.

Parameters:

- `x` (`Tensor`): Input tensor.

Returns: Casted tensor on the runtime device.

### `func noGradBlock(rt: MlRuntime, body: func(MlRuntime) -> nil) -> nil`

Execute a trailing block with gradient tracking temporarily disabled on the given MlRuntime.

Parameters:

- `rt`: Active MlRuntime instance.
- `body`: Trailing block invoked with gradient tracking disabled.

```up
import { MlRuntime, noGradBlock } from up.ml
func main() {
    rt = MlRuntime()
    noGradBlock(rt) { r =>
        t = r.tensor([1.0, 2.0], [2], requiresGrad = true)
        print(t.requiresGrad)
    }
}
```

### `func enableGrad(rt: MlRuntime, body: func(MlRuntime) -> nil) -> nil`

Execute a trailing block with gradient tracking explicitly enabled on the given MlRuntime.

Parameters:

- `rt`: Active MlRuntime instance.
- `body`: Trailing block invoked with gradient tracking enabled.

```up
import { enableGrad } from up.ml

func main() {
    enableGrad()
}
```

### `func withDeviceBlock(rt: MlRuntime, dev: Device, body: func(MlRuntime) -> nil) -> nil`

Execute a trailing block with a temporary active compute Device on the given MlRuntime.

Parameters:

- `rt`: Active MlRuntime instance.
- `dev`: Device to activate inside the block.
- `body`: Trailing block invoked while dev is active.

```up
import { withDeviceBlock } from up.ml

func main() {
    withDeviceBlock()
}
```

### `func autocast(rt: MlRuntime, dtype: str = "bf16", body: func(MlRuntime) -> nil) -> nil`

Execute a trailing block with mixed-precision autocast enabled ("bf16" or "fp16").

Parameters:

- `rt`: Active MlRuntime instance.
- `dtype`: Precision mode ("bf16", "fp16", or "fp32").
- `body`: Trailing block invoked while autocast is active.

```up
import { autocast } from up.ml

func main() {
    autocast()
}
```

### `class NdArrayView`

Lightweight up.num NdArray-compatible strided buffer descriptor for zero-copy Tensor interop.

Parameters:

- `data` (`List<float>`): Backing floating-point buffer.
- `shape` (`List<int>`): Dimension sizes.
- `offset` (`int`): Starting offset into data.

```up
import { NdArrayView } from up.ml

func main() {
    obj = NdArrayView([0.1, 0.2, 0.3, 0.4], [2, 4], 0)
    res = obj.isContiguous()
    print(res)
}
```

#### `NdArrayView.init(data: List<float>, shape: List<int>, offset: int = 0)`

Construct an NdArrayView wrapping a flat data buffer with explicit shape and optional strides.

Parameters:

- `data` (`List<float>`): Backing floating-point buffer.
- `shape` (`List<int>`): Dimension sizes.
- `offset` (`int`): Starting offset into data.

#### `NdArrayView.isContiguous() -> bool`

Return true when this view starts at offset 0 and spans a contiguous C-order buffer.

Returns: Contiguity flag.

#### `NdArrayView.toFlatList() -> List<float>`

Materialize a contiguous flat copy of the view elements.

Returns: Contiguous List<float>.

## Neural Network Modules {#nn-modules}

Source: `src/nn_modules.up`. Module, Sequential (trailing-block sequential { ... }), ModuleList, Linear, LayerNorm, RMSNorm, GroupNorm, BatchNorm1d, BatchNorm2d, Dropout, Embedding, Flatten, and Residual.

```up
import { Linear, LayerNorm, Dropout, Sequential, randn } from up.ml

func main() {
    model = Sequential()
    _ = model.add(Linear(16, 32, true, 1).asModule())
        .add(LayerNorm(32).asModule())
        .add(Dropout(0.1, 2).asModule())
        .add(Linear(32, 4, true, 3).asModule())

    x = randn([2, 16], 42)
    logits = model.infer(x)
    print("logits numel:", logits.numel())
}
```

### `class NamedParam`

Named parameter pair returned by Module.namedParameters().

Parameters:

- `name` (`str`): Hierarchical parameter name (for example "0.weight").
- `tensorVal` (`Tensor`): Parameter Tensor reference.

```up
import { NamedParam, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = NamedParam("demo", x)
    print(obj)
}
```

#### `NamedParam.init(name: str, tensorVal: Tensor)`

Construct a NamedParam entry.

Parameters:

- `name` (`str`): Hierarchical parameter name (for example "0.weight").
- `tensorVal` (`Tensor`): Parameter Tensor reference.

### `class Module`

Polymorphic neural network module handle supporting forward, parameters, stateDict, train/eval, zeroGrad, and to(device).

Parameters:

- `name` (`str`): Human-readable layer/module type name.
- `fwdFn` (`(Tensor) -> Tensor, paramsFn: (`): Forward pass closure (Tensor) -> Tensor.

```up
import { Module, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = Module("demo", fwdFn)
    res = obj.forward(x)
    print(res)
}
```

#### `Module.init(name: str, fwdFn: (Tensor) -> Tensor, paramsFn: () -> List<Tensor>, namedFn: () -> List<NamedParam>, modeFn: (bool) -> nil`

Construct a polymorphic Module wrapper binding forward, parameter discovery, and train/eval callbacks.

Parameters:

- `name` (`str`): Human-readable layer/module type name.
- `fwdFn` (`(Tensor) -> Tensor, paramsFn: (`): Forward pass closure (Tensor) -> Tensor.

Returns: Returns `List<Tensor>,`.

#### `Module.forward(x: Tensor) -> Tensor`

Run the forward pass of this module on input tensor x.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Output Tensor.

#### `Module.parameters() -> List<Tensor>`

Return all trainable parameter Tensors owned by this module and its children.

Returns: Flat List<Tensor> of parameters.

#### `Module.namedParameters() -> List<NamedParam>`

Return all named parameter entries with hierarchical dot-separated keys.

Returns: List<NamedParam>.

#### `Module.stateDict() -> StateDict`

Export this module's parameters into a safetensors-compatible StateDict.

Returns: Populated StateDict.

#### `Module.loadStateDict(sd: StateDict) -> int`

Restore matching parameter values in-place from a StateDict.

Parameters:

- `sd` (`StateDict`): Source StateDict.

Returns: Number of parameter tensors loaded.

#### `Module.train() -> Module`

Switch this module and all children into training mode.

Returns: This Module for chaining.

#### `Module.eval() -> Module`

Switch this module and all children into evaluation mode (disables dropout and freezes BatchNorm running stats).

Returns: This Module for chaining.

#### `Module.infer(x: Tensor) -> Tensor`

Execute a single inference forward pass in eval + inferenceScope mode and restore the previous training state.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Detached output Tensor produced without autograd overhead.

#### `Module.zeroGrad() -> nil`

Zero gradient buffers across all trainable parameters in this module.

#### `Module.to(dev: Device) -> Module`

Update target device placement metadata across this module and all parameters.

Parameters:

- `dev` (`Device`): Destination Device.

Returns: This Module for chaining.

#### `Module.numParameters() -> int`

Return total scalar parameter count across all parameters in this module.

Returns: Parameter count.

### `class ModuleList`

Ordered container of child Modules.

```up
import { ModuleList } from up.ml

func main() {
    obj = ModuleList()
    res = obj.append(m)
    print(res)
}
```

#### `ModuleList.init()`

Initialize an empty ModuleList.

#### `ModuleList.append(m: Module) -> ModuleList`

Append a Module to this list.

Parameters:

- `m` (`Module`): Child Module.

Returns: This ModuleList for chaining.

#### `ModuleList.at(idx: int) -> Module`

Retrieve child Module at index idx.

Parameters:

- `idx` (`int`): Zero-based child index.

Returns: Child Module.

#### `ModuleList.len() -> int`

Return the number of child modules in this list.

Returns: Child count.

#### `ModuleList.parameters() -> List<Tensor>`

Collect all parameters across child modules.

Returns: Flat List<Tensor>.

#### `ModuleList.namedParameters() -> List<NamedParam>`

Collect all named parameters prefixed by child index ("0.weight", "1.bias", ...).

Returns: List<NamedParam>.

#### `ModuleList.train() -> nil`

Set all child modules to training mode.

#### `ModuleList.eval() -> nil`

Set all child modules to evaluation mode.

#### `ModuleList.zeroGrad() -> nil`

Zero gradients across all child modules.

### `class Sequential`

Sequential pipeline container executing child Modules in order.

```up
import { Sequential, Linear, LayerNorm, Dropout, randn } from up.ml

func main() {
    net = Sequential()
    _ = net.add(Linear(8, 16, true, 1).asModule())
        .add(LayerNorm(16).asModule())
        .add(Dropout(0.1, 2).asModule())
        .add(Linear(16, 2, true, 3).asModule())

    logits = net.infer(randn([3, 8], 9))
    print("logits numel:", logits.numel())
}
```

#### `Sequential.init()`

Initialize an empty Sequential container.

#### `Sequential.add(m: Module) -> Sequential`

Append a Module stage to this Sequential container.

Parameters:

- `m` (`Module`): Module to append.

Returns: This Sequential container for chaining.

#### `Sequential.forward(x: Tensor) -> Tensor`

Run input Tensor x sequentially through all child modules.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Final output Tensor.

#### `Sequential.infer(x: Tensor) -> Tensor`

Execute a single inference step in eval + inferenceScope mode with O(1) activation memory and restore training state.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Detached output Tensor.

#### `Sequential.parameters() -> List<Tensor>`

Collect all trainable parameters from all stages.

Returns: Flat List<Tensor>.

#### `Sequential.namedParameters() -> List<NamedParam>`

Collect all named parameters across all stages.

Returns: List<NamedParam>.

#### `Sequential.stateDict() -> StateDict`

Export StateDict for all stages.

Returns: StateDict.

#### `Sequential.loadStateDict(sd: StateDict) -> int`

Load StateDict into all stages.

Parameters:

- `sd` (`StateDict`): Source StateDict.

Returns: Number of tensors restored.

#### `Sequential.train() -> Sequential`

Switch all stages to training mode.

Returns: This Sequential container.

#### `Sequential.eval() -> Sequential`

Switch all stages to evaluation mode.

Returns: This Sequential container.

#### `Sequential.zeroGrad() -> nil`

Zero gradients on all stages.

#### `Sequential.asModule() -> Module`

Wrap this Sequential container as a composable Module.

Returns: Module view.

### `func sequential(builder: (Sequential) -> nil) -> Sequential`

Declarative trailing-block Sequential model builder (idiomatic up DSL).

Parameters:

- `builder`: Trailing block receiving a Sequential container to populate.

Returns: Constructed Sequential model.

```up
import { Linear, geluModule, randn, sequential } from up.ml
func main() {
    net = sequential { s =>
        _ = s.add(Linear(4, 8).asModule()).add(geluModule()).add(Linear(8, 2).asModule())
    }
    y = net.forward(randn([2, 4]))
    print(y.shape[0], y.shape[1])
}
```

### `func reluModule() -> Module`

Construct a stateless ReLU Module stage for Sequential pipelines.

Returns: ReLU Module.

```up
import { reluModule } from up.ml

func main() {
    out = reluModule()
    print(out)
}
```

### `func geluModule() -> Module`

Construct a stateless GELU Module stage for Sequential pipelines.

Returns: GELU Module.

```up
import { geluModule } from up.ml

func main() {
    out = geluModule()
    print(out)
}
```

### `func siluModule() -> Module`

Construct a stateless SiLU Module stage for Sequential pipelines.

Returns: SiLU Module.

```up
import { siluModule } from up.ml

func main() {
    out = siluModule()
    print(out)
}
```

### `func tanhModule() -> Module`

Construct a stateless Tanh Module stage for Sequential pipelines.

Returns: Tanh Module.

```up
import { tanhModule } from up.ml

func main() {
    out = tanhModule()
    print(out)
}
```

### `func sigmoidModule() -> Module`

Construct a stateless Sigmoid Module stage for Sequential pipelines.

Returns: Sigmoid Module.

```up
import { sigmoidModule } from up.ml

func main() {
    out = sigmoidModule()
    print(out)
}
```

### `class Linear`

Affine projection layer y = xW + b supporting arbitrary leading batch dimensions [..., inFeatures] -> [..., outFeatures].

Parameters:

- `inFeatures` (`int`): Input feature width.
- `outFeatures` (`int`): Output feature width.
- `bias` (`bool`): Include trainable bias vector when true (default true).
- `seed` (`int`): Deterministic initialization seed (default 42).

```up
import { Linear, randn } from up.ml

func main() {
    fc = Linear(16, 8, true, 42)
    x = randn([4, 16], 1, 0.5, true)
    y = fc.forward(x)
    y.sum().backward()
    print("y numel:", y.numel(), "weight grad len:", len(fc.weight.grad))
}
```

#### `Linear.init(inFeatures: int, outFeatures: int, bias: bool = true, seed: int = 42)`

Construct a Kaiming-scaled Linear layer.

Parameters:

- `inFeatures` (`int`): Input feature width.
- `outFeatures` (`int`): Output feature width.
- `bias` (`bool`): Include trainable bias vector when true (default true).
- `seed` (`int`): Deterministic initialization seed (default 42).

#### `Linear.forward(x: Tensor) -> Tensor`

Apply affine projection to input Tensor [..., inFeatures].

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Projected Tensor [..., outFeatures].

#### `Linear.parameters() -> List<Tensor>`

Return trainable parameter list [weight] or [weight, bias].

Returns: List<Tensor>.

#### `Linear.namedParameters() -> List<NamedParam>`

Return named parameter entries.

Returns: List<NamedParam>.

#### `Linear.asModule() -> Module`

Wrap this Linear layer as a polymorphic Module.

Returns: Module view.

### `class LayerNorm`

LayerNorm over the last feature dimension [..., normalizedShape].

Parameters:

- `normalizedShape` (`int`): Feature dimension size.
- `eps` (`float`): Numerical stability epsilon (default 1e-5).

```up
import { LayerNorm, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = LayerNorm(4, 1e-5)
    res = obj.forward(x)
    print(res)
}
```

#### `LayerNorm.init(normalizedShape: int, eps: float = 1e-5)`

Construct a LayerNorm layer.

Parameters:

- `normalizedShape` (`int`): Feature dimension size.
- `eps` (`float`): Numerical stability epsilon (default 1e-5).

#### `LayerNorm.forward(x: Tensor) -> Tensor`

Normalize input Tensor x over its last axis.

Parameters:

- `x` (`Tensor`): Input Tensor [..., normalizedShape].

Returns: Normalized Tensor.

#### `LayerNorm.parameters() -> List<Tensor>`

Return trainable parameters [weight, bias].

Returns: List<Tensor>.

#### `LayerNorm.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `LayerNorm.asModule() -> Module`

Wrap this LayerNorm as a polymorphic Module.

Returns: Module view.

### `class RMSNorm`

RMSNorm over the last feature dimension [..., dim].

Parameters:

- `dim` (`int`): Feature dimension size.
- `eps` (`float`): Numerical stability epsilon (default 1e-5).

```up
import { RMSNorm, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = RMSNorm(8, 1e-5)
    res = obj.forward(x)
    print(res)
}
```

#### `RMSNorm.init(dim: int, eps: float = 1e-5)`

Construct an RMSNorm layer.

Parameters:

- `dim` (`int`): Feature dimension size.
- `eps` (`float`): Numerical stability epsilon (default 1e-5).

#### `RMSNorm.forward(x: Tensor) -> Tensor`

Apply RMSNorm to input Tensor x.

Parameters:

- `x` (`Tensor`): Input Tensor [..., dim].

Returns: Normalized Tensor.

#### `RMSNorm.parameters() -> List<Tensor>`

Return trainable parameters [weight].

Returns: List<Tensor>.

#### `RMSNorm.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `RMSNorm.asModule() -> Module`

Wrap this RMSNorm as a polymorphic Module.

Returns: Module view.

### `class GroupNorm`

GroupNorm normalizing across channel groups for [B, C, ...] feature maps with full autograd.

Parameters:

- `numGroups` (`int`): Number of channel groups dividing numChannels.
- `numChannels` (`int`): Total channel count C.
- `eps` (`float`): Stability epsilon (default 1e-5).

```up
import { GroupNorm, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = GroupNorm(32, 4, 1e-5)
    res = obj.forward(x)
    print(res)
}
```

#### `GroupNorm.init(numGroups: int, numChannels: int, eps: float = 1e-5)`

Construct a GroupNorm layer.

Parameters:

- `numGroups` (`int`): Number of channel groups dividing numChannels.
- `numChannels` (`int`): Total channel count C.
- `eps` (`float`): Stability epsilon (default 1e-5).

#### `GroupNorm.forward(x: Tensor) -> Tensor`

Apply GroupNorm to input Tensor x of shape [B, C, ...].

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Group-normalized Tensor matching x.shape.

#### `GroupNorm.parameters() -> List<Tensor>`

Return trainable parameters [weight, bias].

Returns: List<Tensor>.

#### `GroupNorm.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `GroupNorm.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class BatchNorm1d`

BatchNorm1d for 2D [B, C] or 3D [B, C, L] inputs with running statistics and full autograd.

Parameters:

- `numFeatures` (`int`): Channel/feature count C.
- `eps` (`float`): Stability epsilon (default 1e-5).
- `momentum` (`float`): Running stats EMA momentum (default 0.1).

```up
import { BatchNorm1d, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = BatchNorm1d(4, 1e-5, 0.1)
    res = obj.forward(x)
    print(res)
}
```

#### `BatchNorm1d.init(numFeatures: int, eps: float = 1e-5, momentum: float = 0.1)`

Construct a BatchNorm1d layer.

Parameters:

- `numFeatures` (`int`): Channel/feature count C.
- `eps` (`float`): Stability epsilon (default 1e-5).
- `momentum` (`float`): Running stats EMA momentum (default 0.1).

#### `BatchNorm1d.forward(x: Tensor) -> Tensor`

Normalize [B, C] or [B, C, L] activations across batch (and length) dimensions.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Normalized Tensor.

#### `BatchNorm1d.parameters() -> List<Tensor>`

Return trainable parameters [weight, bias].

Returns: List<Tensor>.

#### `BatchNorm1d.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `BatchNorm1d.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class BatchNorm2d`

BatchNorm2d normalizing 4D [B, C, H, W] spatial feature maps with running statistics and full autograd.

Parameters:

- `numFeatures` (`int`): Channel count C.
- `eps` (`float`): Stability epsilon (default 1e-5).
- `momentum` (`float`): Running stats EMA momentum (default 0.1).

```up
import { BatchNorm2d, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = BatchNorm2d(4, 1e-5, 0.1)
    res = obj.forward(x)
    print(res)
}
```

#### `BatchNorm2d.init(numFeatures: int, eps: float = 1e-5, momentum: float = 0.1)`

Construct a BatchNorm2d layer.

Parameters:

- `numFeatures` (`int`): Channel count C.
- `eps` (`float`): Stability epsilon (default 1e-5).
- `momentum` (`float`): Running stats EMA momentum (default 0.1).

#### `BatchNorm2d.forward(x: Tensor) -> Tensor`

Normalize 4D [B, C, H, W] input tensor per channel across B, H, W.

Parameters:

- `x` (`Tensor`): Input 4D Tensor [B, C, H, W].

Returns: Normalized 4D Tensor.

#### `BatchNorm2d.parameters() -> List<Tensor>`

Return trainable parameters.

Returns: List<Tensor>.

#### `BatchNorm2d.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `BatchNorm2d.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class Dropout`

Inverted Dropout Module respecting train() / eval() mode.

Parameters:

- `p` (`float`): Drop probability in [0, 1) (default 0.1).
- `seed` (`int`): Initial PRNG seed (default 42).

```up
import { Dropout, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = Dropout(0.1, 42)
    res = obj.forward(x)
    print(res)
}
```

#### `Dropout.init(p: float = 0.1, seed: int = 42)`

Construct a Dropout layer with drop probability p.

Parameters:

- `p` (`float`): Drop probability in [0, 1) (default 0.1).
- `seed` (`int`): Initial PRNG seed (default 42).

#### `Dropout.forward(x: Tensor) -> Tensor`

Apply dropout when in training mode or identity in eval mode.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Output Tensor.

#### `Dropout.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class Embedding`

Token Embedding lookup table with full autograd via Tensor.indexSelect.

Parameters:

- `numEmbeddings` (`int`): Vocabulary size.
- `embeddingDim` (`int`): Vector width.
- `seed` (`int`): Deterministic initialization seed (default 42).

```up
import { Embedding } from up.ml

func main() {
    obj = Embedding(8, 8, 42)
    res = obj.forwardIds([1, 2, 3, 4])
    print(res)
}
```

#### `Embedding.init(numEmbeddings: int, embeddingDim: int, seed: int = 42)`

Construct an Embedding lookup table of shape [numEmbeddings, embeddingDim].

Parameters:

- `numEmbeddings` (`int`): Vocabulary size.
- `embeddingDim` (`int`): Vector width.
- `seed` (`int`): Deterministic initialization seed (default 42).

#### `Embedding.forwardIds(indices: List<int>) -> Tensor`

Gather embedding vectors for a 1D integer token ID list -> [seqLen, embeddingDim].

Parameters:

- `indices` (`List<int>`): Token index list.

Returns: Gathered embedding Tensor with autograd into weight.

#### `Embedding.forward(x: Tensor) -> Tensor`

Gather embedding vectors for a Tensor of float-encoded integer indices (preserving shape + [embeddingDim]).

Parameters:

- `x` (`Tensor`): Index Tensor.

Returns: Gathered embedding Tensor.

#### `Embedding.parameters() -> List<Tensor>`

Return trainable parameters [weight].

Returns: List<Tensor>.

#### `Embedding.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `Embedding.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class Flatten`

Flatten layer collapsing dimensions [startDim, endDim] into a single axis.

Parameters:

- `startDim` (`int`): First dimension to flatten (default 1, preserving batch dim).
- `endDim` (`int`): Last dimension to flatten inclusive (default -1).

```up
import { Flatten, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = Flatten(1, -1)
    res = obj.forward(x)
    print(res)
}
```

#### `Flatten.init(startDim: int = 1, endDim: int = -1)`

Construct a Flatten layer.

Parameters:

- `startDim` (`int`): First dimension to flatten (default 1, preserving batch dim).
- `endDim` (`int`): Last dimension to flatten inclusive (default -1).

#### `Flatten.forward(x: Tensor) -> Tensor`

Flatten input Tensor x.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Flattened Tensor.

#### `Flatten.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class Residual`

Residual skip-connection wrapper computing y = x + inner(x) with full autograd.

Parameters:

- `inner` (`Module`): Sub-module whose output is added to the residual input.

```up
import { Residual, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = Residual(inner)
    res = obj.forward(x)
    print(res)
}
```

#### `Residual.init(inner: Module)`

Construct a Residual wrapper around any child Module.

Parameters:

- `inner` (`Module`): Sub-module whose output is added to the residual input.

#### `Residual.forward(x: Tensor) -> Tensor`

Compute residual connection x + inner.forward(x).

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Output Tensor.

#### `Residual.parameters() -> List<Tensor>`

Return trainable parameters of the wrapped module.

Returns: List<Tensor>.

#### `Residual.namedParameters() -> List<NamedParam>`

Return named parameters prefixed with "inner.".

Returns: List<NamedParam>.

#### `Residual.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

## Convolutions & Pooling {#nn-conv}

Source: `src/nn_conv.up`. Conv1d, Conv2d, ConvTranspose2d, MaxPool2d, AvgPool2d, and AdaptiveAvgPool2d with full N-D autograd.

```up
import { Conv2d, MaxPool2d, AdaptiveAvgPool2d, randn } from up.ml

func main() {
    conv = Conv2d(1, 8, 3, 1, 1, true, 42)
    pool = MaxPool2d(2, 2)
    gap = AdaptiveAvgPool2d(1, 1)
    x = randn([2, 1, 16, 16], 7, 0.5, true)
    y = gap.forward(pool.forward(conv.forward(x)))
    print("CNN feature numel:", y.numel())
}
```

### `class Conv1d`

1D convolution over [B, C_in, L] (or [C_in, L]) with full reverse-mode autograd.

Parameters:

- `inChannels` (`int`): Input channel count.
- `outChannels` (`int`): Output channel count.
- `kernelSize` (`int`): Kernel width K.
- `stride` (`int`): Convolution stride (default 1).
- `padding` (`int`): Zero-padding on each side (default 0).
- `bias` (`bool`): Include trainable bias when true (default true).
- `seed` (`int`): Deterministic init seed (default 42).

```up
import { Conv1d, randn } from up.ml

func main() {
    conv = Conv1d(8, 16, 3, 1, 1, true, 42)
    seq = randn([2, 8, 16], 5, 0.5, true)
    out = conv.forward(seq)
    print("Conv1d out numel:", out.numel())
}
```

#### `Conv1d.init(inChannels: int, outChannels: int, kernelSize: int, stride: int = 1, padding: int = 0, bias: bool = true, seed: int = 42)`

Construct a Conv1d layer with Kaiming-scaled weight [C_out, C_in, K].

Parameters:

- `inChannels` (`int`): Input channel count.
- `outChannels` (`int`): Output channel count.
- `kernelSize` (`int`): Kernel width K.
- `stride` (`int`): Convolution stride (default 1).
- `padding` (`int`): Zero-padding on each side (default 0).
- `bias` (`bool`): Include trainable bias when true (default true).
- `seed` (`int`): Deterministic init seed (default 42).

#### `Conv1d.forward(x: Tensor) -> Tensor`

Apply 1D convolution to [B, C_in, L] or [C_in, L] tensor.

Parameters:

- `x` (`Tensor`): Input feature tensor.

Returns: Convolved output tensor.

#### `Conv1d.parameters() -> List<Tensor>`

Return trainable parameters.

Returns: List<Tensor>.

#### `Conv1d.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `Conv1d.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class Conv2d`

2D convolution over 4D [B, C_in, H, W] (or 3D [C_in, H, W]) with full reverse-mode autograd.

Parameters:

- `inChannels` (`int`): Input channel count.
- `outChannels` (`int`): Output channel count.
- `kernelSize` (`int`): Square kernel height/width.
- `stride` (`int`): Spatial stride (default 1).
- `padding` (`int`): Symmetric zero-padding (default 0).
- `bias` (`bool`): Include trainable bias when true (default true).
- `seed` (`int`): Deterministic init seed (default 42).

```up
import { Conv2d, randn } from up.ml

func main() {
    conv = Conv2d(3, 8, 3, 1, 1, true, 42)
    img = randn([1, 3, 12, 12], 7, 0.5, true)
    feat = conv.forward(img)
    print("feature map numel:", feat.numel())
}
```

#### `Conv2d.init(inChannels: int, outChannels: int, kernelSize: int, stride: int = 1, padding: int = 0, bias: bool = true, seed: int = 42)`

Construct a Conv2d layer with Kaiming-scaled weight [C_out, C_in, KH, KW].

Parameters:

- `inChannels` (`int`): Input channel count.
- `outChannels` (`int`): Output channel count.
- `kernelSize` (`int`): Square kernel height/width.
- `stride` (`int`): Spatial stride (default 1).
- `padding` (`int`): Symmetric zero-padding (default 0).
- `bias` (`bool`): Include trainable bias when true (default true).
- `seed` (`int`): Deterministic init seed (default 42).

#### `Conv2d.forward(x: Tensor) -> Tensor`

Apply 2D convolution to [B, C_in, H, W] or [C_in, H, W] tensor.

Parameters:

- `x` (`Tensor`): Input spatial feature map.

Returns: Convolved output feature map.

#### `Conv2d.parameters() -> List<Tensor>`

Return trainable parameters.

Returns: List<Tensor>.

#### `Conv2d.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `Conv2d.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class ConvTranspose2d`

2D transposed convolution (deconvolution/upsampling) over [B, C_in, H, W] with full autograd.

Parameters:

- `inChannels` (`int`): Input channel count.
- `outChannels` (`int`): Output channel count.
- `kernelSize` (`int`): Square kernel size.
- `stride` (`int`): Upsampling stride (default 1).
- `padding` (`int`): Padding (default 0).
- `bias` (`bool`): Include trainable bias when true (default true).
- `seed` (`int`): Deterministic init seed (default 42).

```up
import { ConvTranspose2d, randn } from up.ml

func main() {
    deconv = ConvTranspose2d(8, 4, 4, 2, 1, true, 42)
    feat = randn([1, 8, 6, 6], 3, 0.5, true)
    out = deconv.forward(feat)
    print("upsampled numel:", out.numel())
}
```

#### `ConvTranspose2d.init(inChannels: int, outChannels: int, kernelSize: int, stride: int = 1, padding: int = 0, bias: bool = true, seed: int = 42)`

Construct a ConvTranspose2d layer with weight shape [C_in, C_out, KH, KW].

Parameters:

- `inChannels` (`int`): Input channel count.
- `outChannels` (`int`): Output channel count.
- `kernelSize` (`int`): Square kernel size.
- `stride` (`int`): Upsampling stride (default 1).
- `padding` (`int`): Padding (default 0).
- `bias` (`bool`): Include trainable bias when true (default true).
- `seed` (`int`): Deterministic init seed (default 42).

#### `ConvTranspose2d.forward(x: Tensor) -> Tensor`

Apply 2D transposed convolution to [B, C_in, H, W] input tensor.

Parameters:

- `x` (`Tensor`): Input feature map.

Returns: Upsampled output feature map.

#### `ConvTranspose2d.parameters() -> List<Tensor>`

Return trainable parameters.

Returns: List<Tensor>.

#### `ConvTranspose2d.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `ConvTranspose2d.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class MaxPool2d`

2D spatial MaxPool2d over [B, C, H, W] (or [C, H, W]) with full autograd.

Parameters:

- `kernelSize` (`int`): Pooling window size.
- `stride` (`int`): Pooling stride (0 defaults to kernelSize).

```up
import { MaxPool2d, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = MaxPool2d(3, 0)
    res = obj.forward(x)
    print(res)
}
```

#### `MaxPool2d.init(kernelSize: int, stride: int = 0)`

Construct a MaxPool2d layer.

Parameters:

- `kernelSize` (`int`): Pooling window size.
- `stride` (`int`): Pooling stride (0 defaults to kernelSize).

#### `MaxPool2d.forward(x: Tensor) -> Tensor`

Apply 2D max pooling.

Parameters:

- `x` (`Tensor`): Input feature map [B, C, H, W] or [C, H, W].

Returns: Downsampled feature map.

#### `MaxPool2d.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class AvgPool2d`

2D spatial AvgPool2d over [B, C, H, W] (or [C, H, W]) with full autograd.

Parameters:

- `kernelSize` (`int`): Pooling window size.
- `stride` (`int`): Pooling stride (0 defaults to kernelSize).

```up
import { AvgPool2d, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = AvgPool2d(3, 0)
    res = obj.forward(x)
    print(res)
}
```

#### `AvgPool2d.init(kernelSize: int, stride: int = 0)`

Construct an AvgPool2d layer.

Parameters:

- `kernelSize` (`int`): Pooling window size.
- `stride` (`int`): Pooling stride (0 defaults to kernelSize).

#### `AvgPool2d.forward(x: Tensor) -> Tensor`

Apply 2D average pooling.

Parameters:

- `x` (`Tensor`): Input feature map [B, C, H, W] or [C, H, W].

Returns: Downsampled feature map.

#### `AvgPool2d.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class AdaptiveAvgPool2d`

AdaptiveAvgPool2d pooling any spatial [B, C, H, W] input to exact output size [B, C, outH, outW] with full autograd.

Parameters:

- `outH` (`int`): Target output height.
- `outW` (`int`): Target output width.

```up
import { AdaptiveAvgPool2d, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = AdaptiveAvgPool2d(8, 8)
    res = obj.forward(x)
    print(res)
}
```

#### `AdaptiveAvgPool2d.init(outH: int, outW: int)`

Construct an AdaptiveAvgPool2d layer.

Parameters:

- `outH` (`int`): Target output height.
- `outW` (`int`): Target output width.

#### `AdaptiveAvgPool2d.forward(x: Tensor) -> Tensor`

Adaptively average-pool [B, C, H, W] to [B, C, outH, outW].

Parameters:

- `x` (`Tensor`): Input feature map.

Returns: Pooled feature map of spatial size [outH, outW].

#### `AdaptiveAvgPool2d.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

## Attention, Transformers & RNNs {#nn-transformer}

Source: `src/nn_transformer.up`. RoPE, ScaledDotProductAttention (standard + tiled FlashAttention path), MultiheadAttention, SwiGLU, TransformerEncoderLayer, TransformerDecoderLayer, LSTM, and GRU.

```up
import { TransformerEncoderLayer, randn } from up.ml

func main() {
    enc = TransformerEncoderLayer(32, 4, 64, 0.0, 42)
    x = randn([2, 8, 32], 11, 0.4, true)
    out = enc.forward(x)
    print("TransformerEncoderLayer numel:", out.numel())
}
```

### `class RoPE`

Rotary Positional Embedding (RoPE) applying frequency-scaled 2D pair rotations over [..., seqLen, headDim] with full autograd.

Parameters:

- `headDim` (`int`): Per-head dimension (even integer).
- `maxSeqLen` (`int`): Maximum precomputed sequence length (default 2048).
- `theta` (`float`): RoPE base frequency (default 10000.0).

```up
import { RoPE, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = RoPE(8, 2048, 10000.0)
    res = obj.forward(x, 0)
    print(res)
}
```

#### `RoPE.init(headDim: int, maxSeqLen: int = 2048, theta: float = 10000.0)`

Construct a RoPE frequency table for headDim up to maxSeqLen.

Parameters:

- `headDim` (`int`): Per-head dimension (even integer).
- `maxSeqLen` (`int`): Maximum precomputed sequence length (default 2048).
- `theta` (`float`): RoPE base frequency (default 10000.0).

#### `RoPE.forward(x: Tensor, offset: int = 0) -> Tensor`

Apply rotary positional embeddings to a [..., seqLen, headDim] Tensor starting at position offset.

Parameters:

- `x` (`Tensor`): Input query or key Tensor [..., seqLen, headDim].
- `offset` (`int`): Starting sequence position offset (default 0).

Returns: Rotated Tensor matching x.shape with full autograd.

### `class ScaledDotProductAttention`

Scaled Dot-Product Attention supporting full autograd, causal masking, and tiled FlashAttention-style online-softmax inference.

Parameters:

- `causal` (`bool`): Apply causal lower-triangular mask when true (default false).
- `blockSize` (`int`): Tile size for memory-efficient FlashAttention-style path (default 16).
- `dropoutP` (`float`): Attention weight dropout probability (default 0.0).

```up
import { ScaledDotProductAttention, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = ScaledDotProductAttention(false, 16, 0.0)
    res = obj.forward(x, x, x)
    print(res)
}
```

#### `ScaledDotProductAttention.init(causal: bool = false, blockSize: int = 16, dropoutP: float = 0.0)`

Construct a ScaledDotProductAttention operator.

Parameters:

- `causal` (`bool`): Apply causal lower-triangular mask when true (default false).
- `blockSize` (`int`): Tile size for memory-efficient FlashAttention-style path (default 16).
- `dropoutP` (`float`): Attention weight dropout probability (default 0.0).

#### `ScaledDotProductAttention.forward(q: Tensor, k: Tensor, v: Tensor) -> Tensor`

Standard differentiable scaled dot-product attention softmax(QK^T / sqrt(d) + mask) V for [..., Tq, D] / [..., Tk, D].

Parameters:

- `q` (`Tensor`): Query Tensor [..., Tq, D].
- `k` (`Tensor`): Key Tensor [..., Tk, D].
- `v` (`Tensor`): Value Tensor [..., Tk, D].

Returns: Context Tensor [..., Tq, D] with full autograd.

#### `ScaledDotProductAttention.forwardFlashTiled(q: Tensor, k: Tensor, v: Tensor) -> Tensor`

Memory-efficient tiled FlashAttention-style online-softmax path avoiding O(T^2) score matrix allocation for [T, D] Q/K/V.

Parameters:

- `q` (`Tensor`): Query Tensor [Tq, D].
- `k` (`Tensor`): Key Tensor [Tk, D].
- `v` (`Tensor`): Value Tensor [Tk, D].

Returns: Context Tensor [Tq, D] matching standard attention numerically to machine precision.

### `class MultiheadAttention`

MultiheadAttention layer supporting 2D [T, D] and 3D [B, T, D] inputs with full autograd.

Parameters:

- `embedDim` (`int`): Total model embedding dimension D.
- `numHeads` (`int`): Number of attention heads dividing D.
- `dropout` (`float`): Attention dropout probability (default 0.0).
- `causal` (`bool`): Enable causal masking when true (default false).
- `seed` (`int`): Deterministic initialization seed (default 42).

```up
import { MultiheadAttention, randn } from up.ml

func main() {
    mha = MultiheadAttention(32, 4, 0.0, true, 42)
    x = randn([2, 8, 32], 1, 0.4, true)
    out = mha.forward(x)
    print("MHA out numel:", out.numel())
}
```

#### `MultiheadAttention.init(embedDim: int, numHeads: int, dropout: float = 0.0, causal: bool = false, seed: int = 42)`

Construct a MultiheadAttention layer.

Parameters:

- `embedDim` (`int`): Total model embedding dimension D.
- `numHeads` (`int`): Number of attention heads dividing D.
- `dropout` (`float`): Attention dropout probability (default 0.0).
- `causal` (`bool`): Enable causal masking when true (default false).
- `seed` (`int`): Deterministic initialization seed (default 42).

#### `MultiheadAttention.forwardQkv(query: Tensor, key: Tensor, value: Tensor) -> Tensor`

Compute multi-head cross/self attention over query, key, value tensors [B, T, D] or [T, D].

Parameters:

- `query` (`Tensor`): Query tensor.
- `key` (`Tensor`): Key tensor.
- `value` (`Tensor`): Value tensor.

Returns: Attended output tensor matching query.shape.

#### `MultiheadAttention.forward(x: Tensor) -> Tensor`

Compute self-attention forward(x, x, x).

Parameters:

- `x` (`Tensor`): Input sequence tensor [B, T, D] or [T, D].

Returns: Self-attended output tensor.

#### `MultiheadAttention.parameters() -> List<Tensor>`

Collect all trainable projection parameters.

Returns: List<Tensor>.

#### `MultiheadAttention.namedParameters() -> List<NamedParam>`

Collect all named parameters.

Returns: List<NamedParam>.

#### `MultiheadAttention.asModule() -> Module`

Wrap self-attention as a polymorphic Module.

Returns: Module view.

### `class SwiGLU`

Modern LLM gated FFN block: SwiGLU(x) = (SiLU(x W_gate) * (x W_up)) W_down with full autograd.

Parameters:

- `inDim` (`int`): Input and output model dimension.
- `hiddenDim` (`int`): Intermediate gated dimension.
- `seed` (`int`): Deterministic init seed (default 42).

```up
import { SwiGLU, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = SwiGLU(8, 8, 42)
    res = obj.forward(x)
    print(res)
}
```

#### `SwiGLU.init(inDim: int, hiddenDim: int, seed: int = 42)`

Construct a SwiGLU gated FFN block.

Parameters:

- `inDim` (`int`): Input and output model dimension.
- `hiddenDim` (`int`): Intermediate gated dimension.
- `seed` (`int`): Deterministic init seed (default 42).

#### `SwiGLU.forward(x: Tensor) -> Tensor`

Run SwiGLU forward pass on [..., inDim] tensor.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Output Tensor [..., inDim].

#### `SwiGLU.parameters() -> List<Tensor>`

Return trainable parameters.

Returns: List<Tensor>.

#### `SwiGLU.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `SwiGLU.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class TransformerEncoderLayer`

Pre-Norm TransformerEncoderLayer (LayerNorm -> MultiheadAttention -> Residual -> LayerNorm -> FFN -> Residual).

Parameters:

- `dModel` (`int`): Model dimension.
- `nHead` (`int`): Number of attention heads.
- `dimFeedforward` (`int`): Hidden FFN width.
- `dropout` (`float`): Dropout rate (default 0.0).
- `seed` (`int`): Deterministic init seed (default 42).

```up
import { TransformerEncoderLayer, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = TransformerEncoderLayer(4, 4, 8, 0.0, 42)
    res = obj.forward(x)
    print(res)
}
```

#### `TransformerEncoderLayer.init(dModel: int, nHead: int, dimFeedforward: int, dropout: float = 0.0, seed: int = 42)`

Construct a TransformerEncoderLayer.

Parameters:

- `dModel` (`int`): Model dimension.
- `nHead` (`int`): Number of attention heads.
- `dimFeedforward` (`int`): Hidden FFN width.
- `dropout` (`float`): Dropout rate (default 0.0).
- `seed` (`int`): Deterministic init seed (default 42).

#### `TransformerEncoderLayer.forward(x: Tensor) -> Tensor`

Run encoder block forward pass on [B, T, dModel] or [T, dModel].

Parameters:

- `x` (`Tensor`): Input sequence Tensor.

Returns: Encoded sequence Tensor.

#### `TransformerEncoderLayer.parameters() -> List<Tensor>`

Collect all trainable parameters.

Returns: List<Tensor>.

#### `TransformerEncoderLayer.namedParameters() -> List<NamedParam>`

Collect all named parameters.

Returns: List<NamedParam>.

#### `TransformerEncoderLayer.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class TransformerDecoderLayer`

Pre-Norm TransformerDecoderLayer with causal self-attention, optional cross-attention, and FFN.

Parameters:

- `dModel` (`int`): Model dimension.
- `nHead` (`int`): Number of attention heads.
- `dimFeedforward` (`int`): FFN hidden width.
- `dropout` (`float`): Dropout rate (default 0.0).
- `seed` (`int`): Deterministic init seed (default 42).

```up
import { TransformerDecoderLayer, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = TransformerDecoderLayer(4, 4, 8, 0.0, 42)
    res = obj.forwardWithMemory(x, x)
    print(res)
}
```

#### `TransformerDecoderLayer.init(dModel: int, nHead: int, dimFeedforward: int, dropout: float = 0.0, seed: int = 42)`

Construct a TransformerDecoderLayer.

Parameters:

- `dModel` (`int`): Model dimension.
- `nHead` (`int`): Number of attention heads.
- `dimFeedforward` (`int`): FFN hidden width.
- `dropout` (`float`): Dropout rate (default 0.0).
- `seed` (`int`): Deterministic init seed (default 42).

#### `TransformerDecoderLayer.forwardWithMemory(tgt: Tensor, memory: Tensor) -> Tensor`

Run decoder layer with target sequence tgt and encoder memory tensor.

Parameters:

- `tgt` (`Tensor`): Target decoder sequence [B, T_tgt, dModel] or [T_tgt, dModel].
- `memory` (`Tensor`): Encoder memory sequence [B, T_src, dModel] or [T_src, dModel].

Returns: Decoded sequence Tensor.

#### `TransformerDecoderLayer.forward(x: Tensor) -> Tensor`

Run decoder-only causal forward pass (memory = tgt).

Parameters:

- `x` (`Tensor`): Sequence Tensor.

Returns: Output Tensor.

#### `TransformerDecoderLayer.parameters() -> List<Tensor>`

Collect all trainable parameters.

Returns: List<Tensor>.

#### `TransformerDecoderLayer.namedParameters() -> List<NamedParam>`

Collect all named parameters.

Returns: List<NamedParam>.

#### `TransformerDecoderLayer.asModule() -> Module`

Wrap decoder-only causal block as a polymorphic Module.

Returns: Module view.

### `class LSTM`

Long Short-Term Memory (LSTM) sequence module over [B, T, inputSize] with full BPTT autograd.

Parameters:

- `inputSize` (`int`): Per-step input dimension.
- `hiddenSize` (`int`): Hidden and cell state width.
- `seed` (`int`): Deterministic init seed (default 42).

```up
import { LSTM, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = LSTM(8, 8, 42)
    res = obj.forward(x)
    print(res)
}
```

#### `LSTM.init(inputSize: int, hiddenSize: int, seed: int = 42)`

Construct an LSTM layer with combined 4-gate input and hidden projections.

Parameters:

- `inputSize` (`int`): Per-step input dimension.
- `hiddenSize` (`int`): Hidden and cell state width.
- `seed` (`int`): Deterministic init seed (default 42).

#### `LSTM.forward(x: Tensor) -> Tensor`

Unroll LSTM across sequence axis 1 of [B, T, inputSize] (or [T, inputSize]), returning hidden sequence [B, T, hiddenSize].

Parameters:

- `x` (`Tensor`): Input sequence Tensor.

Returns: Output hidden states Tensor.

#### `LSTM.parameters() -> List<Tensor>`

Return trainable parameters.

Returns: List<Tensor>.

#### `LSTM.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `LSTM.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

### `class GRU`

Gated Recurrent Unit (GRU) sequence module over [B, T, inputSize] with full BPTT autograd.

Parameters:

- `inputSize` (`int`): Per-step input dimension.
- `hiddenSize` (`int`): Hidden state width.
- `seed` (`int`): Deterministic init seed (default 42).

```up
import { GRU, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = GRU(8, 8, 42)
    res = obj.forward(x)
    print(res)
}
```

#### `GRU.init(inputSize: int, hiddenSize: int, seed: int = 42)`

Construct a GRU layer with combined 3-gate projections.

Parameters:

- `inputSize` (`int`): Per-step input dimension.
- `hiddenSize` (`int`): Hidden state width.
- `seed` (`int`): Deterministic init seed (default 42).

#### `GRU.forward(x: Tensor) -> Tensor`

Unroll GRU across sequence axis 1 of [B, T, inputSize] (or [T, inputSize]).

Parameters:

- `x` (`Tensor`): Input sequence Tensor.

Returns: Output hidden states Tensor.

#### `GRU.parameters() -> List<Tensor>`

Return trainable parameters.

Returns: List<Tensor>.

#### `GRU.namedParameters() -> List<NamedParam>`

Return named parameters.

Returns: List<NamedParam>.

#### `GRU.asModule() -> Module`

Wrap as a polymorphic Module.

Returns: Module view.

## Loss Functions {#losses-v2}

Source: `src/losses_v2.up`. CrossEntropyLoss (label smoothing + ignoreIndex), BCEWithLogitsLoss, MSELoss, L1Loss, SmoothL1Loss, HuberLoss, KLDivLoss, FocalLoss, CTCLoss, CosineEmbeddingLoss, and InfoNCELoss.

```up
import { randn, CrossEntropyLoss, FocalLoss } from up.ml

func main() {
    logits = randn([4, 5], 12, 0.5, true)
    targets = [0, 2, 4, 1]
    ce = CrossEntropyLoss(0.05)
    focal = FocalLoss(2.0, 0.25)
    print("CE:", ce.forward(logits, targets).item(), "Focal:", focal.forward(logits, targets).item())
}
```

### `class CrossEntropyLoss`

Cross-Entropy Loss supporting label smoothing and ignoreIndex masking with full dynamic autograd.

Parameters:

- `labelSmoothing` (`float`): Label smoothing factor in [0, 1) (default 0.0).
- `ignoreIndex` (`int`): Target class value excluded from loss and gradient (default -100).

```up
import { CrossEntropyLoss, randn } from up.ml

func main() {
    criterion = CrossEntropyLoss(0.1)
    logits = randn([4, 10], 7, 0.5, true)
    loss = criterion.forward(logits, [3, 0, 9, 2])
    loss.backward()
    print("CE loss:", loss.item())
}
```

#### `CrossEntropyLoss.init(labelSmoothing: float = 0.0, ignoreIndex: int = -100)`

Construct a CrossEntropyLoss criterion.

Parameters:

- `labelSmoothing` (`float`): Label smoothing factor in [0, 1) (default 0.0).
- `ignoreIndex` (`int`): Target class value excluded from loss and gradient (default -100).

#### `CrossEntropyLoss.forward(logits: Tensor, targets: List<int>) -> Tensor`

Compute scalar mean cross-entropy loss from 2D logits [N, C] and integer class targets [N].

Parameters:

- `logits` (`Tensor`): Unnormalized logit Tensor [N, C].
- `targets` (`List<int>`): Ground-truth class indices of length N.

Returns: Scalar [1] loss Tensor.

### `class BCEWithLogitsLoss`

Numerically stable Binary Cross-Entropy with Logits Loss.

```up
import { BCEWithLogitsLoss, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = BCEWithLogitsLoss()
    res = obj.forward(x, x)
    print(res)
}
```

#### `BCEWithLogitsLoss.init()`

Construct a BCEWithLogitsLoss criterion.

#### `BCEWithLogitsLoss.forward(logits: Tensor, targets: Tensor) -> Tensor`

Compute mean binary cross-entropy loss between unnormalized logits and targets in [0, 1].

Parameters:

- `logits` (`Tensor`): Unnormalized logit predictions.
- `targets` (`Tensor`): Binary targets matching logits.size.

Returns: Scalar [1] BCE loss Tensor.

### `class MSELoss`

Mean Squared Error loss criterion.

```up
import { MSELoss, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = MSELoss()
    res = obj.forward(x, x)
    print(res)
}
```

#### `MSELoss.init()`

Construct an MSELoss criterion.

#### `MSELoss.forward(pred: Tensor, target: Tensor) -> Tensor`

Compute mean squared error between pred and target.

Parameters:

- `pred` (`Tensor`): Predicted Tensor.
- `target` (`Tensor`): Ground-truth Tensor.

Returns: Scalar [1] MSE loss Tensor.

### `class L1Loss`

Mean Absolute Error (L1) loss criterion.

```up
import { L1Loss, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = L1Loss()
    res = obj.forward(x, x)
    print(res)
}
```

#### `L1Loss.init()`

Construct an L1Loss criterion.

#### `L1Loss.forward(pred: Tensor, target: Tensor) -> Tensor`

Compute mean absolute error between pred and target.

Parameters:

- `pred` (`Tensor`): Predicted Tensor.
- `target` (`Tensor`): Ground-truth Tensor.

Returns: Scalar [1] L1 loss Tensor.

### `class SmoothL1Loss`

Smooth L1 loss transitioning from quadratic below beta to linear above beta.

Parameters:

- `beta` (`float`): Quadratic-to-linear threshold (default 1.0).

```up
import { SmoothL1Loss, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = SmoothL1Loss(1.0)
    res = obj.forward(x, x)
    print(res)
}
```

#### `SmoothL1Loss.init(beta: float = 1.0)`

Construct a SmoothL1Loss criterion.

Parameters:

- `beta` (`float`): Quadratic-to-linear threshold (default 1.0).

#### `SmoothL1Loss.forward(pred: Tensor, target: Tensor) -> Tensor`

Compute mean Smooth L1 loss between pred and target.

Parameters:

- `pred` (`Tensor`): Predicted Tensor.
- `target` (`Tensor`): Ground-truth Tensor.

Returns: Scalar [1] Smooth L1 loss Tensor.

### `class HuberLoss`

Huber loss criterion, scaling Smooth L1 by delta.

Parameters:

- `delta` (`float`): Transition threshold (default 1.0).

```up
import { HuberLoss, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = HuberLoss(1.0)
    res = obj.forward(x, x)
    print(res)
}
```

#### `HuberLoss.init(delta: float = 1.0)`

Construct a HuberLoss criterion.

Parameters:

- `delta` (`float`): Transition threshold (default 1.0).

#### `HuberLoss.forward(pred: Tensor, target: Tensor) -> Tensor`

Compute mean Huber loss between pred and target.

Parameters:

- `pred` (`Tensor`): Predicted Tensor.
- `target` (`Tensor`): Ground-truth Tensor.

Returns: Scalar [1] Huber loss Tensor.

### `class KLDivLoss`

Kullback-Leibler Divergence loss KL(targetProbs || exp(logProbs)) (batch mean reduction).

```up
import { KLDivLoss, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = KLDivLoss()
    res = obj.forward(bias, bias)
    print(res)
}
```

#### `KLDivLoss.init()`

Construct a KLDivLoss criterion.

#### `KLDivLoss.forward(logProbs: Tensor, targetProbs: Tensor) -> Tensor`

Compute batch-mean KL divergence between predicted logProbs and target probabilities.

Parameters:

- `logProbs` (`Tensor`): Predicted log-probabilities [batch, classes].
- `targetProbs` (`Tensor`): Target probability distribution [batch, classes].

Returns: Scalar [1] KL divergence loss Tensor.

### `class CosineEmbeddingLoss`

Cosine Embedding Loss measuring cosine similarity alignment for pairs with labels y in {+1, -1}.

Parameters:

- `margin` (`float`): Margin for dissimilar (y = -1) pairs (default 0.0).

```up
import { CosineEmbeddingLoss, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = CosineEmbeddingLoss(0.0)
    res = obj.forward(x, x, [1, 2, 3, 4])
    print(res)
}
```

#### `CosineEmbeddingLoss.init(margin: float = 0.0)`

Construct a CosineEmbeddingLoss criterion.

Parameters:

- `margin` (`float`): Margin for dissimilar (y = -1) pairs (default 0.0).

#### `CosineEmbeddingLoss.forward(x1: Tensor, x2: Tensor, y: List<int>) -> Tensor`

Compute mean cosine embedding loss over 2D embedding batches x1, x2 [B, D] and labels y (+1 or -1).

Parameters:

- `x1` (`Tensor`): First embedding batch [B, D].
- `x2` (`Tensor`): Second embedding batch [B, D].
- `y` (`List<int>`): Similarity target list (+1 for similar, -1 for dissimilar).

Returns: Scalar [1] loss Tensor with full autograd.

### `class InfoNCELoss`

InfoNCE / CLIP-style contrastive loss over paired embedding batches queries [B, D] and keys [B, D] with temperature scaling.

Parameters:

- `temperature` (`float`): Softmax temperature tau > 0 (default 0.07).

```up
import { InfoNCELoss, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = InfoNCELoss(0.07)
    res = obj.forward(x, x)
    print(res)
}
```

#### `InfoNCELoss.init(temperature: float = 0.07)`

Construct an InfoNCELoss criterion.

Parameters:

- `temperature` (`float`): Softmax temperature tau > 0 (default 0.07).

#### `InfoNCELoss.forward(queries: Tensor, keys: Tensor) -> Tensor`

Compute symmetric InfoNCE contrastive loss treating diagonal pairs (i, i) as positives and off-diagonals as negatives.

Parameters:

- `queries` (`Tensor`): Query embeddings [B, D].
- `keys` (`Tensor`): Key embeddings [B, D].

Returns: Scalar [1] InfoNCE loss Tensor with full autograd.

### `class FocalLoss`

Multi-class Focal Loss down-weighting easy examples via -(alpha * (1 - pt)^gamma * log(pt)) with full analytic autograd.

Parameters:

- `alpha` (`float`): Class balancing multiplier (default 1.0).
- `gamma` (`float`): Focusing parameter >= 0.0 (default 2.0; gamma=0 reduces to CrossEntropyLoss).

```up
import { FocalLoss, randn } from up.ml

func main() {
    criterion = FocalLoss(2.0, 0.25)
    logits = randn([4, 5], 11, 0.5, true)
    loss = criterion.forward(logits, [0, 1, 4, 2])
    loss.backward()
    print("Focal loss:", loss.item())
}
```

#### `FocalLoss.init(alpha: float = 1.0, gamma: float = 2.0)`

Construct a FocalLoss criterion.

Parameters:

- `alpha` (`float`): Class balancing multiplier (default 1.0).
- `gamma` (`float`): Focusing parameter >= 0.0 (default 2.0; gamma=0 reduces to CrossEntropyLoss).

#### `FocalLoss.forward(logits: Tensor, targets: List<int>) -> Tensor`

Compute scalar mean Focal Loss from 2D logits [N, C] and integer class targets [N].

Parameters:

- `logits` (`Tensor`): Unnormalized logit Tensor [N, C].
- `targets` (`List<int>`): Ground-truth class indices of length N.

Returns: Scalar [1] Focal Loss Tensor.

### `func mlCtcLogAdd(a: float, b: float) -> float`

Numerically stable log-add-exp helper for CTC forward-backward dynamic programming.

Parameters:

- `a` (`float`): First log-probability.
- `b` (`float`): Second log-probability.

Returns: log(exp(a) + exp(b)) without overflow or NaN.

```up
import { mlCtcLogAdd } from up.ml

func main() {
    out = mlCtcLogAdd(0.5, 0.5)
    print(out)
}
```

### `class CTCLoss`

Connectionist Temporal Classification (CTC) loss over log-probabilities [T, B, C] (or [T, C]) with exact log-space alpha-beta autograd.

Parameters:

- `blank` (`int`): Index of the blank token class (default 0).
- `zeroInfinity` (`bool`): Clamp infinite/unreachable losses and gradients to 0 when true (default true).

```up
import { CTCLoss, randn } from up.ml

func main() {
    ctc = CTCLoss(0)
    logProbs = randn([6, 1, 5], 4, 0.5, true).logSoftmax(-1)
    loss = ctc.forward(logProbs, [[1, 2, 3]])
    loss.backward()
    print("CTC loss:", loss.item())
}
```

#### `CTCLoss.init(blank: int = 0, zeroInfinity: bool = true)`

Construct a CTCLoss criterion.

Parameters:

- `blank` (`int`): Index of the blank token class (default 0).
- `zeroInfinity` (`bool`): Clamp infinite/unreachable losses and gradients to 0 when true (default true).

#### `CTCLoss.forward(logProbs: Tensor, targetsList: List<List<int>>) -> Tensor`

Compute mean CTC negative log-likelihood over [T, B, C] (or [T, C]) log-probabilities and per-batch target sequences.

Parameters:

- `logProbs` (`Tensor`): Log-probability Tensor of shape [T, B, C] or [T, C].
- `targetsList` (`List<List<int>>`): List of target integer sequences (one per batch item).

Returns: Scalar [1] CTC loss Tensor with full exact reverse-mode autograd.

## Data Pipeline & Distributed Sampling {#dataloader}

Source: `src/dataloader.up`. PyTorch-style Dataset, IterableDataset, DistributedSampler, custom collateFn, and multi-worker upflow BatchDataLoader.

```up
import { randn, datasetFromTensors, BatchDataLoader } from up.ml

func main() {
    ds = datasetFromTensors(randn([32, 8], 1), randn([32, 1], 2))
    loader = BatchDataLoader(ds, 8, true, false, 1, 42)
    loader.prepareEpoch()
    print("epoch batches:", loader.numBatches())
}
```

### `class DataSample`

Single indexed training sample pairing feature and target Tensors.

Parameters:

- `features` (`Tensor`): Per-sample feature Tensor.
- `target` (`Tensor`): Per-sample target Tensor.
- `index` (`int`): Original dataset index (-1 for streaming samples).

```up
import { DataSample, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = DataSample(x, x, -1)
    print(obj)
}
```

#### `DataSample.init(features: Tensor, target: Tensor, index: int = -1)`

Construct a DataSample.

Parameters:

- `features` (`Tensor`): Per-sample feature Tensor.
- `target` (`Tensor`): Per-sample target Tensor.
- `index` (`int`): Original dataset index (-1 for streaming samples).

### `class DataBatch`

Collated mini-batch emitted by a BatchDataLoader.

Parameters:

- `features` (`Tensor`): Batched feature Tensor [B, ...].
- `targets` (`Tensor`): Batched target Tensor [B, ...].
- `indices` (`List<int>`): Sample indices included in this batch.

```up
import { DataBatch, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = DataBatch(x, x, [1, 2, 3, 4])
    res = obj.batchSize()
    print(res)
}
```

#### `DataBatch.init(features: Tensor, targets: Tensor, indices: List<int>)`

Construct a DataBatch.

Parameters:

- `features` (`Tensor`): Batched feature Tensor [B, ...].
- `targets` (`Tensor`): Batched target Tensor [B, ...].
- `indices` (`List<int>`): Sample indices included in this batch.

#### `DataBatch.batchSize() -> int`

Return the number of samples in this batch.

Returns: Batch size B.

### `class Dataset`

Map-style Dataset abstraction supporting indexed random access, tensor-backed storage, and subset views.

Parameters:

- `numItems`: Total number of addressable samples.
- `getter`: Function returning the DataSample at index i in [0, numItems).

```up
import { Dataset } from up.ml

func main() {
    obj = Dataset()
    res = obj.length()
    print(res)
}
```

#### `Dataset.init(numItems: int, getter: (int) -> DataSample)`

Construct a map-style Dataset from item count and random-access getter closure.

Parameters:

- `numItems`: Total number of addressable samples.
- `getter`: Function returning the DataSample at index i in [0, numItems).

#### `Dataset.length() -> int`

Return total number of samples in this Dataset.

Returns: Sample count.

#### `Dataset.getItem(idx: int) -> DataSample`

Retrieve the sample at index idx.

Parameters:

- `idx` (`int`): Zero-based sample index in [0, length()).

Returns: DataSample at idx.

#### `Dataset.subset(indices: List<int>) -> Dataset`

Create a Subset Dataset referencing only the specified sample indices.

Parameters:

- `indices` (`List<int>`): List of indices into this Dataset.

Returns: New Dataset view over indices.

### `func datasetFromTensors(x: Tensor, y: Tensor) -> Dataset`

Construct a map-style Dataset slicing rows along axis 0 of paired feature and target Tensors.

Parameters:

- `x` (`Tensor`): Feature Tensor of shape [N, ...].
- `y` (`Tensor`): Target Tensor of shape [N, ...].

Returns: Tensor-backed Dataset of length N.

```up
import { datasetFromTensors, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = datasetFromTensors(x, x)
    print(out)
}
```

### `class IterableDataset`

Streaming IterableDataset generating samples lazily per shard/epoch (e.g. large corpora or online generators).

Parameters:

- `streamFn`: Generator producing samples for a given (workerId, numWorkers) shard.

```up
import { IterableDataset } from up.ml

func main() {
    obj = IterableDataset()
    res = obj.collectShard(0, 1)
    print(res)
}
```

#### `IterableDataset.init(streamFn: (int, int) -> List<DataSample>)`

Construct an IterableDataset backed by a shard-aware generator closure (workerId, numWorkers) -> List<DataSample>.

Parameters:

- `streamFn`: Generator producing samples for a given (workerId, numWorkers) shard.

#### `IterableDataset.collectShard(workerId: int = 0, numWorkers: int = 1) -> List<DataSample>`

Materialize all samples emitted for shard (workerId, numWorkers).

Parameters:

- `workerId` (`int`): Zero-based worker or rank ID (default 0).
- `numWorkers` (`int`): Total number of parallel workers/shards (default 1).

Returns: Streamed List<DataSample>.

### `class DistributedSampler`

DistributedSampler partitioning dataset indices cleanly across DDP ranks with deterministic epoch shuffling.

Parameters:

- `numSamples` (`int`): Total dataset length.
- `worldSize` (`int`): Total number of distributed ranks (>= 1).
- `rank` (`int`): Zero-based rank index in [0, worldSize).
- `shuffle` (`bool`): Deterministically shuffle before partitioning each epoch (default true).
- `dropLast` (`bool`): Drop tail samples instead of padding to an even multiple of worldSize (default false).
- `seed` (`int`): Base deterministic PRNG seed (default 42).

```up
import { DistributedSampler } from up.ml

func main() {
    obj = DistributedSampler(4, 4, 4, true, false, 42)
    obj.setEpoch(10)
}
```

#### `DistributedSampler.init(numSamples: int, worldSize: int, rank: int, shuffle: bool = true, dropLast: bool = false, seed: int = 42)`

Construct a DistributedSampler for a dataset of size numSamples across worldSize ranks.

Parameters:

- `numSamples` (`int`): Total dataset length.
- `worldSize` (`int`): Total number of distributed ranks (>= 1).
- `rank` (`int`): Zero-based rank index in [0, worldSize).
- `shuffle` (`bool`): Deterministically shuffle before partitioning each epoch (default true).
- `dropLast` (`bool`): Drop tail samples instead of padding to an even multiple of worldSize (default false).
- `seed` (`int`): Base deterministic PRNG seed (default 42).

#### `DistributedSampler.setEpoch(epoch: int) -> nil`

Set the current epoch number so every rank produces the exact same deterministic permutation before striding.

Parameters:

- `epoch` (`int`): Non-negative epoch counter.

#### `DistributedSampler.indices() -> List<int>`

Compute the ordered list of dataset indices assigned to this rank for the current epoch.

Returns: Per-rank sample index list.

### `func defaultCollate(samples: List<DataSample>) -> DataBatch`

Default collate function stacking a list of DataSamples along batch axis 0.

Parameters:

- `samples` (`List<DataSample>`): Non-empty list of DataSample items with uniform feature and target shapes.

Returns: Collated DataBatch.

```up
import { defaultCollate } from up.ml

func main() {
    out = defaultCollate([])
    print(out)
}
```

### `func mlLoaderStageWorker(pSrcX: Ptr, pSrcY: Ptr, pIdx: Ptr, pDstX: Ptr, pDstY: Ptr, startIdx: int, count: int, featDim: int, targetDim: int) -> int`

Sendable upflow worker copying a mini-batch of sample rows into contiguous staging buffers concurrently.

Parameters:

- `pSrcX` (`Ptr`): Sendable pointer to packed feature rows.
- `pSrcY` (`Ptr`): Sendable pointer to packed target rows.
- `pIdx` (`Ptr`): Sendable pointer to shuffled sample indices (as float64).
- `pDstX` (`Ptr`): Sendable destination pointer for this batch's features.
- `pDstY` (`Ptr`): Sendable destination pointer for this batch's targets.
- `startIdx` (`int`): Starting offset into pIdx.
- `count` (`int`): Number of samples in this batch.
- `featDim` (`int`): Flattened feature width per sample.
- `targetDim` (`int`): Flattened target width per sample.

Returns: Number of samples staged by this worker.

```up
import { mlLoaderStageWorker } from up.ml

func main() {
    out = mlLoaderStageWorker(bufPtr, bufPtr, bufPtr, bufPtr, bufPtr, 4, 4, 8, 8)
    print(out)
}
```

### `class BatchDataLoader`

Full-featured PyTorch-style DataLoader supporting Dataset/IterableDataset, seeded shuffle, dropLast, custom collateFn, DistributedSampler, and upflow multi-worker prefetching.

Parameters:

- `dataset`: Source map-style Dataset.
- `batchSize`: Mini-batch size (>= 1).
- `shuffle`: Enable deterministic seeded epoch shuffling (default false).
- `dropLast`: Drop trailing partial batch smaller than batchSize when true (default false).
- `numWorkers`: Number of concurrent upflow prefetch batches in flight (default 1).
- `seed`: Deterministic shuffle PRNG seed (default 42).
- `collateFn`: Custom sample collation function (defaults to defaultCollate).

```up
import { randn, datasetFromTensors, BatchDataLoader } from up.ml

func main() {
    ds = datasetFromTensors(randn([40, 12], 1), randn([40, 2], 2))
    loader = BatchDataLoader(ds, 8, true, true, 1, 42)
    loader.prepareEpoch()
    print("batches:", loader.numBatches(), "hasNext:", loader.hasNext())
}
```

#### `BatchDataLoader.init(dataset: Dataset, batchSize: int = 32, shuffle: bool = false, dropLast: bool = false, numWorkers: int = 1, seed: int = 42, collateFn: (List<DataSample>) -> DataBatch = defaultCollate)`

Construct a BatchDataLoader over a map-style Dataset.

Parameters:

- `dataset`: Source map-style Dataset.
- `batchSize`: Mini-batch size (>= 1).
- `shuffle`: Enable deterministic seeded epoch shuffling (default false).
- `dropLast`: Drop trailing partial batch smaller than batchSize when true (default false).
- `numWorkers`: Number of concurrent upflow prefetch batches in flight (default 1).
- `seed`: Deterministic shuffle PRNG seed (default 42).
- `collateFn`: Custom sample collation function (defaults to defaultCollate).

#### `BatchDataLoader.withDistributedSampler(sampler: DistributedSampler) -> BatchDataLoader`

Attach a DistributedSampler to shard batches across distributed ranks and re-prepare the current epoch.

Parameters:

- `sampler` (`DistributedSampler`): Configured DistributedSampler instance.

Returns: This BatchDataLoader (chainable).

#### `BatchDataLoader.prepareEpoch() -> nil`

Build the deterministic epoch index plan and stage prefetched batches (concurrently via upflow when numWorkers > 1).

#### `BatchDataLoader.reset() -> nil`

Advance epoch counter and re-shuffle/re-prefetch all batches.

#### `BatchDataLoader.numBatches() -> int`

Return total number of mini-batches scheduled for the current epoch.

Returns: Batch count.

#### `BatchDataLoader.hasNext() -> bool`

Return true when at least one more prefetched mini-batch remains in the current epoch.

Returns: True if nextBatch() can be called.

#### `BatchDataLoader.nextBatch() -> DataBatch`

Consume and return the next prefetched DataBatch.

Returns: Next DataBatch.

### `func iterableDataLoader(iterableDs: IterableDataset, batchSize: int = 32, dropLast: bool = false, numWorkers: int = 1, collateFn: (List<DataSample>) -> DataBatch = defaultCollate) -> BatchDataLoader`

Construct a BatchDataLoader over a streaming IterableDataset.

Parameters:

- `iterableDs`: Source IterableDataset.
- `batchSize`: Mini-batch size (>= 1).
- `dropLast`: Drop trailing partial batch when true (default false).
- `numWorkers`: Number of stream shards to collect (default 1).
- `collateFn`: Custom sample collation function (defaults to defaultCollate).

Returns: Ready-to-iterate BatchDataLoader.

```up
import { iterableDataLoader } from up.ml

func main() {
    iterableDataLoader()
}
```

## Mixed Precision (AMP), Checkpointing & GradAccum {#amp}

Source: `src/amp.up`. FP16/BF16 Tensor casting, AmpGradScaler with dynamic loss scaling and NaN/Inf skip, activation-recomputing gradCheckpoint, and DynamicGradAccumulator.

```up
import { Tensor, randn, castTensorFp16, AmpGradScaler, gradCheckpoint, Linear } from up.ml

func main() {
    layer = Linear(8, 8, true, 1)
    x = randn([4, 8], 2, 0.5, true)
    y = gradCheckpoint(func(t: Tensor) -> Tensor { return layer.forward(t).relu() }, x)
    scaler = AmpGradScaler(1024.0, 2.0, 0.5, 100, true)
    scaler.scaleLoss(y.sum()).backward()
    print("fp16 numel:", castTensorFp16(y).numel(), "unscaled ok:", scaler.unscale(layer.parameters()))
}
```

### `func castTensorFp16(x: Tensor) -> Tensor`

Round every element of a Tensor to exact IEEE-754 FP16 (half-precision) representable values, preserving autograd via straight-through identity when gradients are enabled.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Tensor rounded to FP16 precision with dtype="fp16".

```up
import { castTensorFp16, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = castTensorFp16(x)
    print(out)
}
```

### `func castTensorBf16(x: Tensor) -> Tensor`

Round every element of a Tensor to exact IEEE-754 BF16 (bfloat16) representable values, preserving autograd via straight-through identity when gradients are enabled.

Parameters:

- `x` (`Tensor`): Input Tensor.

Returns: Tensor rounded to BF16 precision with dtype="bf16".

```up
import { castTensorBf16, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = castTensorBf16(x)
    print(out)
}
```

### `class AmpGradScaler`

Dynamic AMP GradScaler for dynamic Tensor autograd: scales scalar loss, detects NaN/Inf gradient overflow, skips unsafe steps, and adapts loss scale automatically.

Parameters:

- `initScale` (`float`): Starting multiplicative loss scale (default 65536.0).
- `growthFactor` (`float`): Multiplier applied after growthInterval clean steps (default 2.0).
- `backoffFactor` (`float`): Multiplier applied on overflow detection (default 0.5).
- `growthInterval` (`int`): Consecutive overflow-free steps before growing scale (default 2000).
- `enabled` (`bool`): Enable scaling when true; acts as pass-through when false (default true).

```up
import { Linear, AdamW, AmpGradScaler, randn } from up.ml

func main() {
    fc = Linear(8, 4, true, 1)
    opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
    scaler = AmpGradScaler(512.0, 2.0, 0.5, 50, true)
    loss = fc.forward(randn([4, 8], 2)).sum()
    opt.zeroGrad()
    scaler.scaleLoss(loss).backward()
    stepped = scaler.step(fc.parameters(), func() { opt.step() })
    scaler.update(stepped)
    print("stepped:", stepped)
}
```

#### `AmpGradScaler.init(initScale: float = 65536.0, growthFactor: float = 2.0, backoffFactor: float = 0.5, growthInterval: int = 2000, enabled: bool = true)`

Construct an AmpGradScaler.

Parameters:

- `initScale` (`float`): Starting multiplicative loss scale (default 65536.0).
- `growthFactor` (`float`): Multiplier applied after growthInterval clean steps (default 2.0).
- `backoffFactor` (`float`): Multiplier applied on overflow detection (default 0.5).
- `growthInterval` (`int`): Consecutive overflow-free steps before growing scale (default 2000).
- `enabled` (`bool`): Enable scaling when true; acts as pass-through when false (default true).

#### `AmpGradScaler.scaleLoss(loss: Tensor) -> Tensor`

Multiply a dynamic scalar loss Tensor by the active loss scale factor.

Parameters:

- `loss` (`Tensor`): Unscaled scalar loss Tensor.

Returns: Scaled scalar loss Tensor ready for .backward().

#### `AmpGradScaler.unscale(params: List<Tensor>) -> bool`

Unscale gradients of params in place by 1/scale and return true iff every gradient element is finite.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors after backward().

Returns: True if all unscaled gradients are finite; false if NaN/Inf overflow occurred.

#### `AmpGradScaler.step(params: List<Tensor>, stepFn: () -> nil) -> bool`

Unscale params, run stepFn() only when gradients are finite (skipping on NaN/Inf), and update the dynamic scale factor.

Parameters:

- `params`: Trainable parameter tensors.
- `stepFn`: Closure invoking optimizer.step().

Returns: True if the optimizer step was applied; false if skipped due to overflow.

#### `AmpGradScaler.update(stepValid: bool) -> nil`

Update dynamic loss scale based on whether the step had finite gradients.

Parameters:

- `stepValid` (`bool`): True when gradients were finite; false on overflow.

### `func gradCheckpoint(fn: (Tensor) -> Tensor, x: Tensor) -> Tensor`

Memory-saving Gradient Checkpointing: executes fn(x) under noGradScope so intermediate activations are not retained, and recomputes fn(x) during backward() to emit exact gradients for both x and all parameters closed over by fn.

Parameters:

- `fn`: Differentiable forward segment (Tensor) -> Tensor.
- `x`: Segment boundary input Tensor.

Returns: Output Tensor linked to x via a recomputing DynOp.Checkpoint node.

```up
import { Tensor, Linear, gradCheckpoint, randn } from up.ml

func main() {
    fc = Linear(8, 8, true, 1)
    x = randn([4, 8], 2, 0.5, true)
    y = gradCheckpoint(func(t: Tensor) -> Tensor { return fc.forward(t).relu() }, x)
    y.sum().backward()
    print("recomputed grad len:", len(x.grad))
}
```

### `func mlCheckpointModuleRange(modules: List<Module>, startIdx: int, endIdx: int, x: Tensor) -> Tensor`

Checkpoint a single slice [startIdx, endIdx) of a Module list.

Parameters:

- `modules` (`List<Module>`): Full ordered list of Module stages.
- `startIdx` (`int`): Inclusive starting module index.
- `endIdx` (`int`): Exclusive ending module index.
- `x` (`Tensor`): Segment input Tensor.

Returns: Checkpointed segment output Tensor.

```up
import { mlCheckpointModuleRange, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = mlCheckpointModuleRange([], 4, 4, x)
    print(out)
}
```

### `func gradCheckpointSequential(modules: List<Module>, x: Tensor, segments: int = 2) -> Tensor`

Apply Gradient Checkpointing across a list of Modules partitioned into segments stages, saving activation memory while preserving exact gradients.

Parameters:

- `modules` (`List<Module>`): Ordered list of Module stages.
- `x` (`Tensor`): Input Tensor.
- `segments` (`int`): Number of checkpointed segments (default 2).

Returns: Output Tensor after executing all modules with segment-level gradient checkpointing.

```up
import { gradCheckpointSequential, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = gradCheckpointSequential([], x, 2)
    print(out)
}
```

### `class DynamicGradAccumulator`

Micro-batch gradient accumulator for dynamic Tensor autograd enabling large effective batch sizes with bounded memory.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors.
- `accumSteps` (`int`): Number of micro-batches to accumulate before stepping (>= 1).

```up
import { DynamicGradAccumulator } from up.ml

func main() {
    obj = DynamicGradAccumulator([x], 4)
    obj.zeroBuffers()
}
```

#### `DynamicGradAccumulator.init(params: List<Tensor>, accumSteps: int = 4)`

Construct a DynamicGradAccumulator for params over accumSteps micro-batches.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors.
- `accumSteps` (`int`): Number of micro-batches to accumulate before stepping (>= 1).

#### `DynamicGradAccumulator.zeroBuffers() -> nil`

Reset internal accumulation buffers and micro-step counter to zero.

#### `DynamicGradAccumulator.accumulate(params: List<Tensor>) -> bool`

Accumulate params[i].grad / accumSteps and return true on the final micro-batch when averaged grads have been written back to params.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors matching init order.

Returns: True when an optimizer step should now be performed.

## Post-Training Quantization (INT8 / Q4_0) {#quant}

Source: `src/quant.up`. INT8 per-tensor/per-channel PTQ, packed INT4/Q4_0 block quantization (group 32/128), dynamic activation quantization, GGUF/Safetensors integration, cosine similarity, SQNR, and perplexity metrics.

```up
import { randn, quantizeInt8PerChannel, quantizeQ40, cosineSimilarityVec } from up.ml

func main() {
    w = randn([16, 32], 42, 0.5, false)
    q8 = quantizeInt8PerChannel(w.data, 16, 32)
    q4 = quantizeQ40(w.data, [16, 32], 32)
    sim = cosineSimilarityVec(w.data, q8.dequantize())
    print("INT8 cosine sim:", sim, "Q4 blocks:", len(q4.scales))
}
```

### `class QuantizedTensorInt8`

Symmetric INT8 quantized tensor supporting both per-tensor and per-channel (axis 0) quantization in packed 1-byte storage.

Parameters:

- `shape` (`List<int>`): Logical tensor shape.
- `perChannel` (`bool`): True for per-output-channel (axis 0) scales, false for single per-tensor scale.
- `scales` (`List<float>`): Positive dequantization scale factor(s).
- `qBytes` (`Bytes`): Packed signed int8 byte buffer of length mlComputeSize(shape).

```up
import { QuantizedTensorInt8 } from up.ml

func main() {
    obj = QuantizedTensorInt8([2, 4], false, [0.1, 0.2, 0.3, 0.4], rawBytes)
    res = obj.dequantize()
    print(res)
}
```

#### `QuantizedTensorInt8.init(shape: List<int>, perChannel: bool, scales: List<float>, qBytes: Bytes)`

Construct a QuantizedTensorInt8 container.

Parameters:

- `shape` (`List<int>`): Logical tensor shape.
- `perChannel` (`bool`): True for per-output-channel (axis 0) scales, false for single per-tensor scale.
- `scales` (`List<float>`): Positive dequantization scale factor(s).
- `qBytes` (`Bytes`): Packed signed int8 byte buffer of length mlComputeSize(shape).

#### `QuantizedTensorInt8.dequantize() -> List<float>`

Dequantize back to a flat List<float>.

Returns: Dequantized floating-point values matching this.size.

#### `QuantizedTensorInt8.compressionRatio() -> float`

Return storage compression ratio relative to IEEE-754 FP32 (4 bytes/weight).

Returns: Compression ratio (> 1.0).

### `func quantizeInt8PerTensor(values: List<float>, shape: List<int>) -> QuantizedTensorInt8`

Quantize flat weights using symmetric per-tensor INT8 PTQ (single global scale).

Parameters:

- `values` (`List<float>`): Flat floating-point values.
- `shape` (`List<int>`): Logical tensor shape.

Returns: QuantizedTensorInt8 with perChannel=false.

```up
import { quantizeInt8PerTensor } from up.ml

func main() {
    out = quantizeInt8PerTensor([0.1, 0.2, 0.3, 0.4], [2, 4])
    print(out)
}
```

### `func quantizeInt8PerChannel(values: List<float>, outDim: int, inDim: int) -> QuantizedTensorInt8`

Quantize a 2D [outDim, inDim] weight matrix using symmetric per-channel (row-wise) INT8 PTQ.

Parameters:

- `values` (`List<float>`): Flat row-major weights of length outDim * inDim.
- `outDim` (`int`): Number of output channels (axis 0).
- `inDim` (`int`): Number of input channels (axis 1).

Returns: QuantizedTensorInt8 with perChannel=true and outDim scales.

```up
import { randn, quantizeInt8PerChannel, int8LinearForward } from up.ml

func main() {
    w = randn([16, 32], 42, 0.5, false)
    x = listFill(32, 0.25)
    qw = quantizeInt8PerChannel(w.data, 16, 32)
    y = int8LinearForward(qw, x)
    print("INT8 output len:", len(y))
}
```

### `func int8LinearForward(qw: QuantizedTensorInt8, x: List<float>) -> List<float>`

Compute a quantized matrix-vector product y = W_q8 * x for a 2D QuantizedTensorInt8 weight [outDim, inDim].

Parameters:

- `qw` (`QuantizedTensorInt8`): Quantized 2D weight tensor [outDim, inDim].
- `x` (`List<float>`): Input activation vector of length inDim.

Returns: Output vector of length outDim.

```up
import { int8LinearForward } from up.ml

func main() {
    out = int8LinearForward(qw, [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `class QuantizedQ4Block`

GGML-style Q4_0 block-quantized INT4 tensor storing true 4-bit packed nibbles (2 weights/byte) and per-block scales (groupSize 32 or 128).

Parameters:

- `shape` (`List<int>`): Logical tensor shape.
- `groupSize` (`int`): Block size (typically 32 for Q4_0 or 128 for GPTQ/AWQ).
- `scales` (`List<float>`): Per-block FP32 scale factors.
- `packedNibbles` (`Bytes`): Packed 4-bit unsigned nibbles (stored as q + 8 in [0, 15], two per byte).

```up
import { QuantizedQ4Block } from up.ml

func main() {
    obj = QuantizedQ4Block([2, 4], 32, [0.1, 0.2, 0.3, 0.4], rawBytes)
    res = obj.dequantize()
    print(res)
}
```

#### `QuantizedQ4Block.init(shape: List<int>, groupSize: int, scales: List<float>, packedNibbles: Bytes)`

Construct a QuantizedQ4Block container.

Parameters:

- `shape` (`List<int>`): Logical tensor shape.
- `groupSize` (`int`): Block size (typically 32 for Q4_0 or 128 for GPTQ/AWQ).
- `scales` (`List<float>`): Per-block FP32 scale factors.
- `packedNibbles` (`Bytes`): Packed 4-bit unsigned nibbles (stored as q + 8 in [0, 15], two per byte).

#### `QuantizedQ4Block.dequantize() -> List<float>`

Dequantize all Q4_0 blocks back into a flat List<float>.

Returns: Dequantized floating-point values of length this.size.

#### `QuantizedQ4Block.matvec(x: List<float>) -> List<float>`

Compute a Q4_0 dequantized matrix-vector product y = W_q4 * x for a 2D [outDim, inDim] weight matrix.

Parameters:

- `x` (`List<float>`): Input vector of length inDim.

Returns: Output vector of length outDim.

#### `QuantizedQ4Block.compressionRatio() -> float`

Return storage compression ratio of packed 4-bit nibbles + block scales relative to FP32.

Returns: Compression ratio (approaching 7-8x for groupSize 32-128).

### `func quantizeQ40(values: List<float>, shape: List<int>, groupSize: int = 32) -> QuantizedQ4Block`

Quantize flat weights into GGML-compatible Q4_0 packed 4-bit blocks with configurable group size (default 32; supports 32/128).

Parameters:

- `values` (`List<float>`): Flat floating-point weight values.
- `shape` (`List<int>`): Logical tensor shape.
- `groupSize` (`int`): Elements per quantization block (default 32).

Returns: Packed QuantizedQ4Block.

```up
import { randn, quantizeQ40 } from up.ml

func main() {
    w = randn([16, 64], 42, 0.5, false)
    q4 = quantizeQ40(w.data, [16, 64], 32)
    approx = q4.dequantize()
    print("Q4_0 scales:", len(q4.scales), "restored len:", len(approx))
}
```

### `class DynamicQuantLinear`

Dynamic-activation quantized linear layer (W8A8 or W4A8): dynamically quantizes each activation row to INT8 at runtime.

Parameters:

- `weights` (`List<float>`): Flat [outDim, inDim] floating-point weights.
- `outDim` (`int`): Output dimension.
- `inDim` (`int`): Input dimension.
- `mode` (`str`): Weight format: "int8" (per-channel) or "q4_0" (block INT4).
- `groupSize` (`int`): Block size when mode == "q4_0" (default 32).
- `bias` (`List<float>`): Optional bias vector of length outDim.

```up
import { DynamicQuantLinear } from up.ml

func main() {
    obj = DynamicQuantLinear([0.1, 0.2, 0.3, 0.4], 8, 8, "int8", 32, List<float>())
    res = obj.forwardVec([0.1, 0.2, 0.3, 0.4])
    print(res)
}
```

#### `DynamicQuantLinear.init(weights: List<float>, outDim: int, inDim: int, mode: str = "int8", groupSize: int = 32, bias: List<float> = List<float>())`

Construct a DynamicQuantLinear layer from FP weights in either "int8" (W8A8) or "q4_0" (W4A8) mode.

Parameters:

- `weights` (`List<float>`): Flat [outDim, inDim] floating-point weights.
- `outDim` (`int`): Output dimension.
- `inDim` (`int`): Input dimension.
- `mode` (`str`): Weight format: "int8" (per-channel) or "q4_0" (block INT4).
- `groupSize` (`int`): Block size when mode == "q4_0" (default 32).
- `bias` (`List<float>`): Optional bias vector of length outDim.

#### `DynamicQuantLinear.forwardVec(x: List<float>) -> List<float>`

Dynamically quantize input vector x to INT8 per-token and compute integer-accumulated linear output.

Parameters:

- `x` (`List<float>`): Input activation vector of length inDim.

Returns: Output vector of length outDim.

### `func quantizeSafetensorsWeightInt8(sf: SafetensorsFile, name: str, perChannel: bool = true) -> QuantizedTensorInt8`

Load a 2D weight tensor directly from a SafetensorsFile and quantize it to INT8 (per-channel or per-tensor).

Parameters:

- `sf` (`SafetensorsFile`): Opened SafetensorsFile reader.
- `name` (`str`): Tensor key name inside sf.
- `perChannel` (`bool`): Use per-channel scales when true (default true).

Returns: QuantizedTensorInt8.

```up
import { quantizeSafetensorsWeightInt8 } from up.ml

func main() {
    out = quantizeSafetensorsWeightInt8(sf, "demo", true)
    print(out)
}
```

### `func quantizeSafetensorsWeightQ4(sf: SafetensorsFile, name: str, groupSize: int = 32) -> QuantizedQ4Block`

Load a weight tensor directly from a SafetensorsFile and quantize it to packed Q4_0 blocks.

Parameters:

- `sf` (`SafetensorsFile`): Opened SafetensorsFile reader.
- `name` (`str`): Tensor key name inside sf.
- `groupSize` (`int`): Block size (32 or 128, default 32).

Returns: QuantizedQ4Block.

```up
import { quantizeSafetensorsWeightQ4 } from up.ml

func main() {
    out = quantizeSafetensorsWeightQ4(sf, "demo", 32)
    print(out)
}
```

### `func buildGgufQ4Bytes(shape: List<int>, weights: List<float>, groupSize: int = 32) -> Bytes`

Encode a GGUF v3 binary container carrying a Q4_0 block-quantized weight payload.

Parameters:

- `shape` (`List<int>`): Logical tensor shape (1D or 2D).
- `weights` (`List<float>`): Flat FP weights to quantize into Q4_0.
- `groupSize` (`int`): Q4_0 block size (default 32).

Returns: Raw GGUF bytes with valid GGUF magic header + Q4_0 metadata and packed nibbles.

```up
import { buildGgufQ4Bytes } from up.ml

func main() {
    out = buildGgufQ4Bytes([2, 4], [0.1, 0.2, 0.3, 0.4], 32)
    print(out)
}
```

### `func loadGgufQ4Bytes(raw: Bytes) -> QuantizedQ4Block`

Parse a GGUF v3 Q4_0 binary blob produced by buildGgufQ4Bytes back into a QuantizedQ4Block.

Parameters:

- `raw` (`Bytes`): Raw GGUF Q4_0 Bytes buffer.

Returns: Reconstructed QuantizedQ4Block ready for matvec or dequantize.

```up
import { loadGgufQ4Bytes } from up.ml

func main() {
    out = loadGgufQ4Bytes(rawBytes)
    print(out)
}
```

### `func cosineSimilarityVec(a: List<float>, b: List<float>) -> float`

Compute cosine similarity in [-1, 1] between two equal-length vectors.

Parameters:

- `a` (`List<float>`): First vector.
- `b` (`List<float>`): Second vector.

Returns: Cosine similarity (1.0 for identical direction).

```up
import { cosineSimilarityVec } from up.ml

func main() {
    out = cosineSimilarityVec([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func quantizationSqnrDb(orig: List<float>, quant: List<float>) -> float`

Compute Signal-to-Quantization-Noise Ratio (SQNR) in decibels (higher is better).

Parameters:

- `orig` (`List<float>`): Reference floating-point values.
- `quant` (`List<float>`): Quantized/dequantized values.

Returns: SQNR in dB.

```up
import { quantizationSqnrDb } from up.ml

func main() {
    out = quantizationSqnrDb([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func computePerplexity(logitsRows: List<List<float>>, targets: List<int>) -> float`

Compute token-level perplexity exp(mean_cross_entropy) over a batch of logit rows and target token IDs.

Parameters:

- `logitsRows` (`List<List<float>>`): List of per-position logit vectors [N][V].
- `targets` (`List<int>`): Target token class indices of length N.

Returns: Perplexity scalar (>= 1.0).

```up
import { computePerplexity } from up.ml

func main() {
    out = computePerplexity([], [0, 1])
    print(out)
}
```

### `class QuantEvalReport`

Comprehensive accuracy-degradation report comparing FP reference outputs against quantized inference outputs.

Parameters:

- `cosineSim` (`float`): Cosine similarity between flattened FP and quantized logits.
- `mse` (`float`): Mean squared error between FP and quantized logits.
- `maxAbsError` (`float`): Maximum absolute elementwise difference.
- `sqnrDb` (`float`): Signal-to-Quantization-Noise Ratio in dB.
- `fpPerplexity` (`float`): Reference FP perplexity.
- `quantPerplexity` (`float`): Quantized perplexity.

```up
import { QuantEvalReport } from up.ml

func main() {
    obj = QuantEvalReport(0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
    print(obj)
}
```

#### `QuantEvalReport.init(cosineSim: float, mse: float, maxAbsError: float, sqnrDb: float, fpPerplexity: float, quantPerplexity: float)`

Construct a QuantEvalReport.

Parameters:

- `cosineSim` (`float`): Cosine similarity between flattened FP and quantized logits.
- `mse` (`float`): Mean squared error between FP and quantized logits.
- `maxAbsError` (`float`): Maximum absolute elementwise difference.
- `sqnrDb` (`float`): Signal-to-Quantization-Noise Ratio in dB.
- `fpPerplexity` (`float`): Reference FP perplexity.
- `quantPerplexity` (`float`): Quantized perplexity.

### `func evaluateQuantizationQuality(fpLogits: List<List<float>>, qLogits: List<List<float>>, targets: List<int>) -> QuantEvalReport`

Evaluate post-training quantization quality degradation across logit rows and ground-truth targets.

Parameters:

- `fpLogits` (`List<List<float>>`): Reference FP logit rows [N][V].
- `qLogits` (`List<List<float>>`): Quantized logit rows [N][V].
- `targets` (`List<int>`): Ground-truth target token indices of length N.

Returns: QuantEvalReport with cosine similarity, MSE, SQNR, and perplexity delta.

```up
import { evaluateQuantizationQuality } from up.ml

func main() {
    out = evaluateQuantizationQuality([], [], [0, 1])
    print(out)
}
```

## Optimizers, Schedulers & Initializers {#optim-v2}

Source: `src/optim_v2.up`. SGD (momentum/nesterov), Adam, AdamW, RMSprop, Lion, Adafactor, StepLR, CosineAnnealingLR, WarmupCosineLR, OneCycleLR, ReduceLROnPlateau, and Xavier/Kaiming/Orthogonal initializers.

```up
import { Linear, AdamW, OneCycleLR, randn } from up.ml

func main() {
    fc = Linear(8, 4, true, 1)
    opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
    sched = OneCycleLR(1e-2, 100, 0.3, 25.0, 1000.0)
    loss = fc.forward(randn([4, 8], 2)).sum()
    opt.zeroGrad()
    loss.backward()
    opt.setLr(sched.step())
    opt.step()
    print("stepped loss:", loss.item())
}
```

### `class SGD`

SGD optimizer supporting momentum, Nesterov acceleration, and L2 weight decay.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-2).
- `momentum` (`float`): Momentum factor (default 0.0).
- `nesterov` (`bool`): Enable Nesterov accelerated gradient when true (default false).
- `weightDecay` (`float`): L2 weight decay coefficient (default 0.0).

```up
import { SGD } from up.ml

func main() {
    obj = SGD([x], 1e-2, 0.0, false, 0.0)
    obj.zeroGrad()
}
```

#### `SGD.init(params: List<Tensor>, lr: float = 1e-2, momentum: float = 0.0, nesterov: bool = false, weightDecay: float = 0.0)`

Construct an SGD optimizer with named/default hyperparameters.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-2).
- `momentum` (`float`): Momentum factor (default 0.0).
- `nesterov` (`bool`): Enable Nesterov accelerated gradient when true (default false).
- `weightDecay` (`float`): L2 weight decay coefficient (default 0.0).

#### `SGD.zeroGrad() -> nil`

Zero gradients across all tracked parameters.

#### `SGD.setLr(newLr: float) -> nil`

Update the active learning rate.

Parameters:

- `newLr` (`float`): New learning rate.

#### `SGD.step() -> nil`

Perform one SGD parameter update step.

### `class Adam`

Adam optimizer with bias-corrected first/second moments and optional L2 weight decay.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-3).
- `beta1` (`float`): First moment decay (default 0.9).
- `beta2` (`float`): Second moment decay (default 0.999).
- `eps` (`float`): Numerical epsilon (default 1e-8).
- `weightDecay` (`float`): Coupled L2 weight decay (default 0.0).

```up
import { Adam } from up.ml

func main() {
    obj = Adam([x], 1e-3, 0.9, 0.999, 1e-8, 0.0)
    obj.zeroGrad()
}
```

#### `Adam.init(params: List<Tensor>, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weightDecay: float = 0.0)`

Construct an Adam optimizer.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-3).
- `beta1` (`float`): First moment decay (default 0.9).
- `beta2` (`float`): Second moment decay (default 0.999).
- `eps` (`float`): Numerical epsilon (default 1e-8).
- `weightDecay` (`float`): Coupled L2 weight decay (default 0.0).

#### `Adam.zeroGrad() -> nil`

Zero gradients across all tracked parameters.

#### `Adam.setLr(newLr: float) -> nil`

Update the active learning rate.

Parameters:

- `newLr` (`float`): New learning rate.

#### `Adam.step() -> nil`

Perform one bias-corrected Adam update step.

### `class AdamW`

AdamW optimizer with decoupled weight decay.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-3).
- `beta1` (`float`): First moment decay (default 0.9).
- `beta2` (`float`): Second moment decay (default 0.999).
- `eps` (`float`): Numerical epsilon (default 1e-8).
- `weightDecay` (`float`): Decoupled weight decay (default 0.01).

```up
import { Linear, AdamW, randn } from up.ml

func main() {
    fc = Linear(8, 4, true, 1)
    opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
    for _ in range(3) {
        opt.zeroGrad()
        loss = fc.forward(randn([4, 8], 2)).sum()
        loss.backward()
        opt.step()
    }
    print("AdamW updated 3 steps")
}
```

#### `AdamW.init(params: List<Tensor>, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weightDecay: float = 0.01)`

Construct an AdamW optimizer with decoupled weight decay.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-3).
- `beta1` (`float`): First moment decay (default 0.9).
- `beta2` (`float`): Second moment decay (default 0.999).
- `eps` (`float`): Numerical epsilon (default 1e-8).
- `weightDecay` (`float`): Decoupled weight decay (default 0.01).

#### `AdamW.zeroGrad() -> nil`

Zero gradients across all tracked parameters.

#### `AdamW.setLr(newLr: float) -> nil`

Update the active learning rate.

Parameters:

- `newLr` (`float`): New learning rate.

#### `AdamW.step() -> nil`

Perform one AdamW parameter update step.

### `class RMSprop`

RMSprop optimizer with adaptive squared-gradient smoothing and optional momentum.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-2).
- `alpha` (`float`): Smoothing constant (default 0.99).
- `eps` (`float`): Stability epsilon (default 1e-8).
- `momentum` (`float`): Optional momentum factor (default 0.0).
- `weightDecay` (`float`): L2 weight decay (default 0.0).

```up
import { RMSprop } from up.ml

func main() {
    obj = RMSprop([x], 1e-2, 0.99, 1e-8, 0.0, 0.0)
    obj.zeroGrad()
}
```

#### `RMSprop.init(params: List<Tensor>, lr: float = 1e-2, alpha: float = 0.99, eps: float = 1e-8, momentum: float = 0.0, weightDecay: float = 0.0)`

Construct an RMSprop optimizer.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-2).
- `alpha` (`float`): Smoothing constant (default 0.99).
- `eps` (`float`): Stability epsilon (default 1e-8).
- `momentum` (`float`): Optional momentum factor (default 0.0).
- `weightDecay` (`float`): L2 weight decay (default 0.0).

#### `RMSprop.zeroGrad() -> nil`

Zero gradients across all tracked parameters.

#### `RMSprop.setLr(newLr: float) -> nil`

Update the active learning rate.

Parameters:

- `newLr` (`float`): New learning rate.

#### `RMSprop.step() -> nil`

Perform one RMSprop parameter update step.

### `class Lion`

EvoLved Sign Momentum (Lion) optimizer (Chen et al., 2023) using only first-moment sign updates.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-4).
- `beta1` (`float`): Interpolation momentum beta1 (default 0.9).
- `beta2` (`float`): Exponential moving average beta2 (default 0.99).
- `weightDecay` (`float`): Decoupled weight decay (default 0.01).

```up
import { Lion } from up.ml

func main() {
    obj = Lion([x], 1e-4, 0.9, 0.99, 0.01)
    obj.zeroGrad()
}
```

#### `Lion.init(params: List<Tensor>, lr: float = 1e-4, beta1: float = 0.9, beta2: float = 0.99, weightDecay: float = 0.01)`

Construct a Lion optimizer.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-4).
- `beta1` (`float`): Interpolation momentum beta1 (default 0.9).
- `beta2` (`float`): Exponential moving average beta2 (default 0.99).
- `weightDecay` (`float`): Decoupled weight decay (default 0.01).

#### `Lion.zeroGrad() -> nil`

Zero gradients across all tracked parameters.

#### `Lion.setLr(newLr: float) -> nil`

Update the active learning rate.

Parameters:

- `newLr` (`float`): New learning rate.

#### `Lion.step() -> nil`

Perform one Lion sign-momentum parameter update step.

### `class Adafactor`

Memory-efficient Adafactor optimizer (Shazeer and Stern, 2018) with factored row/column second moments for 2D weights.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-3).
- `beta2Decay` (`float`): Exponent for decay schedule 1 - t^beta2Decay (default -0.8).
- `eps1` (`float`): Regularization epsilon on squared gradients (default 1e-30).
- `eps2` (`float`): Parameter RMS floor (default 1e-3).
- `clipThreshold` (`float`): Update RMS clipping threshold (default 1.0).

```up
import { Adafactor } from up.ml

func main() {
    obj = Adafactor([x], 1e-3, -0.8, 1e-30, 1e-3, 1.0)
    obj.zeroGrad()
}
```

#### `Adafactor.init(params: List<Tensor>, lr: float = 1e-3, beta2Decay: float = -0.8, eps1: float = 1e-30, eps2: float = 1e-3, clipThreshold: float = 1.0)`

Construct an Adafactor optimizer.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter Tensors.
- `lr` (`float`): Learning rate (default 1e-3).
- `beta2Decay` (`float`): Exponent for decay schedule 1 - t^beta2Decay (default -0.8).
- `eps1` (`float`): Regularization epsilon on squared gradients (default 1e-30).
- `eps2` (`float`): Parameter RMS floor (default 1e-3).
- `clipThreshold` (`float`): Update RMS clipping threshold (default 1.0).

#### `Adafactor.zeroGrad() -> nil`

Zero gradients across all tracked parameters.

#### `Adafactor.setLr(newLr: float) -> nil`

Update the active learning rate.

Parameters:

- `newLr` (`float`): New learning rate.

#### `Adafactor.step() -> nil`

Perform one Adafactor parameter update step with factored 2D variance estimation and update RMS clipping.

### `class StepLR`

Step-decay learning rate scheduler.

Parameters:

- `baseLr` (`float`): Initial learning rate.
- `stepSize` (`int`): Steps between multiplicative decays.
- `gamma` (`float`): Multiplicative decay factor (default 0.1).

```up
import { StepLR } from up.ml

func main() {
    obj = StepLR(0.001, 4, 0.1)
    res = obj.step()
    print(res)
}
```

#### `StepLR.init(baseLr: float, stepSize: int, gamma: float = 0.1)`

Construct a StepLR scheduler.

Parameters:

- `baseLr` (`float`): Initial learning rate.
- `stepSize` (`int`): Steps between multiplicative decays.
- `gamma` (`float`): Multiplicative decay factor (default 0.1).

#### `StepLR.step() -> float`

Advance one step and return the updated learning rate.

Returns: Current learning rate.

### `class CosineAnnealingLR`

Cosine annealing learning rate scheduler.

Parameters:

- `baseLr` (`float`): Initial maximum learning rate.
- `tMax` (`int`): Total annealing steps.
- `etaMin` (`float`): Minimum learning rate (default 0.0).

```up
import { CosineAnnealingLR } from up.ml

func main() {
    obj = CosineAnnealingLR(0.001, 4, 0.0)
    res = obj.step()
    print(res)
}
```

#### `CosineAnnealingLR.init(baseLr: float, tMax: int, etaMin: float = 0.0)`

Construct a CosineAnnealingLR scheduler.

Parameters:

- `baseLr` (`float`): Initial maximum learning rate.
- `tMax` (`int`): Total annealing steps.
- `etaMin` (`float`): Minimum learning rate (default 0.0).

#### `CosineAnnealingLR.step() -> float`

Advance one step and return the annealed learning rate.

Returns: Current learning rate.

### `class WarmupCosineLR`

Linear warmup followed by cosine decay learning rate scheduler.

Parameters:

- `maxLr` (`float`): Peak learning rate after warmup.
- `warmupSteps` (`int`): Linear warmup duration.
- `totalSteps` (`int`): Total training steps.
- `minLr` (`float`): Final cosine floor learning rate (default 0.0).

```up
import { WarmupCosineLR } from up.ml

func main() {
    obj = WarmupCosineLR(0.001, 4, 4, 0.0)
    res = obj.step()
    print(res)
}
```

#### `WarmupCosineLR.init(maxLr: float, warmupSteps: int, totalSteps: int, minLr: float = 0.0)`

Construct a WarmupCosineLR scheduler.

Parameters:

- `maxLr` (`float`): Peak learning rate after warmup.
- `warmupSteps` (`int`): Linear warmup duration.
- `totalSteps` (`int`): Total training steps.
- `minLr` (`float`): Final cosine floor learning rate (default 0.0).

#### `WarmupCosineLR.step() -> float`

Advance one step and return the active learning rate.

Returns: Current learning rate.

### `class OneCycleLR`

Super-convergence OneCycle learning rate scheduler.

Parameters:

- `maxLr` (`float`): Peak cycle learning rate.
- `totalSteps` (`int`): Total cycle step count.
- `pctStart` (`float`): Fraction of steps spent ramping up (default 0.3).
- `divFactor` (`float`): Initial LR divisor (default 25.0).
- `finalDivFactor` (`float`): Final LR divisor (default 10000.0).

```up
import { OneCycleLR } from up.ml

func main() {
    sched = OneCycleLR(0.01, 100, 0.3, 25.0, 1000.0)
    print("step 0 lr:", sched.step(), "step 1 lr:", sched.step())
}
```

#### `OneCycleLR.init(maxLr: float, totalSteps: int, pctStart: float = 0.3, divFactor: float = 25.0, finalDivFactor: float = 10000.0)`

Construct a OneCycleLR scheduler.

Parameters:

- `maxLr` (`float`): Peak cycle learning rate.
- `totalSteps` (`int`): Total cycle step count.
- `pctStart` (`float`): Fraction of steps spent ramping up (default 0.3).
- `divFactor` (`float`): Initial LR divisor (default 25.0).
- `finalDivFactor` (`float`): Final LR divisor (default 10000.0).

#### `OneCycleLR.step() -> float`

Advance one step and return the OneCycle learning rate.

Returns: Current learning rate.

### `class ReduceLROnPlateau`

Plateau-aware learning rate decay scheduler.

Parameters:

- `initialLr` (`float`): Starting learning rate.
- `factor` (`float`): Multiplicative LR reduction factor (default 0.5).
- `patience` (`int`): Non-improving steps before reducing LR (default 5).
- `minLr` (`float`): Lower bound on LR (default 1e-6).

```up
import { ReduceLROnPlateau } from up.ml

func main() {
    obj = ReduceLROnPlateau(0.001, 0.5, 5, 1e-6)
    res = obj.step(0.5)
    print(res)
}
```

#### `ReduceLROnPlateau.init(initialLr: float, factor: float = 0.5, patience: int = 5, minLr: float = 1e-6)`

Construct a ReduceLROnPlateau scheduler.

Parameters:

- `initialLr` (`float`): Starting learning rate.
- `factor` (`float`): Multiplicative LR reduction factor (default 0.5).
- `patience` (`int`): Non-improving steps before reducing LR (default 5).
- `minLr` (`float`): Lower bound on LR (default 1e-6).

#### `ReduceLROnPlateau.step(metric: float) -> float`

Observe a validation metric and decay LR when stalled beyond patience.

Parameters:

- `metric` (`float`): Validation loss (lower is better).

Returns: Updated learning rate.

### `func initXavierUniformTensor(t: Tensor, gain: float = 1.0, seed: int = 42) -> nil`

Initialize a Tensor in-place using Xavier/Glorot Uniform distribution without requiring an AutogradEngine.

Parameters:

- `t` (`Tensor`): Target parameter Tensor.
- `gain` (`float`): Activation gain factor (default 1.0).
- `seed` (`int`): Deterministic PRNG seed (default 42).

```up
import { initXavierUniformTensor, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    initXavierUniformTensor(x, 1.0, 42)
}
```

### `func initXavierNormalTensor(t: Tensor, gain: float = 1.0, seed: int = 42) -> nil`

Initialize a Tensor in-place using Xavier/Glorot Normal distribution without requiring an AutogradEngine.

Parameters:

- `t` (`Tensor`): Target parameter Tensor.
- `gain` (`float`): Activation gain factor (default 1.0).
- `seed` (`int`): Deterministic PRNG seed (default 42).

```up
import { initXavierNormalTensor, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    initXavierNormalTensor(x, 1.0, 42)
}
```

### `func initKaimingUniformTensor(t: Tensor, negativeSlope: float = 0.0, seed: int = 42) -> nil`

Initialize a Tensor in-place using Kaiming/He Uniform distribution without requiring an AutogradEngine.

Parameters:

- `t` (`Tensor`): Target parameter Tensor.
- `negativeSlope` (`float`): LeakyReLU negative slope (default 0.0).
- `seed` (`int`): Deterministic PRNG seed (default 42).

```up
import { initKaimingUniformTensor, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    initKaimingUniformTensor(x, 0.0, 42)
}
```

### `func initKaimingNormalTensor(t: Tensor, negativeSlope: float = 0.0, seed: int = 42) -> nil`

Initialize a Tensor in-place using Kaiming/He Normal distribution without requiring an AutogradEngine.

Parameters:

- `t` (`Tensor`): Target parameter Tensor.
- `negativeSlope` (`float`): LeakyReLU negative slope (default 0.0).
- `seed` (`int`): Deterministic PRNG seed (default 42).

```up
import { initKaimingNormalTensor, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    initKaimingNormalTensor(x, 0.0, 42)
}
```

### `func initOrthogonal(t: Tensor, gain: float = 1.0, seed: int = 42) -> nil`

Initialize a 2D (or reshaped-2D) Tensor in-place with an orthogonal matrix via Modified Gram-Schmidt QR.

Parameters:

- `t` (`Tensor`): Target parameter Tensor.
- `gain` (`float`): Scaling multiplier (default 1.0).
- `seed` (`int`): Deterministic PRNG seed (default 42).

```up
import { initOrthogonal, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    initOrthogonal(x, 1.0, 42)
}
```

### `func initNormal(t: Tensor, mean: float = 0.0, std: float = 1.0, seed: int = 42) -> nil`

Initialize a Tensor in-place from N(mean, std^2).

Parameters:

- `t` (`Tensor`): Target Tensor.
- `mean` (`float`): Distribution mean (default 0.0).
- `std` (`float`): Distribution standard deviation (default 1.0).
- `seed` (`int`): Deterministic PRNG seed (default 42).

```up
import { initNormal, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    initNormal(x, 0.0, 1.0, 42)
}
```

### `func initUniform(t: Tensor, lo: float = 0.0, hi: float = 1.0, seed: int = 42) -> nil`

Initialize a Tensor in-place from U(lo, hi).

Parameters:

- `t` (`Tensor`): Target Tensor.
- `lo` (`float`): Lower bound (default 0.0).
- `hi` (`float`): Upper bound (default 1.0).
- `seed` (`int`): Deterministic PRNG seed (default 42).

```up
import { initUniform, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    initUniform(x, 0.0, 1.0, 42)
}
```

## Legacy Tape Neural Networks {#nn}

Source: `src/nn.up`. Tape-engine LinearLayer, LayerNormLayer, RmsNormLayer, EmbeddingLayer, Conv1d/2d, CNN, RNN, LSTM, GRU, MultiHeadAttentionLayer, SwiGluLayer, and TransformerBlock.

```up
import { AutogradEngine, deviceCpu, SimpleCnn } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    cnn = SimpleCnn(eng, 1, 8, 8, 4)
    logits = cnn.forward(eng, eng.randnTensor([1, 8, 8], 0.5, false))
    print("SimpleCnn logits[0]:", logits.data[0])
}
```

### `class LinearLayer`

Dense affine projection layer computing x * W + b with Xavier initialization.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameter tensors.
- `inDim` (`int`): Input feature width.
- `outDim` (`int`): Output feature width.

```up
import { LinearLayer, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = LinearLayer(eng, 8, 8)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `LinearLayer.init(eng: AutogradEngine, inDim: int, outDim: int)`

Initialize a LinearLayer with Xavier-scaled weights and zero bias.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameter tensors.
- `inDim` (`int`): Input feature width.
- `outDim` (`int`): Output feature width.

#### `LinearLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Apply the affine transformation x * weight + bias.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Input tensor of shape [batch, inDim].

Returns: Output tensor of shape [batch, outDim].

#### `LinearLayer.params() -> List<Tensor>`

Return the trainable parameters [weight, bias].

Returns: List of parameter tensors.

### `class LayerNormLayer`

Layer normalization module with learnable scale (gamma) and shift (beta).

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameter tensors.
- `dim` (`int`): Feature dimension normalized per row.
- `eps` (`float`): Numerical stability epsilon added to variance.

```up
import { LayerNormLayer, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = LayerNormLayer(eng, 8, 1e-5)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `LayerNormLayer.init(eng: AutogradEngine, dim: int, eps: float)`

Initialize a LayerNormLayer with ones gamma and zeros beta.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameter tensors.
- `dim` (`int`): Feature dimension normalized per row.
- `eps` (`float`): Numerical stability epsilon added to variance.

#### `LayerNormLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Normalize each row of x to zero mean and unit variance, then apply gamma and beta.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Input tensor of shape [rows, dim].

Returns: Normalized tensor of shape [rows, dim].

#### `LayerNormLayer.params() -> List<Tensor>`

Return the trainable parameters [gamma, beta].

Returns: List of parameter tensors.

### `class RmsNormLayer`

Root Mean Square normalization module with a learnable scale vector.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate the scale tensor.
- `dim` (`int`): Feature dimension normalized per row.
- `eps` (`float`): Numerical stability epsilon added inside the square root.

```up
import { RmsNormLayer, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = RmsNormLayer(eng, 8, 1e-5)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `RmsNormLayer.init(eng: AutogradEngine, dim: int, eps: float)`

Initialize an RmsNormLayer with ones scale weights.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate the scale tensor.
- `dim` (`int`): Feature dimension normalized per row.
- `eps` (`float`): Numerical stability epsilon added inside the square root.

#### `RmsNormLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Normalize each row of x by its root mean square and scale by weight.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Input tensor of shape [rows, dim].

Returns: Normalized tensor of shape [rows, dim].

#### `RmsNormLayer.params() -> List<Tensor>`

Return the trainable parameter [weight].

Returns: List containing weight.

### `class EmbeddingLayer`

Trainable token embedding lookup table of shape [vocabSize, dim].

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate the embedding table.
- `vocabSize` (`int`): Number of distinct vocabulary entries.
- `dim` (`int`): Embedding vector dimension.

```up
import { EmbeddingLayer, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = EmbeddingLayer(eng, 4, 8)
    res = obj.forward(eng, [1, 2, 3, 4])
    print(res)
}
```

#### `EmbeddingLayer.init(eng: AutogradEngine, vocabSize: int, dim: int)`

Initialize an EmbeddingLayer with Gaussian entries scaled by 0.05.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate the embedding table.
- `vocabSize` (`int`): Number of distinct vocabulary entries.
- `dim` (`int`): Embedding vector dimension.

#### `EmbeddingLayer.forward(eng: AutogradEngine, indices: List<int>) -> Tensor`

Gather embedding vectors for a list of integer token indices.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `indices` (`List<int>`): Token IDs in [0, vocabSize).

Returns: Tensor of shape [len(indices), dim].

#### `EmbeddingLayer.params() -> List<Tensor>`

Return the trainable embedding table tensor.

Returns: List containing table.

### `class Conv2dLayer`

2D spatial convolution layer with He-initialized kernels.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate kernel weights.
- `inCh` (`int`): Number of input channels.
- `outCh` (`int`): Number of output channels.
- `kSize` (`int`): Spatial kernel width and height.
- `stride` (`int`): Convolution stride.
- `pad` (`int`): Zero-padding applied to each spatial side.

```up
import { Conv2dLayer, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = Conv2dLayer(eng, 8, 8, 3, 1, 0)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `Conv2dLayer.init(eng: AutogradEngine, inCh: int, outCh: int, kSize: int, stride: int, pad: int)`

Initialize a Conv2dLayer with square kernel size kSize.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate kernel weights.
- `inCh` (`int`): Number of input channels.
- `outCh` (`int`): Number of output channels.
- `kSize` (`int`): Spatial kernel width and height.
- `stride` (`int`): Convolution stride.
- `pad` (`int`): Zero-padding applied to each spatial side.

#### `Conv2dLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Convolve a 3D [C_in, H, W] activation map with the learned kernel.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Input tensor of shape [inCh, H, W].

Returns: Output feature map of shape [outCh, outH, outW].

#### `Conv2dLayer.params() -> List<Tensor>`

Return the trainable kernel tensor [weight].

Returns: List containing weight.

### `class SimpleCnn`

Minimal convolutional classifier combining Conv2d, ReLU, 2x2 MaxPool2d, and a linear head.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameters.
- `inCh` (`int`): Number of input image channels.
- `h` (`int`): Input height in pixels.
- `w` (`int`): Input width in pixels.
- `numClasses` (`int`): Number of output classification logits.

```up
import { SimpleCnn, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = SimpleCnn(eng, 8, 4, 4, 4)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `SimpleCnn.init(eng: AutogradEngine, inCh: int, h: int, w: int, numClasses: int)`

Initialize a SimpleCnn for inputs of shape [inCh, h, w].

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameters.
- `inCh` (`int`): Number of input image channels.
- `h` (`int`): Input height in pixels.
- `w` (`int`): Input width in pixels.
- `numClasses` (`int`): Number of output classification logits.

#### `SimpleCnn.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Run Conv2d, ReLU, MaxPool2d, flatten, and linear classification on x.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Input tensor of shape [inCh, h, w].

Returns: Logit tensor of shape [1, numClasses].

#### `SimpleCnn.params() -> List<Tensor>`

Return all trainable parameters of the convolution and linear head.

Returns: List of parameter tensors.

### `class RnnLayer`

Elman recurrent neural network layer with tanh hidden state transitions.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameters.
- `inDim` (`int`): Input feature width at each step.
- `hidDim` (`int`): Recurrent hidden state width.

```up
import { RnnLayer, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = RnnLayer(eng, 8, 8)
    res = obj.forwardSeq(eng, [x])
    print(res)
}
```

#### `RnnLayer.init(eng: AutogradEngine, inDim: int, hidDim: int)`

Initialize an RnnLayer with input-to-hidden, hidden-to-hidden, and bias parameters.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameters.
- `inDim` (`int`): Input feature width at each step.
- `hidDim` (`int`): Recurrent hidden state width.

#### `RnnLayer.forwardSeq(eng: AutogradEngine, steps: List<Tensor>) -> Tensor`

Unroll the RNN across a sequence of [1, inDim] step tensors and return the final hidden state.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `steps` (`List<Tensor>`): Sequence of input tensors.

Returns: Final hidden state tensor of shape [1, hidDim].

#### `RnnLayer.params() -> List<Tensor>`

Return trainable parameters [wIh, wHh, bH].

Returns: List of parameter tensors.

### `class LstmLayer`

Long Short-Term Memory recurrent layer with input, forget, cell, and output gates.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameters.
- `inDim` (`int`): Input feature width at each step.
- `hidDim` (`int`): Hidden and cell state width.

```up
import { LstmLayer, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = LstmLayer(eng, 8, 8)
    res = obj.forwardSeq(eng, [x])
    print(res)
}
```

#### `LstmLayer.init(eng: AutogradEngine, inDim: int, hidDim: int)`

Initialize an LstmLayer with unit-initialized forget gate biases.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameters.
- `inDim` (`int`): Input feature width at each step.
- `hidDim` (`int`): Hidden and cell state width.

#### `LstmLayer.forwardSeq(eng: AutogradEngine, steps: List<Tensor>) -> Tensor`

Unroll the LSTM across a sequence of [1, inDim] step tensors and return the final hidden state.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `steps` (`List<Tensor>`): Sequence of input tensors.

Returns: Final hidden state tensor of shape [1, hidDim].

#### `LstmLayer.params() -> List<Tensor>`

Return all 12 trainable gate weight and bias tensors.

Returns: List of parameter tensors.

### `class GruLayer`

Gated Recurrent Unit layer with update, reset, and candidate hidden gates.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameters.
- `inDim` (`int`): Input feature width at each step.
- `hidDim` (`int`): Hidden state width.

```up
import { GruLayer, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = GruLayer(eng, 8, 8)
    res = obj.forwardSeq(eng, [x])
    print(res)
}
```

#### `GruLayer.init(eng: AutogradEngine, inDim: int, hidDim: int)`

Initialize a GruLayer with update, reset, and candidate gate weights.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate parameters.
- `inDim` (`int`): Input feature width at each step.
- `hidDim` (`int`): Hidden state width.

#### `GruLayer.forwardSeq(eng: AutogradEngine, steps: List<Tensor>) -> Tensor`

Unroll the GRU across a sequence of [1, inDim] step tensors and return the final hidden state.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `steps` (`List<Tensor>`): Sequence of input tensors.

Returns: Final hidden state tensor of shape [1, hidDim].

#### `GruLayer.params() -> List<Tensor>`

Return all 9 trainable GRU gate weight and bias tensors.

Returns: List of parameter tensors.

### `class SelfAttentionLayer`

Scaled dot-product self-attention layer with Q, K, V, and output projections.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate projection parameters.
- `dim` (`int`): Model embedding dimension.

```up
import { SelfAttentionLayer, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = SelfAttentionLayer(eng, 8)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `SelfAttentionLayer.init(eng: AutogradEngine, dim: int)`

Initialize a SelfAttentionLayer with square projection matrices of width dim.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate projection parameters.
- `dim` (`int`): Model embedding dimension.

#### `SelfAttentionLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Compute scaled dot-product self-attention over a [seqLen, dim] input tensor.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Sequence activation tensor of shape [seqLen, dim].

Returns: Contextualized output tensor of shape [seqLen, dim].

#### `SelfAttentionLayer.params() -> List<Tensor>`

Return all trainable parameters across Q, K, V, and output projections.

Returns: List of parameter tensors.

### `class TransformerBlock`

Pre-norm Transformer encoder block with self-attention, GELU feed-forward MLP, and residual connections.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate block parameters.
- `dim` (`int`): Model hidden dimension.
- `ffDim` (`int`): Intermediate feed-forward dimension.

```up
import { TransformerBlock, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = TransformerBlock(eng, 8, 8)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `TransformerBlock.init(eng: AutogradEngine, dim: int, ffDim: int)`

Initialize a TransformerBlock with hidden dimension dim and feed-forward width ffDim.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate block parameters.
- `dim` (`int`): Model hidden dimension.
- `ffDim` (`int`): Intermediate feed-forward dimension.

#### `TransformerBlock.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Run pre-norm self-attention and GELU feed-forward sublayers with residual additions.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Sequence tensor of shape [seqLen, dim].

Returns: Transformed sequence tensor of shape [seqLen, dim].

#### `TransformerBlock.params() -> List<Tensor>`

Return all trainable parameters of the block's normalizations, attention, and MLP.

Returns: List of parameter tensors.

### `class BatchNorm1dLayer`

One-dimensional batch normalization layer tracking running mean and variance across batches.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate affine scale and shift tensors.
- `numFeatures` (`int`): Number of feature channels per sample.
- `eps` (`float`): Numerical stability constant added to variance.
- `momentum` (`float`): Exponential moving average weight for running statistics.

```up
import { BatchNorm1dLayer, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = BatchNorm1dLayer(eng, 4, 1e-5, 0.5)
    obj.setTraining(false)
}
```

#### `BatchNorm1dLayer.init(eng: AutogradEngine, numFeatures: int, eps: float, momentum: float)`

Initialize a BatchNorm1dLayer for feature width numFeatures.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate affine scale and shift tensors.
- `numFeatures` (`int`): Number of feature channels per sample.
- `eps` (`float`): Numerical stability constant added to variance.
- `momentum` (`float`): Exponential moving average weight for running statistics.

#### `BatchNorm1dLayer.setTraining(isTraining: bool) -> nil`

Switch the layer between training mode (batch stats) and evaluation mode (running stats).

Parameters:

- `isTraining` (`bool`): True for training mode, false for evaluation mode.

#### `BatchNorm1dLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Normalize a 2D [batch, numFeatures] tensor and apply learned affine scale and shift.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Input tensor of shape [batch, numFeatures].

Returns: Normalized tensor of shape [batch, numFeatures].

#### `BatchNorm1dLayer.params() -> List<Tensor>`

Return affine scale and shift parameters of the BatchNorm1dLayer.

Returns: List containing gamma and beta tensors.

### `class DropoutLayer`

Inverted dropout regularization layer with train and evaluation modes.

Parameters:

- `prob` (`float`): Fraction of activations zeroed during training.

```up
import { DropoutLayer } from up.ml

func main() {
    obj = DropoutLayer(0.1)
    obj.setTraining(false)
}
```

#### `DropoutLayer.init(prob: float)`

Initialize a DropoutLayer with drop probability prob in [0, 1).

Parameters:

- `prob` (`float`): Fraction of activations zeroed during training.

#### `DropoutLayer.setTraining(isTraining: bool) -> nil`

Toggle training mode (active dropout) versus evaluation mode (identity pass-through).

Parameters:

- `isTraining` (`bool`): True to drop activations, false for deterministic inference.

#### `DropoutLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Apply inverted dropout mask to x during training or return x unchanged in eval mode.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine providing PRNG and element-wise multiplication.
- `x` (`Tensor`): Input tensor.

Returns: Regularized tensor of matching shape.

### `class Conv1dLayer`

One-dimensional sequence convolution layer backed by autograd Conv2d with height 1.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate kernel weights.
- `inCh` (`int`): Number of input channels.
- `outCh` (`int`): Number of output channels.
- `kernelSize` (`int`): Width of the 1D convolution kernel.
- `stride` (`int`): Step size along the sequence dimension.
- `pad` (`int`): Zero padding applied to both sides of the sequence.

```up
import { Conv1dLayer, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = Conv1dLayer(eng, 8, 8, 3, 1, 0)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `Conv1dLayer.init(eng: AutogradEngine, inCh: int, outCh: int, kernelSize: int, stride: int, pad: int)`

Initialize a Conv1dLayer with Xavier-scaled 1D kernel weights.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate kernel weights.
- `inCh` (`int`): Number of input channels.
- `outCh` (`int`): Number of output channels.
- `kernelSize` (`int`): Width of the 1D convolution kernel.
- `stride` (`int`): Step size along the sequence dimension.
- `pad` (`int`): Zero padding applied to both sides of the sequence.

#### `Conv1dLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Apply 1D convolution to an input tensor of shape [inCh, seqLen].

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Input tensor of shape [inCh, seqLen].

Returns: Output tensor of shape [outCh, outLen].

#### `Conv1dLayer.params() -> List<Tensor>`

Return the trainable kernel weight tensor of the Conv1dLayer.

Returns: List containing the kernel weight tensor.

### `class MultiHeadAttentionLayer`

Multi-head scaled dot-product attention layer with optional causal masking.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate projection parameters.
- `dim` (`int`): Total embedding dimension (must be divisible by numHeads).
- `numHeads` (`int`): Number of parallel attention heads.

```up
import { MultiHeadAttentionLayer, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = MultiHeadAttentionLayer(eng, 8, 4)
    res = obj.forward(eng, x, true)
    print(res)
}
```

#### `MultiHeadAttentionLayer.init(eng: AutogradEngine, dim: int, numHeads: int)`

Initialize a MultiHeadAttentionLayer with model width dim split across numHeads heads.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate projection parameters.
- `dim` (`int`): Total embedding dimension (must be divisible by numHeads).
- `numHeads` (`int`): Number of parallel attention heads.

#### `MultiHeadAttentionLayer.forward(eng: AutogradEngine, x: Tensor, causal: bool) -> Tensor`

Run multi-head attention over a [seqLen, dim] sequence tensor with optional causal mask.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Input sequence tensor of shape [seqLen, dim].
- `causal` (`bool`): When true, masks future positions so token t only attends to <= t.

Returns: Output tensor of shape [seqLen, dim].

#### `MultiHeadAttentionLayer.params() -> List<Tensor>`

Return all trainable projection parameters across Q, K, V, and output layers.

Returns: List of parameter tensors.

### `class SwiGluLayer`

Gated SwiGLU feed-forward block computing down(silu(gate(x)) * up(x)).

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate projection parameters.
- `dim` (`int`): Input and output feature dimension.
- `hiddenDim` (`int`): Intermediate gated projection width.

```up
import { SwiGluLayer, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = SwiGluLayer(eng, 8, 8)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `SwiGluLayer.init(eng: AutogradEngine, dim: int, hiddenDim: int)`

Initialize a SwiGluLayer with model width dim and intermediate width hiddenDim.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate projection parameters.
- `dim` (`int`): Input and output feature dimension.
- `hiddenDim` (`int`): Intermediate gated projection width.

#### `SwiGluLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Apply gated SwiGLU transformation to input tensor x of shape [batch, dim].

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording operations.
- `x` (`Tensor`): Input tensor of shape [batch, dim].

Returns: Output tensor of shape [batch, dim].

#### `SwiGluLayer.params() -> List<Tensor>`

Return all trainable parameters across gate, up, and down projections.

Returns: List of parameter tensors.

## Legacy Optimizers & Schedules {#optim}

Source: `src/optim.up`. Tape-engine SgdOptimizer, RmsPropOptimizer, AdamWOptimizer, clipGradNorm/clipGradValue, and schedulers.

```up
import { AutogradEngine, deviceCpu, LinearLayer, AdamWOptimizer, clipGradNorm } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    fc = LinearLayer(eng, 4, 2)
    opt = AdamWOptimizer(fc.params(), 0.01, 0.9, 0.999, 1e-8, 0.01)
    loss = eng.mean(fc.forward(eng, eng.randnTensor([2, 4], 0.5, false)))
    eng.backward(loss)
    _ = clipGradNorm(fc.params(), 1.0)
    opt.step()
    print("loss:", loss.item())
}
```

### `func clipGradNorm(params: List<Tensor>, maxNorm: float) -> float`

Clip the global L2 norm of parameter gradients in place when it exceeds maxNorm, sanitizing NaN/Inf and avoiding float64 square overflow.

Parameters:

- `params` (`List<Tensor>`): List of trainable Tensor parameters.
- `maxNorm` (`float`): Maximum allowed L2 gradient norm.

Returns: Unclipped global L2 gradient norm before scaling (after non-finite sanitization).

```up
import { AutogradEngine, clipGradNorm, deviceCpu } from up.ml
func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    w = eng.makeTensor([2], [1.0, 2.0], true)
    w.grad = [3.0, 4.0]
    norm = clipGradNorm([w], 1.0)
    print("norm=" + formatFloat(norm, 2))
}
```

### `class SgdOptimizer`

Stochastic Gradient Descent optimizer with optional momentum and L2 weight decay.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors.
- `lr` (`float`): Learning rate.
- `momentum` (`float`): Momentum factor in [0, 1).
- `weightDecay` (`float`): L2 weight decay coefficient.

```up
import { SgdOptimizer } from up.ml

func main() {
    obj = SgdOptimizer([x], 0.001, 0.5, 0.5)
    obj.zeroGrad()
}
```

#### `SgdOptimizer.init(params: List<Tensor>, lr: float, momentum: float, weightDecay: float)`

Initialize an SgdOptimizer with velocity buffers matching each parameter tensor.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors.
- `lr` (`float`): Learning rate.
- `momentum` (`float`): Momentum factor in [0, 1).
- `weightDecay` (`float`): L2 weight decay coefficient.

#### `SgdOptimizer.zeroGrad() -> nil`

Reset gradient buffers of all managed parameters to zero.

#### `SgdOptimizer.step() -> nil`

Apply one SGD update step using accumulated gradients and momentum buffers.

### `func fusedSgdStep(param: List<float>, grads: List<float>, velocity: List<float>, lr: float, momentum: float = 0.0, weightDecay: float = 0.0) -> nil`

Apply a single fused SGD step with momentum and L2 weight decay directly to flat parameter, gradient, and velocity buffers.

Parameters:

- `param` (`List<float>`): Parameter value buffer updated in place.
- `grads` (`List<float>`): Gradient buffer matching param length.
- `velocity` (`List<float>`): Momentum velocity buffer updated in place.
- `lr` (`float`): Learning rate.
- `momentum` (`float`): Momentum factor in [0, 1).
- `weightDecay` (`float`): L2 weight decay coefficient.

```up
import { fusedSgdStep } from up.ml

func main() {
    fusedSgdStep([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 0.001, 0.0, 0.0)
}
```

### `func fusedAdamWStep(param: List<float>, grads: List<float>, m: List<float>, v: List<float>, stepNum: int, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weightDecay: float = 0.01) -> nil`

Apply a single fused bias-corrected AdamW step directly to flat parameter, gradient, and moment buffers.

Parameters:

- `param` (`List<float>`): Parameter value buffer updated in place.
- `grads` (`List<float>`): Gradient buffer matching param length.
- `m` (`List<float>`): First-moment buffer updated in place.
- `v` (`List<float>`): Second-moment buffer updated in place.
- `stepNum` (`int`): 1-based optimization step index used for bias correction.
- `lr` (`float`): Learning rate.
- `beta1` (`float`): First-moment exponential decay rate (default 0.9).
- `beta2` (`float`): Second-moment exponential decay rate (default 0.999).
- `eps` (`float`): Numerical stability constant (default 1e-8).
- `weightDecay` (`float`): Decoupled weight decay coefficient (default 0.01).

```up
import { fusedAdamWStep } from up.ml

func main() {
    fusedAdamWStep([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 4, 0.001, 0.9, 0.999, 1e-8, 0.01)
}
```

### `class AdamWOptimizer`

AdamW optimizer with bias-corrected first and second moment estimates and decoupled weight decay.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors.
- `lr` (`float`): Learning rate.
- `beta1` (`float`): Exponential decay rate for the first moment estimate.
- `beta2` (`float`): Exponential decay rate for the second moment estimate.
- `eps` (`float`): Numerical stability constant added to the denominator.
- `weightDecay` (`float`): Decoupled weight decay coefficient.

```up
import { AdamWOptimizer } from up.ml

func main() {
    obj = AdamWOptimizer([x], 0.001, 0.1, 0.1, 1e-5, 0.5)
    obj.zeroGrad()
}
```

#### `AdamWOptimizer.init(params: List<Tensor>, lr: float, beta1: float, beta2: float, eps: float, weightDecay: float)`

Initialize an AdamWOptimizer with zero-filled moment buffers for every parameter tensor.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors.
- `lr` (`float`): Learning rate.
- `beta1` (`float`): Exponential decay rate for the first moment estimate.
- `beta2` (`float`): Exponential decay rate for the second moment estimate.
- `eps` (`float`): Numerical stability constant added to the denominator.
- `weightDecay` (`float`): Decoupled weight decay coefficient.

#### `AdamWOptimizer.zeroGrad() -> nil`

Reset gradient buffers of all managed parameters to zero.

#### `AdamWOptimizer.step() -> nil`

Apply one bias-corrected AdamW parameter update step.

### `func cosineWarmupLr(step: int, warmupSteps: int, totalSteps: int, maxLr: float, minLr: float) -> float`

Compute the learning rate at a given step under linear warmup followed by cosine decay.

Parameters:

- `step` (`int`): Current zero-based optimization step.
- `warmupSteps` (`int`): Number of linear warmup steps.
- `totalSteps` (`int`): Total scheduled training steps.
- `maxLr` (`float`): Peak learning rate reached at the end of warmup.
- `minLr` (`float`): Floor learning rate reached at totalSteps.

Returns: Scheduled learning rate for step.

```up
import { cosineWarmupLr } from up.ml
func main() {
    lr = cosineWarmupLr(100, 50, 1000, 3e-4, 1e-5)
    print("lr=" + formatFloat(lr, 6))
}
```

### `class CosineAnnealingScheduler`

Stateful cosine annealing learning rate scheduler with optional linear warmup.

Parameters:

- `warmupSteps` (`int`): Linear warmup duration in steps.
- `totalSteps` (`int`): Total optimization steps until minLr is reached.
- `maxLr` (`float`): Peak learning rate after warmup.
- `minLr` (`float`): Minimum floor learning rate.

```up
import { CosineAnnealingScheduler } from up.ml

func main() {
    obj = CosineAnnealingScheduler(4, 4, 0.001, 0.001)
    res = obj.step()
    print(res)
}
```

#### `CosineAnnealingScheduler.init(warmupSteps: int, totalSteps: int, maxLr: float, minLr: float)`

Initialize a CosineAnnealingScheduler starting at step 0.

Parameters:

- `warmupSteps` (`int`): Linear warmup duration in steps.
- `totalSteps` (`int`): Total optimization steps until minLr is reached.
- `maxLr` (`float`): Peak learning rate after warmup.
- `minLr` (`float`): Minimum floor learning rate.

#### `CosineAnnealingScheduler.step() -> float`

Advance the scheduler by one step and return the updated learning rate.

Returns: Learning rate for the current step.

#### `CosineAnnealingScheduler.stepAdamW(opt: AdamWOptimizer) -> float`

Apply the next scheduled learning rate directly to an AdamWOptimizer.

Parameters:

- `opt` (`AdamWOptimizer`): Target AdamWOptimizer instance.

Returns: Updated learning rate applied to opt.

### `class StepLrScheduler`

Step-decay learning rate scheduler that multiplies the base rate by gamma every stepSize epochs.

Parameters:

- `baseLr` (`float`): Initial learning rate at epoch 0.
- `stepSize` (`int`): Number of epochs between decay events.
- `gamma` (`float`): Multiplicative decay factor in (0, 1].

```up
import { StepLrScheduler } from up.ml

func main() {
    obj = StepLrScheduler(0.001, 4, 1.0)
    res = obj.step()
    print(res)
}
```

#### `StepLrScheduler.init(baseLr: float, stepSize: int, gamma: float)`

Initialize a StepLrScheduler with multiplicative decay factor gamma.

Parameters:

- `baseLr` (`float`): Initial learning rate at epoch 0.
- `stepSize` (`int`): Number of epochs between decay events.
- `gamma` (`float`): Multiplicative decay factor in (0, 1].

#### `StepLrScheduler.step() -> float`

Return the learning rate for the current epoch and increment the epoch counter.

Returns: Decayed learning rate.

### `func clipGradValue(params: List<Tensor>, clipValue: float) -> int`

Clamp every element of parameter gradients into [-clipValue, +clipValue] in place, zeroing NaN entries.

Parameters:

- `params` (`List<Tensor>`): List of trainable Tensor parameters.
- `clipValue` (`float`): Positive upper bound on each scalar gradient magnitude.

Returns: Total number of gradient elements clamped or sanitized.

```up
import { clipGradValue } from up.ml

func main() {
    out = clipGradValue([x], 0.5)
    print(out)
}
```

### `class RmsPropOptimizer`

RMSprop optimizer with exponential moving average of squared gradients, optional momentum, and weight decay.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors.
- `lr` (`float`): Learning rate.
- `alpha` (`float`): Smoothing constant in [0, 1) (typically 0.99).
- `eps` (`float`): Stability constant added to the denominator.
- `momentum` (`float`): Momentum factor in [0, 1).
- `weightDecay` (`float`): L2 weight decay coefficient.

```up
import { RmsPropOptimizer } from up.ml

func main() {
    obj = RmsPropOptimizer([x], 0.001, 0.99, 1e-8, 0.0, 0.0)
    obj.zeroGrad()
}
```

#### `RmsPropOptimizer.init(params: List<Tensor>, lr: float, alpha: float = 0.99, eps: float = 1e-8, momentum: float = 0.0, weightDecay: float = 0.0)`

Initialize an RmsPropOptimizer with zeroed squared-gradient and momentum buffers.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors.
- `lr` (`float`): Learning rate.
- `alpha` (`float`): Smoothing constant in [0, 1) (typically 0.99).
- `eps` (`float`): Stability constant added to the denominator.
- `momentum` (`float`): Momentum factor in [0, 1).
- `weightDecay` (`float`): L2 weight decay coefficient.

#### `RmsPropOptimizer.zeroGrad() -> nil`

Reset gradient buffers of all managed parameters to zero.

#### `RmsPropOptimizer.step() -> nil`

Apply one RMSprop update step across all managed parameters.

### `class OneCycleLrScheduler`

OneCycleLR scheduler implementing super-convergence warmup from initialLr to maxLr followed by cosine annealing to minLr.

Parameters:

- `maxLr` (`float`): Peak learning rate reached at pctStart * totalSteps.
- `totalSteps` (`int`): Total training steps in the cycle.
- `pctStart` (`float`): Fraction of totalSteps spent ramping up (typically 0.3).
- `divFactor` (`float`): Initial LR divisor (initialLr = maxLr / divFactor).
- `finalDivFactor` (`float`): Final LR divisor (minLr = initialLr / finalDivFactor).

```up
import { OneCycleLrScheduler } from up.ml

func main() {
    obj = OneCycleLrScheduler(0.001, 4, 0.3, 25.0, 1000.0)
    res = obj.step()
    print(res)
}
```

#### `OneCycleLrScheduler.init(maxLr: float, totalSteps: int, pctStart: float = 0.3, divFactor: float = 25.0, finalDivFactor: float = 1000.0)`

Initialize a OneCycleLrScheduler.

Parameters:

- `maxLr` (`float`): Peak learning rate reached at pctStart * totalSteps.
- `totalSteps` (`int`): Total training steps in the cycle.
- `pctStart` (`float`): Fraction of totalSteps spent ramping up (typically 0.3).
- `divFactor` (`float`): Initial LR divisor (initialLr = maxLr / divFactor).
- `finalDivFactor` (`float`): Final LR divisor (minLr = initialLr / finalDivFactor).

#### `OneCycleLrScheduler.step() -> float`

Advance one step and return the scheduled OneCycle learning rate.

Returns: Current step learning rate.

#### `OneCycleLrScheduler.stepAdamW(opt: AdamWOptimizer) -> float`

Apply the next OneCycle learning rate to an AdamWOptimizer.

Parameters:

- `opt` (`AdamWOptimizer`): Target AdamWOptimizer instance.

Returns: Applied learning rate.

### `class ReduceLrOnPlateau`

Validation-driven learning rate scheduler that multiplies LR by factor when a monitored metric plateaus.

Parameters:

- `initialLr` (`float`): Starting learning rate.
- `factor` (`float`): Multiplicative LR reduction factor in (0, 1).
- `patience` (`int`): Number of non-improving epochs before reducing LR.
- `minLr` (`float`): Lower bound floor for the learning rate.
- `minimize` (`bool`): True when lower metric values are better (for example validation loss).

```up
import { ReduceLrOnPlateau } from up.ml

func main() {
    obj = ReduceLrOnPlateau(0.001, 0.5, 3, 1e-6, true)
    res = obj.observe(0.5)
    print(res)
}
```

#### `ReduceLrOnPlateau.init(initialLr: float, factor: float = 0.5, patience: int = 3, minLr: float = 1e-6, minimize: bool = true)`

Initialize a ReduceLrOnPlateau scheduler.

Parameters:

- `initialLr` (`float`): Starting learning rate.
- `factor` (`float`): Multiplicative LR reduction factor in (0, 1).
- `patience` (`int`): Number of non-improving epochs before reducing LR.
- `minLr` (`float`): Lower bound floor for the learning rate.
- `minimize` (`bool`): True when lower metric values are better (for example validation loss).

#### `ReduceLrOnPlateau.observe(metric: float) -> float`

Observe the latest validation metric and decay the learning rate if no improvement occurs for patience epochs.

Parameters:

- `metric` (`float`): Latest monitored validation metric.

Returns: Current (possibly reduced) learning rate.

### `class ExponentialLrScheduler`

Exponential decay learning rate scheduler multiplying lr by gamma every step.

Parameters:

- `baseLr` (`float`): Starting learning rate at step 0.
- `gamma` (`float`): Multiplicative decay factor applied per step.

```up
import { ExponentialLrScheduler } from up.ml

func main() {
    obj = ExponentialLrScheduler(0.001, 1.0)
    res = obj.step()
    print(res)
}
```

#### `ExponentialLrScheduler.init(baseLr: float, gamma: float)`

Initialize an ExponentialLrScheduler.

Parameters:

- `baseLr` (`float`): Starting learning rate at step 0.
- `gamma` (`float`): Multiplicative decay factor applied per step.

#### `ExponentialLrScheduler.step() -> float`

Advance by one step and return baseLr * gamma^step.

Returns: Decayed learning rate.

## Training Utilities, Init & Checkpointing {#training}

Source: `src/training.up`. Xavier/Kaiming nn.init, finite-difference gradcheck, safetensors StateDict, EarlyStopping, ModelEma, AMP GradScaler, TensorDataset, WeightedRandomSampler, and StepProfiler.

```up
import { Linear, EarlyStopping, ModelEma } from up.ml

func main() {
    fc = Linear(8, 4, true, 1)
    ema = ModelEma(fc.parameters(), 0.999)
    es = EarlyStopping(5, 1e-4, true)
    ema.update(fc.parameters())
    print("should stop:", es.observe(0.42))
}
```

### `func calculateFanInAndFanOut(t: Tensor) -> List<int>`

Compute (fanIn, fanOut) receptive field dimensions for a weight tensor.

Parameters:

- `t` (`Tensor`): Target parameter tensor of rank >= 1.

Returns: 2 element list [fanIn, fanOut].

```up
import { calculateFanInAndFanOut, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = calculateFanInAndFanOut(x)
    print(out)
}
```

### `func initXavierUniform(eng: AutogradEngine, t: Tensor, gain: float = 1.0) -> nil`

Fill tensor in place with Xavier (Glorot) uniform values U(-a, a), where a = gain * sqrt(6 / (fanIn + fanOut)).

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine providing deterministic PRNG state.
- `t` (`Tensor`): Target tensor to initialize in place.
- `gain` (`float`): Activation gain factor (1.0 for linear/sigmoid, sqrt(2) for ReLU, 5/3 for tanh).

```up
import { initXavierUniform, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = randn([2, 4], 1, 0.5, true)
    initXavierUniform(eng, x, 1.0)
}
```

### `func initXavierNormal(eng: AutogradEngine, t: Tensor, gain: float = 1.0) -> nil`

Fill tensor in place with Xavier (Glorot) normal values N(0, std^2), where std = gain * sqrt(2 / (fanIn + fanOut)).

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine providing deterministic PRNG state.
- `t` (`Tensor`): Target tensor to initialize in place.
- `gain` (`float`): Activation gain factor.

```up
import { initXavierNormal, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = randn([2, 4], 1, 0.5, true)
    initXavierNormal(eng, x, 1.0)
}
```

### `func initKaimingUniform(eng: AutogradEngine, t: Tensor, negativeSlope: float = 0.0) -> nil`

Fill tensor in place with Kaiming (He) uniform values U(-b, b), where b = sqrt(6 / ((1 + a^2) * fanIn)).

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine providing deterministic PRNG state.
- `t` (`Tensor`): Target tensor to initialize in place.
- `negativeSlope` (`float`): Negative slope a of the following LeakyReLU (0.0 for standard ReLU).

```up
import { initKaimingUniform, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = randn([2, 4], 1, 0.5, true)
    initKaimingUniform(eng, x, 0.0)
}
```

### `func initKaimingNormal(eng: AutogradEngine, t: Tensor, negativeSlope: float = 0.0) -> nil`

Fill tensor in place with Kaiming (He) normal values N(0, std^2), where std = sqrt(2 / ((1 + a^2) * fanIn)).

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine providing deterministic PRNG state.
- `t` (`Tensor`): Target tensor to initialize in place.
- `negativeSlope` (`float`): Negative slope a of the following LeakyReLU (0.0 for standard ReLU).

```up
import { initKaimingNormal, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = randn([2, 4], 1, 0.5, true)
    initKaimingNormal(eng, x, 0.0)
}
```

### `func initConstant(t: Tensor, value: float) -> nil`

Fill every element of tensor t in place with a constant scalar value.

Parameters:

- `t` (`Tensor`): Target tensor to initialize in place.
- `value` (`float`): Scalar fill value.

```up
import { initConstant, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    initConstant(x, 0.5)
}
```

### `class GradCheckReport`

Result summary returned by numericalGradCheck comparing analytical autograd against central finite differences.

Parameters:

- `passed` (`bool`): True when every element satisfies the absolute/relative tolerance.
- `maxAbsError` (`float`): Maximum absolute difference |grad_analytic - grad_numeric|.
- `maxRelError` (`float`): Maximum relative difference across all checked elements.
- `checkedElements` (`int`): Number of scalar input elements verified.

```up
import { GradCheckReport } from up.ml

func main() {
    obj = GradCheckReport(false, 0.5, 0.5, 3)
    print(obj)
}
```

#### `GradCheckReport.init(passed: bool, maxAbsError: float, maxRelError: float, checkedElements: int)`

Initialize a GradCheckReport.

Parameters:

- `passed` (`bool`): True when every element satisfies the absolute/relative tolerance.
- `maxAbsError` (`float`): Maximum absolute difference |grad_analytic - grad_numeric|.
- `maxRelError` (`float`): Maximum relative difference across all checked elements.
- `checkedElements` (`int`): Number of scalar input elements verified.

### `func numericalGradCheck(eng: AutogradEngine, input: Tensor, lossFn: func(AutogradEngine, Tensor) -> Tensor, eps: float = 1e-4, tol: float = 1e-3) -> GradCheckReport`

Verify analytical autograd gradients against central finite differences (f(x+eps) - f(x-eps)) / (2*eps).

Parameters:

- `eng`: AutogradEngine used for forward and backward passes.
- `input`: Leaf input tensor with requiresGrad=true.
- `lossFn`: Scalar loss closure accepting (eng, input) and returning a [1] scalar loss Tensor.
- `eps`: Finite-difference perturbation step (default 1e-4).
- `tol`: Maximum allowed error tolerance (default 1e-3).

Returns: GradCheckReport containing pass status and maximum absolute/relative errors.

```up
import { numericalGradCheck } from up.ml

func main() {
    numericalGradCheck()
}
```

### `class StateDict`

Named parameter registry providing state dictionary save and load semantics backed by safetensors files.

```up
import { StateDict, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = StateDict()
    obj.set("demo", x)
}
```

#### `StateDict.init()`

Initialize an empty StateDict registry.

#### `StateDict.set(name: str, t: Tensor) -> nil`

Register or overwrite a named parameter tensor in this StateDict.

Parameters:

- `name` (`str`): Canonical parameter key (for example "fc1.weight").
- `t` (`Tensor`): Parameter tensor reference.

#### `StateDict.has(name: str) -> bool`

Return true when key exists in this StateDict.

Parameters:

- `name` (`str`): Parameter key name.

Returns: True if registered.

#### `StateDict.keys() -> List<str>`

Return a copy of all registered parameter key names.

Returns: List of parameter names in insertion order.

#### `StateDict.saveSafetensors(path: str) -> int`

Save all registered tensors to a standard F32 .safetensors file.

Parameters:

- `path` (`str`): Destination .safetensors file path.

Returns: Number of bytes written to disk.

#### `StateDict.loadSafetensors(path: str) -> int`

Load matching tensor data from a .safetensors checkpoint in place into registered tensors.

Parameters:

- `path` (`str`): Source .safetensors file path.

Returns: Number of tensors restored.

### `class EarlyStopping`

Early stopping monitor that halts training after patience consecutive epochs without validation improvement.

Parameters:

- `patience` (`int`): Number of non-improving epochs allowed before stopping.
- `minDelta` (`float`): Minimum improvement required to reset the patience counter.
- `minimize` (`bool`): True when smaller metric values are better (for example validation loss).

```up
import { EarlyStopping } from up.ml

func main() {
    obj = EarlyStopping(5, 0.0, true)
    res = obj.observe(0.5)
    print(res)
}
```

#### `EarlyStopping.init(patience: int = 5, minDelta: float = 0.0, minimize: bool = true)`

Initialize an EarlyStopping monitor.

Parameters:

- `patience` (`int`): Number of non-improving epochs allowed before stopping.
- `minDelta` (`float`): Minimum improvement required to reset the patience counter.
- `minimize` (`bool`): True when smaller metric values are better (for example validation loss).

#### `EarlyStopping.observe(score: float) -> bool`

Observe the latest validation score and return true if training should stop.

Parameters:

- `score` (`float`): Current epoch validation metric.

Returns: True when patience has been exhausted.

### `class ModelEma`

Exponential Moving Average (EMA) shadow weights tracker for smoother evaluation and distillation.

Parameters:

- `params` (`List<Tensor>`): List of trainable model parameter tensors.
- `decay` (`float`): Exponential decay factor in (0, 1) (typically 0.99 to 0.9999).

```up
import { ModelEma } from up.ml

func main() {
    obj = ModelEma([x], 0.995)
    obj.update([x])
}
```

#### `ModelEma.init(params: List<Tensor>, decay: float = 0.995)`

Initialize ModelEma shadow buffers by cloning the current parameter values.

Parameters:

- `params` (`List<Tensor>`): List of trainable model parameter tensors.
- `decay` (`float`): Exponential decay factor in (0, 1) (typically 0.99 to 0.9999).

#### `ModelEma.update(params: List<Tensor>) -> nil`

Update EMA shadow weights: shadow = decay * shadow + (1 - decay) * param.

Parameters:

- `params` (`List<Tensor>`): Trainable model parameter tensors matching init order.

#### `ModelEma.applyTo(params: List<Tensor>) -> nil`

Swap EMA shadow weights into params for evaluation while saving originals in backup.

Parameters:

- `params` (`List<Tensor>`): Target model parameter tensors.

#### `ModelEma.restore(params: List<Tensor>) -> nil`

Restore original training weights previously saved by applyTo.

Parameters:

- `params` (`List<Tensor>`): Target model parameter tensors.

### `class GradScaler`

Dynamic loss scaler for Automatic Mixed Precision (AMP) training.

Parameters:

- `initScale` (`float`): Initial multiplicative loss scale (for example 65536.0).
- `growthFactor` (`float`): Multiplier applied after growthInterval overflow-free steps.
- `backoffFactor` (`float`): Multiplier applied when non-finite or overflowing gradients occur.
- `growthInterval` (`int`): Consecutive clean steps required before growing scale.

```up
import { GradScaler, randn, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = randn([2, 4], 1)
    obj = GradScaler(65536.0, 2.0, 0.5, 2000)
    res = obj.scaleLoss(eng, x)
    print(res)
}
```

#### `GradScaler.init(initScale: float = 65536.0, growthFactor: float = 2.0, backoffFactor: float = 0.5, growthInterval: int = 2000)`

Initialize a GradScaler with dynamic overflow backoff and periodic scale growth.

Parameters:

- `initScale` (`float`): Initial multiplicative loss scale (for example 65536.0).
- `growthFactor` (`float`): Multiplier applied after growthInterval overflow-free steps.
- `backoffFactor` (`float`): Multiplier applied when non-finite or overflowing gradients occur.
- `growthInterval` (`int`): Consecutive clean steps required before growing scale.

#### `GradScaler.scaleLoss(eng: AutogradEngine, loss: Tensor) -> Tensor`

Multiply a scalar loss tensor by the current dynamic scale factor on the autograd tape.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine instance.
- `loss` (`Tensor`): Unscaled scalar loss tensor.

Returns: Scaled scalar loss tensor ready for eng.backward.

#### `GradScaler.unscaleAndCheck(params: List<Tensor>) -> bool`

Unscale parameter gradients by 1/scale and check for NaN/Inf overflow.

Parameters:

- `params` (`List<Tensor>`): Trainable parameter tensors after backward.

Returns: True when gradients are finite and safe for opt.step(); false if step should be skipped.

#### `GradScaler.update(stepValid: bool) -> nil`

Update the dynamic loss scale factor based on whether the step was finite.

Parameters:

- `stepValid` (`bool`): True if unscaleAndCheck reported finite gradients; false on overflow.

### `class TensorDataset`

Paired feature/target tensor dataset supporting indexed mini-batch slicing.

Parameters:

- `features` (`List<List<float>>`): Feature rows of shape [numSamples, featureDim].
- `targets` (`List<List<float>>`): Target rows of shape [numSamples, targetDim].

```up
import { TensorDataset } from up.ml

func main() {
    obj = TensorDataset([], [])
    res = obj.size()
    print(res)
}
```

#### `TensorDataset.init(features: List<List<float>>, targets: List<List<float>>)`

Initialize a TensorDataset from row-aligned feature and target sample lists.

Parameters:

- `features` (`List<List<float>>`): Feature rows of shape [numSamples, featureDim].
- `targets` (`List<List<float>>`): Target rows of shape [numSamples, targetDim].

#### `TensorDataset.size() -> int`

Return total number of samples in the dataset.

Returns: Sample count.

#### `TensorDataset.batchFeatures(eng: AutogradEngine, indices: List<int>) -> Tensor`

Materialize a mini-batch of feature rows into a 2D Tensor.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate the tensor.
- `indices` (`List<int>`): Sample indices to collate.

Returns: 2D feature Tensor of shape [len(indices), featureDim].

#### `TensorDataset.batchTargets(eng: AutogradEngine, indices: List<int>) -> Tensor`

Materialize a mini-batch of target rows into a 2D Tensor.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate the tensor.
- `indices` (`List<int>`): Sample indices to collate.

Returns: 2D target Tensor of shape [len(indices), targetDim].

### `class WeightedRandomSampler`

Multinomial sampler drawing dataset indices proportional to per-sample weights.

Parameters:

- `weights` (`List<float>`): Positive sampling weights for each sample.
- `seed` (`int`): Deterministic PRNG seed.

```up
import { WeightedRandomSampler } from up.ml

func main() {
    obj = WeightedRandomSampler([0.1, 0.2, 0.3, 0.4], 42)
    res = obj.sample(4)
    print(res)
}
```

#### `WeightedRandomSampler.init(weights: List<float>, seed: int = 42)`

Initialize a WeightedRandomSampler from non-negative per-sample weights.

Parameters:

- `weights` (`List<float>`): Positive sampling weights for each sample.
- `seed` (`int`): Deterministic PRNG seed.

#### `WeightedRandomSampler.sample(numSamples: int) -> List<int>`

Draw numSamples indices with replacement according to the normalized weight CDF.

Parameters:

- `numSamples` (`int`): Number of indices to draw.

Returns: Sampled dataset indices.

### `class StepProfiler`

Lightweight per-phase training profiler recording cumulative milliseconds and call counts.

```up
import { StepProfiler } from up.ml

func main() {
    obj = StepProfiler()
    res = obj.slotOf("demo")
    print(res)
}
```

#### `StepProfiler.init()`

Initialize an empty StepProfiler.

#### `StepProfiler.slotOf(name: str) -> int`

Find or create the index slot for a named profiling phase.

Parameters:

- `name` (`str`): Phase label (for example "forward", "backward", "optim").

Returns: Internal slot index.

#### `StepProfiler.begin(name: str) -> nil`

Mark the start timestamp of a named phase.

Parameters:

- `name` (`str`): Phase label.

#### `StepProfiler.end(name: str) -> int`

Mark the end timestamp of a named phase and accumulate elapsed milliseconds.

Parameters:

- `name` (`str`): Phase label previously passed to begin.

Returns: Elapsed milliseconds for this call.

#### `StepProfiler.totalMs(name: str) -> int`

Return total accumulated milliseconds for a named phase.

Parameters:

- `name` (`str`): Phase label.

Returns: Total milliseconds recorded.

#### `StepProfiler.report() -> str`

Render a compact tabular timing summary across all recorded phases.

Returns: Multi-line profiling summary string.

## LLM Inference {#llm}

Source: `src/llm.up`. Llama, Qwen2/2.5/3, and Gemma2/3 decoder architectures with RoPE, GQA, SwiGLU/GeGLU, KV-Cache, and BF16 runner.

```up
import { llamaConfig, LlmModel, llmGenerateGreedy, deviceCpu } from up.ml

func main() {
    cfg = llamaConfig(64, 32, 64, 1, 4, 2)
    model = LlmModel(cfg, deviceCpu(), 42)
    tokens = llmGenerateGreedy(model, [1, 5, 9], 4)
    print("Generated tokens:", len(tokens))
}
```

### `class LlmConfig`

Hyperparameter configuration for Llama, Qwen2/2.5/3, and Gemma2/3 transformer models.

Parameters:

- `arch` (`str`): Architecture family name ("llama", "qwen2", "qwen3", or "gemma3").
- `vocabSize` (`int`): Vocabulary size.
- `hiddenSize` (`int`): Transformer residual stream dimension.
- `intermediateSize` (`int`): MLP gate/up intermediate dimension.
- `numLayers` (`int`): Number of transformer decoder layers.
- `numHeads` (`int`): Number of query attention heads.
- `numKvHeads` (`int`): Number of key/value heads for Grouped-Query Attention.

```up
import { LlmConfig } from up.ml

func main() {
    obj = LlmConfig("sample", 4, 8, 8, 4, 4, 4)
    print(obj)
}
```

#### `LlmConfig.init(arch: str, vocabSize: int, hiddenSize: int, intermediateSize: int, numLayers: int, numHeads: int, numKvHeads: int)`

Construct an LlmConfig with core transformer dimensions and architecture defaults.

Parameters:

- `arch` (`str`): Architecture family name ("llama", "qwen2", "qwen3", or "gemma3").
- `vocabSize` (`int`): Vocabulary size.
- `hiddenSize` (`int`): Transformer residual stream dimension.
- `intermediateSize` (`int`): MLP gate/up intermediate dimension.
- `numLayers` (`int`): Number of transformer decoder layers.
- `numHeads` (`int`): Number of query attention heads.
- `numKvHeads` (`int`): Number of key/value heads for Grouped-Query Attention.

### `func llamaConfig(vocab: int, hidden: int, inter: int, layers: int, heads: int, kvHeads: int) -> LlmConfig`

Build a Llama 3 style LlmConfig with RoPE theta 500000 and SwiGLU MLP.

Parameters:

- `vocab` (`int`): Vocabulary size.
- `hidden` (`int`): Hidden dimension.
- `inter` (`int`): MLP intermediate dimension.
- `layers` (`int`): Number of decoder layers.
- `heads` (`int`): Number of query heads.
- `kvHeads` (`int`): Number of key/value heads.

Returns: Configured Llama LlmConfig.

```up
import { llamaConfig } from up.ml

func main() {
    out = llamaConfig(4, 8, 8, 4, 4, 4)
    print(out)
}
```

### `func qwenConfig(vocab: int, hidden: int, inter: int, layers: int, heads: int, kvHeads: int, isQwen3: bool) -> LlmConfig`

Build a Qwen2/2.5 or Qwen3 LlmConfig with QKV bias (Qwen2) or QK-Norm (Qwen3).

Parameters:

- `vocab` (`int`): Vocabulary size.
- `hidden` (`int`): Hidden dimension.
- `inter` (`int`): MLP intermediate dimension.
- `layers` (`int`): Number of decoder layers.
- `heads` (`int`): Number of query heads.
- `kvHeads` (`int`): Number of key/value heads.
- `isQwen3` (`bool`): True for Qwen3 (QK-Norm, no QKV bias); false for Qwen2/2.5.

Returns: Configured Qwen LlmConfig.

```up
import { qwenConfig } from up.ml

func main() {
    out = qwenConfig(4, 8, 8, 4, 4, 4, false)
    print(out)
}
```

### `func gemmaConfig(vocab: int, hidden: int, inter: int, layers: int, heads: int, kvHeads: int) -> LlmConfig`

Build a Gemma 3 LlmConfig with GeGLU MLP, +1 RMSNorm, embedding scaling, and post-norms.

Parameters:

- `vocab` (`int`): Vocabulary size.
- `hidden` (`int`): Hidden dimension.
- `inter` (`int`): MLP intermediate dimension.
- `layers` (`int`): Number of decoder layers.
- `heads` (`int`): Number of query heads.
- `kvHeads` (`int`): Number of key/value heads.

Returns: Configured Gemma LlmConfig.

```up
import { gemmaConfig } from up.ml

func main() {
    out = gemmaConfig(4, 8, 8, 4, 4, 4)
    print(out)
}
```

### `func loadLlmConfig(path: str) -> LlmConfig`

Parse a HuggingFace config.json file into an architecture-aware LlmConfig.

Parameters:

- `path` (`str`): Filesystem path to config.json.

Returns: Parsed LlmConfig.

```up
import { loadLlmConfig } from up.ml

func main() {
    out = loadLlmConfig("/tmp/model.upgraph")
    print(out)
}
```

### `func rmsNormVec(x: List<float>, w: List<float>, eps: float, plusOne: bool) -> List<float>`

Apply RMSNorm to a single hidden vector x with optional Gemma (1 + w) scaling.

Parameters:

- `x` (`List<float>`): Input activation vector.
- `w` (`List<float>`): Normalization scale weights.
- `eps` (`float`): Numerical stability epsilon.
- `plusOne` (`bool`): When true, multiply by (1 + w) as in Gemma models.

Returns: Normalized vector.

```up
import { rmsNormVec } from up.ml

func main() {
    out = rmsNormVec([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 1e-5, false)
    print(out)
}
```

### `func rmsNormSliceInPlace(vec: List<float>, offset: int, dim: int, w: List<float>, eps: float, plusOne: bool) -> nil`

Apply RMSNorm in-place to a contiguous head slice of a vector without intermediate allocation.

Parameters:

- `vec` (`List<float>`): Target vector modified in-place at [offset, offset + dim).
- `offset` (`int`): Starting element offset inside vec.
- `dim` (`int`): Slice length to normalize.
- `w` (`List<float>`): Scale weight vector of length dim.
- `eps` (`float`): Numerical stability epsilon.
- `plusOne` (`bool`): When true, scales by (1 + w[i]) as used by Gemma.

```up
import { rmsNormSliceInPlace } from up.ml

func main() {
    rmsNormSliceInPlace([0.1, 0.2, 0.3, 0.4], 4, 8, [0.1, 0.2, 0.3, 0.4], 1e-5, false)
}
```

### `func linearVec(w: List<float>, x: List<float>, outDim: int, inDim: int, bias: List<float>) -> List<float>`

Compute a 4 way unrolled FP32 matrix-vector product W * x + bias.

Parameters:

- `w` (`List<float>`): Row-major weight matrix of size outDim * inDim.
- `x` (`List<float>`): Input vector of length inDim.
- `outDim` (`int`): Output vector length.
- `inDim` (`int`): Input vector length.
- `bias` (`List<float>`): Optional bias vector of length outDim (empty for no bias).

Returns: Output vector of length outDim.

```up
import { linearVec } from up.ml

func main() {
    out = linearVec([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 8, 8, [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func applyRopeInPlace(vec: List<float>, numHeads: int, headDim: int, pos: int, theta: float) -> nil`

Apply Rotary Positional Embeddings (RoPE) in place across all attention heads.

Parameters:

- `vec` (`List<float>`): Flat query or key vector of length numHeads * headDim.
- `numHeads` (`int`): Number of heads packed in vec.
- `headDim` (`int`): Per-head dimension.
- `pos` (`int`): Sequence position index.
- `theta` (`float`): RoPE frequency base.

```up
import { applyRopeInPlace } from up.ml

func main() {
    applyRopeInPlace([0.1, 0.2, 0.3, 0.4], 4, 8, 4, 0.5)
}
```

### `class LlmLayer`

Single FP32 decoder transformer layer holding attention, MLP, and normalization weights.

Parameters:

- `cfg` (`LlmConfig`): Model LlmConfig.
- `seed` (`int`): Deterministic weight initialization seed.

```up
import { LlmLayer } from up.ml

func main() {
    obj = LlmLayer(cfg, 42)
    print(obj)
}
```

#### `LlmLayer.init(cfg: LlmConfig, seed: int)`

Initialize an LlmLayer with deterministic weights matching cfg.

Parameters:

- `cfg` (`LlmConfig`): Model LlmConfig.
- `seed` (`int`): Deterministic weight initialization seed.

### `func llmInitWeights(n: int, seed: int) -> List<float>`

Generate n deterministic small-magnitude floating-point weights from seed.

Parameters:

- `n` (`int`): Number of weights to generate.
- `seed` (`int`): PRNG seed.

Returns: Initialized weight buffer.

```up
import { llmInitWeights } from up.ml

func main() {
    out = llmInitWeights(4, 42)
    print(out)
}
```

### `class KvCache`

Per-layer key and value cache storing past attention states for autoregressive decoding.

Parameters:

- `numLayers` (`int`): Number of decoder layers.

```up
import { KvCache } from up.ml

func main() {
    obj = KvCache(4)
    res = obj.seqLen()
    print(res)
}
```

#### `KvCache.init(numLayers: int)`

Allocate empty key and value caches for numLayers transformer layers.

Parameters:

- `numLayers` (`int`): Number of decoder layers.

#### `KvCache.seqLen() -> int`

Return the number of cached token positions currently stored in layer 0.

Returns: Cached sequence length.

### `class LlmModel`

Full FP32 autoregressive decoder model supporting Llama, Qwen, and Gemma architectures.

Parameters:

- `cfg` (`LlmConfig`): Architecture configuration.
- `dev` (`Device`): Target Device descriptor.
- `seed` (`int`): Deterministic initialization seed.

```up
import { llamaConfig, LlmModel, llmGenerateGreedy, deviceCpu } from up.ml

func main() {
    cfg = llamaConfig(64, 32, 64, 1, 4, 2)
    model = LlmModel(cfg, deviceCpu(), 42)
    outIds = llmGenerateGreedy(model, [1, 12, 34], 4)
    print("generated len:", len(outIds))
}
```

#### `LlmModel.init(cfg: LlmConfig, dev: Device, seed: int)`

Construct an LlmModel with deterministic initialized weights on dev.

Parameters:

- `cfg` (`LlmConfig`): Architecture configuration.
- `dev` (`Device`): Target Device descriptor.
- `seed` (`int`): Deterministic initialization seed.

#### `LlmModel.forwardToken(tokenId: int, pos: int, cache: KvCache) -> List<float>`

Run one autoregressive forward step for tokenId at position pos and return vocabulary logits.

Parameters:

- `tokenId` (`int`): Input token ID.
- `pos` (`int`): Zero-based sequence position.
- `cache` (`KvCache`): Mutable KvCache updated in place.

Returns: Output logits of length vocabSize.

### `func loadLlmFromSafetensors(modelDir: str, dev: Device) -> LlmModel`

Load a full FP32 LlmModel from a HuggingFace directory containing config.json and model.safetensors.

Parameters:

- `modelDir` (`str`): Directory containing model files.
- `dev` (`Device`): Target Device descriptor.

Returns: Loaded LlmModel.

```up
import { loadLlmFromSafetensors, deviceCpu } from up.ml

func main() {
    out = loadLlmFromSafetensors("/tmp/model.upgraph", deviceCpu())
    print(out)
}
```

### `func sampleGreedy(logits: List<float>) -> int`

Select the token ID with the highest logit value (argmax).

Parameters:

- `logits` (`List<float>`): Vocabulary logit vector.

Returns: Argmax token ID.

```up
import { sampleGreedy } from up.ml

func main() {
    out = sampleGreedy([0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func llmGenerateGreedy(model: LlmModel, promptIds: List<int>, maxNewTokens: int) -> List<int>`

Prefill promptIds and autoregressively decode up to maxNewTokens using greedy sampling.

Parameters:

- `model` (`LlmModel`): Target LlmModel.
- `promptIds` (`List<int>`): Prompt token IDs.
- `maxNewTokens` (`int`): Maximum number of new tokens to generate.

Returns: Generated token IDs.

```up
import { llmGenerateGreedy } from up.ml

func main() {
    out = llmGenerateGreedy(model, [1, 2, 3, 4], 3)
    print(out)
}
```

### `func sampleTopKTopP(logits: List<float>, temperature: float, topK: int, topP: float, seed: int) -> int`

Sample a token ID using temperature scaling, top-k truncation, and top-p nucleus filtering.

Parameters:

- `logits` (`List<float>`): Unnormalized vocabulary logits.
- `temperature` (`float`): Sampling temperature (values <= 1e-4 fall back to greedy argmax).
- `topK` (`int`): Maximum number of highest-probability tokens retained (<= 0 disables top-k).
- `topP` (`float`): Cumulative probability threshold in (0, 1] for nucleus filtering.
- `seed` (`int`): Deterministic PRNG seed for reproducible sampling.

Returns: Selected vocabulary token ID.

```up
import { sampleTopKTopP } from up.ml

func main() {
    out = sampleTopKTopP([0.1, 0.2, 0.3, 0.4], 0.8, 3, 0.5, 42)
    print(out)
}
```

### `func llmGenerateSampled(model: LlmModel, promptIds: List<int>, maxNewTokens: int, temperature: float, topK: int, topP: float, seed: int) -> List<int>`

Prefill promptIds and generate up to maxNewTokens using temperature, top-k, and top-p sampling.

Parameters:

- `model` (`LlmModel`): Target LlmModel.
- `promptIds` (`List<int>`): Prompt token IDs.
- `maxNewTokens` (`int`): Maximum number of tokens to generate.
- `temperature` (`float`): Sampling temperature.
- `topK` (`int`): Maximum candidate tokens retained per step.
- `topP` (`float`): Cumulative nucleus probability threshold.
- `seed` (`int`): Base PRNG seed incremented per decode step.

Returns: Generated token IDs.

```up
import { llmGenerateSampled } from up.ml

func main() {
    out = llmGenerateSampled(model, [1, 2, 3, 4], 3, 0.8, 3, 0.5, 42)
    print(out)
}
```

### `func buildBf16Lut() -> List<float>`

Precompute a 65536 entry BF16-to-float lookup table for fast packed matvec execution.

Returns: Lookup table mapping 16 bit BF16 integers to float values.

```up
import { buildBf16Lut } from up.ml

func main() {
    out = buildBf16Lut()
    print(out)
}
```

### `func rawMatvec(wBytes: Bytes, isBf16: bool, lut: List<float>, x: List<float>, outDim: int, inDim: int, bias: List<float>) -> List<float>`

Compute a matrix-vector product directly over raw BF16 or F32 weight bytes.

Parameters:

- `wBytes` (`Bytes`): Packed weight byte buffer.
- `isBf16` (`bool`): True if wBytes stores BF16 values; false for F32.
- `lut` (`List<float>`): Precomputed BF16 lookup table from buildBf16Lut.
- `x` (`List<float>`): Input activation vector.
- `outDim` (`int`): Output dimension.
- `inDim` (`int`): Input dimension.
- `bias` (`List<float>`): Optional bias vector.

Returns: Output vector of length outDim.

```up
import { rawMatvec } from up.ml

func main() {
    out = rawMatvec(rawBytes, false, [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 8, 8, [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `class CompactLlmLayer`

Memory-compact transformer layer keeping projection weights in raw BF16 or F32 Bytes.

Parameters:

- `inNorm` (`List<float>`): Input RMSNorm weights.
- `postAttnNorm` (`List<float>`): Post-attention RMSNorm weights (Gemma).
- `preFfnNorm` (`List<float>`): Pre-FFN RMSNorm weights.
- `postFfnNorm` (`List<float>`): Post-FFN RMSNorm weights (Gemma).
- `wq` (`Bytes`): Packed query projection weights.
- `bq` (`List<float>`): Optional query bias.
- `wk` (`Bytes`): Packed key projection weights.
- `bk` (`List<float>`): Optional key bias.
- `wv` (`Bytes`): Packed value projection weights.
- `bv` (`List<float>`): Optional value bias.
- `wo` (`Bytes`): Packed output projection weights.
- `qNorm` (`List<float>`): Optional per-head query RMSNorm weights.
- `kNorm` (`List<float>`): Optional per-head key RMSNorm weights.
- `wGate` (`Bytes`): Packed MLP gate projection weights.
- `wUp` (`Bytes`): Packed MLP up projection weights.
- `wDown` (`Bytes`): Packed MLP down projection weights.

```up
import { CompactLlmLayer } from up.ml

func main() {
    obj = CompactLlmLayer([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], rawBytes, [0.1, 0.2, 0.3, 0.4], rawBytes, [0.1, 0.2, 0.3, 0.4], rawBytes, [0.1, 0.2, 0.3, 0.4], rawBytes, [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], rawBytes, rawBytes, rawBytes)
    print(obj)
}
```

#### `CompactLlmLayer.init(inNorm: List<float>, postAttnNorm: List<float>, preFfnNorm: List<float>, postFfnNorm: List<float>, wq: Bytes, bq: List<float>, wk: Bytes, bk: List<float>, wv: Bytes, bv: List<float>, wo: Bytes, qNorm: List<float>, kNorm: List<float>, wGate: Bytes, wUp: Bytes, wDown: Bytes)`

Construct a CompactLlmLayer from preloaded norm vectors and packed projection Bytes.

Parameters:

- `inNorm` (`List<float>`): Input RMSNorm weights.
- `postAttnNorm` (`List<float>`): Post-attention RMSNorm weights (Gemma).
- `preFfnNorm` (`List<float>`): Pre-FFN RMSNorm weights.
- `postFfnNorm` (`List<float>`): Post-FFN RMSNorm weights (Gemma).
- `wq` (`Bytes`): Packed query projection weights.
- `bq` (`List<float>`): Optional query bias.
- `wk` (`Bytes`): Packed key projection weights.
- `bk` (`List<float>`): Optional key bias.
- `wv` (`Bytes`): Packed value projection weights.
- `bv` (`List<float>`): Optional value bias.
- `wo` (`Bytes`): Packed output projection weights.
- `qNorm` (`List<float>`): Optional per-head query RMSNorm weights.
- `kNorm` (`List<float>`): Optional per-head key RMSNorm weights.
- `wGate` (`Bytes`): Packed MLP gate projection weights.
- `wUp` (`Bytes`): Packed MLP up projection weights.
- `wDown` (`Bytes`): Packed MLP down projection weights.

### `class CompactLlmModel`

Production BF16/F32 packed LLM runner minimizing RAM footprint on large HuggingFace checkpoints.

Parameters:

- `cfg` (`LlmConfig`): Architecture configuration.
- `dev` (`Device`): Target Device descriptor.
- `isBf16` (`bool`): True when packed buffers use BF16 encoding.
- `embedBytes` (`Bytes`): Packed token embedding matrix bytes.
- `finalNorm` (`List<float>`): Final RMSNorm weight vector.
- `lmHeadBytes` (`Bytes`): Packed LM head bytes when embeddings are untied.
- `hasLmHead` (`bool`): True when lmHeadBytes is populated.
- `layers` (`List<CompactLlmLayer>`): Decoder layer list.

```up
import { CompactLlmModel, deviceCpu } from up.ml

func main() {
    obj = CompactLlmModel(cfg, deviceCpu(), false, rawBytes, [0.1, 0.2, 0.3, 0.4], rawBytes, false, [])
    res = obj.forwardToken(3, 4, cache)
    print(res)
}
```

#### `CompactLlmModel.init(cfg: LlmConfig, dev: Device, isBf16: bool, embedBytes: Bytes, finalNorm: List<float>, lmHeadBytes: Bytes, hasLmHead: bool, layers: List<CompactLlmLayer>)`

Construct a CompactLlmModel from packed embedding, head, and layer buffers.

Parameters:

- `cfg` (`LlmConfig`): Architecture configuration.
- `dev` (`Device`): Target Device descriptor.
- `isBf16` (`bool`): True when packed buffers use BF16 encoding.
- `embedBytes` (`Bytes`): Packed token embedding matrix bytes.
- `finalNorm` (`List<float>`): Final RMSNorm weight vector.
- `lmHeadBytes` (`Bytes`): Packed LM head bytes when embeddings are untied.
- `hasLmHead` (`bool`): True when lmHeadBytes is populated.
- `layers` (`List<CompactLlmLayer>`): Decoder layer list.

#### `CompactLlmModel.forwardToken(tokenId: int, pos: int, cache: KvCache) -> List<float>`

Run one autoregressive forward step for tokenId at position pos and return vocabulary logits.

Parameters:

- `tokenId` (`int`): Input token ID.
- `pos` (`int`): Zero-based sequence position.
- `cache` (`KvCache`): Mutable KvCache updated in place.

Returns: Output logits of length vocabSize.

### `func loadCompactLlm(modelDir: str, dev: Device) -> CompactLlmModel`

Load a memory-compact BF16/F32 model from a HuggingFace directory.

Parameters:

- `modelDir` (`str`): Directory containing config.json and model.safetensors.
- `dev` (`Device`): Target Device descriptor.

Returns: Loaded CompactLlmModel.

```up
import { loadCompactLlm, deviceCpu } from up.ml

func main() {
    out = loadCompactLlm("/tmp/model.upgraph", deviceCpu())
    print(out)
}
```

### `func compactGenerateGreedy(model: CompactLlmModel, promptIds: List<int>, maxNewTokens: int) -> List<int>`

Prefill promptIds and autoregressively generate up to maxNewTokens on a CompactLlmModel.

Parameters:

- `model` (`CompactLlmModel`): Target CompactLlmModel.
- `promptIds` (`List<int>`): Prompt token IDs.
- `maxNewTokens` (`int`): Maximum number of tokens to generate.

Returns: Generated token IDs.

```up
import { compactGenerateGreedy } from up.ml

func main() {
    out = compactGenerateGreedy(model, [1, 2, 3, 4], 3)
    print(out)
}
```

## Weights & Tokenizers {#weights}

Source: `src/weights.up`. HuggingFace safetensors (F32/F16/BF16), GGUF v2/v3 headers, and linear-time tokenizer.json BPE/SentencePiece engine.

```up
import { saveSafetensorsF32, SafetensorsFile } from up.ml

func main() {
    p = "/tmp/upml_ref_weights.safetensors"
    nBytes = saveSafetensorsF32(p, ["w"], [[2, 2]], [[1.0, 2.0, 3.0, 4.0]])
    sf = SafetensorsFile(p)
    print("Safetensors bytes:", nBytes, "has w:", sf.has("w"))
}
```

### `func bf16BitsToFloat(bits: int) -> float`

Convert an unsigned 16 bit bfloat16 bit pattern into an IEEE 754 float value.

Parameters:

- `bits` (`int`): Raw 16 bit BF16 integer representation.

Returns: Decoded floating-point value.

```up
import { bf16BitsToFloat } from up.ml

func main() {
    out = bf16BitsToFloat(4)
    print(out)
}
```

### `func f16BitsToFloat(bits: int) -> float`

Convert an unsigned 16 bit IEEE 754 float16 bit pattern into a float value.

Parameters:

- `bits` (`int`): Raw 16 bit FP16 integer representation.

Returns: Decoded floating-point value.

```up
import { f16BitsToFloat } from up.ml

func main() {
    out = f16BitsToFloat(4)
    print(out)
}
```

### `class SafetensorEntry`

Metadata entry for a single tensor stored inside a safetensors archive.

Parameters:

- `name` (`str`): Tensor key name.
- `dtype` (`str`): Element dtype string such as "F32", "BF16", "F16", or "F64".
- `shape` (`List<int>`): Tensor dimensions.
- `startOff` (`int`): Byte offset relative to the payload section start.
- `endOff` (`int`): Exclusive end byte offset relative to the payload section start.

```up
import { SafetensorEntry } from up.ml

func main() {
    obj = SafetensorEntry("demo", "sample", [2, 4], 4, 4)
    print(obj)
}
```

#### `SafetensorEntry.init(name: str, dtype: str, shape: List<int>, startOff: int, endOff: int)`

Construct a SafetensorEntry describing a tensor's dtype, shape, and byte range.

Parameters:

- `name` (`str`): Tensor key name.
- `dtype` (`str`): Element dtype string such as "F32", "BF16", "F16", or "F64".
- `shape` (`List<int>`): Tensor dimensions.
- `startOff` (`int`): Byte offset relative to the payload section start.
- `endOff` (`int`): Exclusive end byte offset relative to the payload section start.

### `class SafetensorsFile`

Random-access reader for HuggingFace safetensors archives supporting F32, F64, F16, and BF16.

Parameters:

- `path` (`str`): Filesystem path to the .safetensors archive.

```up
import { SafetensorsFile } from up.ml

func main() {
    obj = SafetensorsFile("/tmp/model.upgraph")
    res = obj.has("demo")
    print(res)
}
```

#### `SafetensorsFile.init(path: str)`

Open a safetensors file and parse its JSON tensor index without loading weight payloads.

Parameters:

- `path` (`str`): Filesystem path to the .safetensors archive.

#### `SafetensorsFile.has(name: str) -> bool`

Check whether a tensor key exists in the archive header.

Parameters:

- `name` (`str`): Tensor key name.

Returns: True if present.

#### `SafetensorsFile.dtypeOf(name: str) -> str`

Return the dtype string of a tensor key, or an empty string if absent.

Parameters:

- `name` (`str`): Tensor key name.

Returns: Dtype string such as "BF16" or "F32".

#### `SafetensorsFile.loadTensorBytes(name: str) -> Bytes`

Read the raw uninterpreted byte slice for a tensor directly from disk.

Parameters:

- `name` (`str`): Tensor key name.

Returns: Raw tensor payload bytes.

#### `SafetensorsFile.loadTensorData(name: str) -> List<float>`

Load and decode a tensor payload into a flat List<float>.

Parameters:

- `name` (`str`): Tensor key name.

Returns: Decoded floating-point tensor elements.

#### `SafetensorsFile.loadTensorRow(name: str, rowIdx: int, rowWidth: int) -> List<float>`

Stream and decode a single row from a 2D tensor without loading the entire table into RAM.

Parameters:

- `name` (`str`): Tensor key name (for example, an embedding matrix).
- `rowIdx` (`int`): Zero-based row index to read.
- `rowWidth` (`int`): Number of elements per row.

Returns: Decoded row values as List<float>.

### `func saveSafetensorsF32(path: str, names: List<str>, shapes: List<List<int>>, datas: List<List<float>>) -> int`

Serialize a collection of F32 tensors into a standard HuggingFace safetensors file.

Parameters:

- `path` (`str`): Destination file path.
- `names` (`List<str>`): Tensor key names.
- `shapes` (`List<List<int>>`): Shape lists matching names.
- `datas` (`List<List<float>>`): Flat float buffers matching names.

Returns: Number of bytes written to disk.

```up
import { saveSafetensorsF32 } from up.ml

func main() {
    out = saveSafetensorsF32("/tmp/model.upgraph", ["a", "b"], [], [])
    print(out)
}
```

### `class GgufHeader`

Parsed binary header of a GGUF v2 or v3 model file.

Parameters:

- `v` (`int`): GGUF format version number.
- `tc` (`int`): Number of tensors in the archive.
- `kv` (`int`): Number of metadata key-value entries.

```up
import { GgufHeader } from up.ml

func main() {
    obj = GgufHeader(4, 4, 3)
    print(obj)
}
```

#### `GgufHeader.init(v: int, tc: int, kv: int)`

Construct a GgufHeader with format version, tensor count, and metadata KV count.

Parameters:

- `v` (`int`): GGUF format version number.
- `tc` (`int`): Number of tensors in the archive.
- `kv` (`int`): Number of metadata key-value entries.

### `func parseGgufHeader(data: Bytes) -> GgufHeader`

Parse and validate the 24 byte header prefix of a GGUF binary buffer.

Parameters:

- `data` (`Bytes`): Raw bytes starting at byte 0 of a GGUF file.

Returns: Parsed GgufHeader instance.

```up
import { parseGgufHeader } from up.ml

func main() {
    out = parseGgufHeader(rawBytes)
    print(out)
}
```

### `func buildGgufHeaderBytes(version: int, tensorCount: int, kvCount: int) -> Bytes`

Build a valid 24 byte GGUF binary header buffer.

Parameters:

- `version` (`int`): GGUF format version (for example, 3).
- `tensorCount` (`int`): Number of tensors declared in the file.
- `kvCount` (`int`): Number of metadata KV pairs declared in the file.

Returns: 24 byte GGUF header buffer.

```up
import { buildGgufHeaderBytes } from up.ml

func main() {
    out = buildGgufHeaderBytes(4, 4, 3)
    print(out)
}
```

### `class HfTokenizer`

Subword tokenizer compatible with HuggingFace BPE and SentencePiece vocabularies.

```up
import { HfTokenizer } from up.ml

func main() {
    obj = HfTokenizer()
    obj.addToken("sample", 4)
}
```

#### `HfTokenizer.init()`

Initialize an empty HfTokenizer with default BOS/EOS IDs and GPT-2 space marker.

#### `HfTokenizer.addToken(tok: str, id: int) -> nil`

Register a token string and its integer ID in both forward and reverse lookup maps.

Parameters:

- `tok` (`str`): Subword token string.
- `id` (`int`): Non-negative integer token ID.

#### `HfTokenizer.encode(text: str) -> List<int>`

Encode UTF-8 text into a sequence of integer token IDs via greedy longest-match.

Parameters:

- `text` (`str`): Input text string.

Returns: List of integer token IDs.

#### `HfTokenizer.decode(ids: List<int>) -> str`

Decode a list of integer token IDs back into readable UTF-8 text.

Parameters:

- `ids` (`List<int>`): Sequence of token IDs.

Returns: Reconstructed text string.

### `func jsonUnescapeSimple(raw: str) -> str`

Unescape basic JSON string escape sequences including \uXXXX UTF-8 code points.

Parameters:

- `raw` (`str`): Raw JSON string contents without surrounding quotes.

Returns: Unescaped UTF-8 string.

```up
import { jsonUnescapeSimple } from up.ml

func main() {
    out = jsonUnescapeSimple("sample")
    print(out)
}
```

### `func loadHfTokenizer(path: str) -> HfTokenizer`

Stream-parse a HuggingFace tokenizer.json file into an HfTokenizer instance.

Parameters:

- `path` (`str`): Filesystem path to tokenizer.json.

Returns: Populated HfTokenizer with auto-detected BPE or SentencePiece space prefix.

```up
import { loadHfTokenizer } from up.ml

func main() {
    out = loadHfTokenizer("/tmp/model.upgraph")
    print(out)
}
```

## Model Hub {#hub}

Source: `src/hub/mod.up`. Unified external model hub entry point supporting HuggingFace Hub and Kaggle Models.

```up
import { supportedHubProviders } from up.ml

func main() {
    providers = supportedHubProviders()
    print("Hub providers:", len(providers))
}
```

### `func supportedHubProviders() -> List<str>`

Return the list of supported external model hub provider identifiers.

Returns: Provider names supported by up.ml.hub ("huggingface" and "kaggle").

```up
import { supportedHubProviders } from up.ml

func main() {
    out = supportedHubProviders()
    print(out)
}
```

## HuggingFace Hub {#hub-huggingface}

Source: `src/hub/huggingface.up`. External HuggingFace Hub URL resolution, local snapshot caching, HF_TOKEN auth, and open-weight LLM loaders.

```up
import { hfResolveUrl } from up.ml

func main() {
    url = hfResolveUrl("Qwen/Qwen3-0.6B", "config.json", "main")
    print("HF URL:", url)
}
```

### `func hfShellQuote(s: str) -> str`

Shell-quote a string safely for POSIX or Windows curl invocations.

Parameters:

- `s` (`str`): Raw string argument.

Returns: Escaped shell-quoted argument.

```up
import { hfShellQuote } from up.ml

func main() {
    out = hfShellQuote("sample")
    print(out)
}
```

### `func hfDefaultCacheDir() -> str`

Resolve the default local cache root for HuggingFace Hub snapshots.

Returns: Absolute or user-relative directory path for cached HF models.

```up
import { hfDefaultCacheDir } from up.ml

func main() {
    out = hfDefaultCacheDir()
    print(out)
}
```

### `func hfDefaultEndpoint() -> str`

Resolve the HuggingFace Hub endpoint URL, honoring the HF_ENDPOINT environment variable.

Returns: Base endpoint URL without trailing slash.

```up
import { hfDefaultEndpoint } from up.ml

func main() {
    out = hfDefaultEndpoint()
    print(out)
}
```

### `func hfSanitizeRepoId(repoId: str) -> str`

Sanitize a HuggingFace repository ID into a filesystem-safe directory segment.

Parameters:

- `repoId` (`str`): Repository identifier such as "Qwen/Qwen2.5-0.5B-Instruct".

Returns: Directory-safe slug such as "Qwen--Qwen2.5-0.5B-Instruct".

```up
import { hfSanitizeRepoId } from up.ml

func main() {
    out = hfSanitizeRepoId("demo")
    print(out)
}
```

### `func hfResolveUrl(repoId: str, filename: str, revision: str = "main", endpoint: str = "") -> str`

Build the direct HuggingFace Hub file download URL for a repository file.

Parameters:

- `repoId` (`str`): Repository identifier (for example, "HuggingFaceTB/SmolLM2-135M-Instruct").
- `filename` (`str`): Relative file path inside the repository (for example, "model.safetensors").
- `revision` (`str`): Git branch, tag, or commit SHA (defaults to "main").
- `endpoint` (`str`): Hub base URL (defaults to hfDefaultEndpoint()).

Returns: Direct HTTPS resolve URL.

```up
import { hfResolveUrl } from up.ml.hub.huggingface
func main() {
    url = hfResolveUrl("Qwen/Qwen2.5-0.5B-Instruct", "config.json")
    print(url)
}
```

### `class HfRepoSpec`

Configuration descriptor for fetching and caching a HuggingFace Hub repository.

Parameters:

- `repoId` (`str`): HuggingFace model repository ID (owner/model).
- `revision` (`str`): Git revision such as "main" or a commit SHA.
- `cacheDir` (`str`): Local cache root directory (empty uses hfDefaultCacheDir()).
- `token` (`str`): Optional Bearer token (empty reads HF_TOKEN environment variable).
- `endpoint` (`str`): Optional Hub endpoint URL (empty uses hfDefaultEndpoint()).

```up
import { HfRepoSpec } from up.ml

func main() {
    obj = HfRepoSpec("demo", "main", "", "", "")
    res = obj.snapshotDir()
    print(res)
}
```

#### `HfRepoSpec.init(repoId: str, revision: str = "main", cacheDir: str = "", token: str = "", endpoint: str = "")`

Construct an HfRepoSpec with optional revision, cache root, endpoint, and auth token.

Parameters:

- `repoId` (`str`): HuggingFace model repository ID (owner/model).
- `revision` (`str`): Git revision such as "main" or a commit SHA.
- `cacheDir` (`str`): Local cache root directory (empty uses hfDefaultCacheDir()).
- `token` (`str`): Optional Bearer token (empty reads HF_TOKEN environment variable).
- `endpoint` (`str`): Optional Hub endpoint URL (empty uses hfDefaultEndpoint()).

#### `HfRepoSpec.snapshotDir() -> str`

Return the local snapshot directory for this repository and revision.

Returns: Local directory path where downloaded files are stored.

#### `HfRepoSpec.localFilePath(filename: str) -> str`

Return the local cached path for a single file inside this repository.

Parameters:

- `filename` (`str`): File path relative to the repository root.

Returns: Local filesystem path.

#### `HfRepoSpec.fileUrl(filename: str) -> str`

Build the direct download URL for a file in this repository.

Parameters:

- `filename` (`str`): File path relative to the repository root.

Returns: HTTPS URL.

### `class HfModelPreset`

Curated open-weight LLM preset descriptor pointing to an external HuggingFace repository.

Parameters:

- `family` (`str`): Architecture family ("llama", "qwen", or "gemma").
- `repoId` (`str`): HuggingFace repository ID.
- `paramsLabel` (`str`): Parameter scale label (for example, "135M", "0.5B", "270M").
- `notes` (`str`): Architectural notes.

```up
import { HfModelPreset } from up.ml

func main() {
    obj = HfModelPreset("sample", "demo", "sample", "sample")
    print(obj)
}
```

#### `HfModelPreset.init(family: str, repoId: str, paramsLabel: str, notes: str)`

Construct a curated HuggingFace open-weight model preset.

Parameters:

- `family` (`str`): Architecture family ("llama", "qwen", or "gemma").
- `repoId` (`str`): HuggingFace repository ID.
- `paramsLabel` (`str`): Parameter scale label (for example, "135M", "0.5B", "270M").
- `notes` (`str`): Architectural notes.

### `func hfOpenWeightPresets() -> List<HfModelPreset>`

Return curated open-weight Llama, Qwen, and Gemma presets hosted on HuggingFace Hub.

Returns: List of HfModelPreset descriptors ready for external download.

```up
import { hfOpenWeightPresets } from up.ml

func main() {
    out = hfOpenWeightPresets()
    print(out)
}
```

### `func hfDownloadFile(spec: HfRepoSpec, filename: str, forceDownload: bool = false) -> str`

Download a single file from HuggingFace Hub into the local cache (or reuse cached copy if present).

Parameters:

- `spec` (`HfRepoSpec`): Configured HfRepoSpec.
- `filename` (`str`): Relative file name in the repository.
- `forceDownload` (`bool`): When true, re-downloads even if the cached file already exists.

Returns: Local cached file path.

```up
import { hfDownloadFile } from up.ml

func main() {
    out = hfDownloadFile(spec, "/tmp/model.upgraph", false)
    print(out)
}
```

### `func hfSnapshotDownload(spec: HfRepoSpec, filenames: List<str>, forceDownload: bool = false) -> str`

Download a snapshot of repository files into the local cache directory and return the directory path.

Parameters:

- `spec` (`HfRepoSpec`): Configured HfRepoSpec.
- `filenames` (`List<str>`): List of relative repository files to ensure exist locally.
- `forceDownload` (`bool`): When true, re-downloads even if cached files already exist.

Returns: Local snapshot directory containing all requested files.

```up
import { hfSnapshotDownload } from up.ml

func main() {
    out = hfSnapshotDownload(spec, ["a", "b"], false)
    print(out)
}
```

### `func hfDownloadLlm(repoId: str, revision: str = "main", cacheDir: str = "", token: str = "") -> str`

Download config.json, tokenizer.json, and model.safetensors for a HuggingFace LLM repository.

Parameters:

- `repoId` (`str`): HuggingFace model repository ID.
- `revision` (`str`): Git revision (defaults to "main").
- `cacheDir` (`str`): Optional local cache directory override.
- `token` (`str`): Optional HuggingFace access token.

Returns: Local directory path ready for loadCompactLlm and loadHfTokenizer.

```up
import { hfDownloadLlm } from up.ml

func main() {
    out = hfDownloadLlm("demo", "main", "", "")
    print(out)
}
```

### `func hfLoadCompactLlm(repoId: str, dev: Device, revision: str = "main", cacheDir: str = "", token: str = "") -> CompactLlmModel`

Download (or reuse cache for) a HuggingFace LLM and load it directly as a CompactLlmModel.

Parameters:

- `repoId` (`str`): HuggingFace model repository ID.
- `dev` (`Device`): Target compute device.
- `revision` (`str`): Git revision (defaults to "main").
- `cacheDir` (`str`): Optional local cache directory override.
- `token` (`str`): Optional HuggingFace access token.

Returns: Loaded CompactLlmModel ready for compactGenerateGreedy.

```up
import { hfLoadCompactLlm, deviceCpu } from up.ml

func main() {
    out = hfLoadCompactLlm("demo", deviceCpu(), "main", "", "")
    print(out)
}
```

### `func hfLoadTokenizer(repoId: str, revision: str = "main", cacheDir: str = "", token: str = "") -> HfTokenizer`

Download (or reuse cache for) a HuggingFace tokenizer.json and parse it into an HfTokenizer.

Parameters:

- `repoId` (`str`): HuggingFace model repository ID.
- `revision` (`str`): Git revision (defaults to "main").
- `cacheDir` (`str`): Optional local cache directory override.
- `token` (`str`): Optional HuggingFace access token.

Returns: Loaded HfTokenizer.

```up
import { hfLoadTokenizer } from up.ml

func main() {
    out = hfLoadTokenizer("demo", "main", "", "")
    print(out)
}
```

## Kaggle Models Hub {#hub-kaggle}

Source: `src/hub/kaggle.up`. External Kaggle Models handle parser, kaggle.json/env credential loader, archive extractor, and LLM loaders.

```up
import { parseKaggleHandle } from up.ml

func main() {
    spec = parseKaggleHandle("google/gemma-3/pyTorch/gemma-3-1b-it")
    print("Kaggle handle:", spec.handle())
}
```

### `func kaggleDefaultCacheDir() -> str`

Resolve the default local cache directory for Kaggle Models downloads.

Returns: Directory path for cached Kaggle model variations.

```up
import { kaggleDefaultCacheDir } from up.ml

func main() {
    out = kaggleDefaultCacheDir()
    print(out)
}
```

### `class KaggleModelSpec`

Descriptor for a Kaggle Models handle (owner/modelSlug/framework/variation[/version]).

Parameters:

- `owner` (`str`): Kaggle organization or username (for example, "google").
- `modelSlug` (`str`): Model slug (for example, "gemma-3").
- `framework` (`str`): Framework slug (for example, "transformers").
- `variation` (`str`): Variation slug (for example, "gemma-3-1b-it").
- `version` (`int`): Positive integer variation version (defaults to 1).
- `cacheDir` (`str`): Local cache root directory (empty uses kaggleDefaultCacheDir()).
- `username` (`str`): Optional Kaggle username (empty loads from KAGGLE_USERNAME or ~/.kaggle/kaggle.json).
- `apiKey` (`str`): Optional Kaggle API key (empty loads from KAGGLE_KEY or ~/.kaggle/kaggle.json).

```up
import { KaggleModelSpec } from up.ml

func main() {
    obj = KaggleModelSpec("sample", "sample", "sample", "sample", 1, "", "", "")
    res = obj.handle()
    print(res)
}
```

#### `KaggleModelSpec.init(owner: str, modelSlug: str, framework: str, variation: str, version: int = 1, cacheDir: str = "", username: str = "", apiKey: str = "")`

Construct a KaggleModelSpec with optional version, cache directory, and credentials.

Parameters:

- `owner` (`str`): Kaggle organization or username (for example, "google").
- `modelSlug` (`str`): Model slug (for example, "gemma-3").
- `framework` (`str`): Framework slug (for example, "transformers").
- `variation` (`str`): Variation slug (for example, "gemma-3-1b-it").
- `version` (`int`): Positive integer variation version (defaults to 1).
- `cacheDir` (`str`): Local cache root directory (empty uses kaggleDefaultCacheDir()).
- `username` (`str`): Optional Kaggle username (empty loads from KAGGLE_USERNAME or ~/.kaggle/kaggle.json).
- `apiKey` (`str`): Optional Kaggle API key (empty loads from KAGGLE_KEY or ~/.kaggle/kaggle.json).

#### `KaggleModelSpec.handle() -> str`

Return the canonical Kaggle handle string ("owner/model/framework/variation").

Returns: Canonical Kaggle model handle.

#### `KaggleModelSpec.localDir() -> str`

Return the local cache directory for this Kaggle model variation and version.

Returns: Local directory path.

#### `KaggleModelSpec.downloadUrl() -> str`

Build the Kaggle Models REST API archive download URL.

Returns: HTTPS endpoint URL for downloading this model archive.

### `func parseKaggleHandle(handle: str, cacheDir: str = "") -> KaggleModelSpec`

Parse a Kaggle Models handle string into a KaggleModelSpec.

Parameters:

- `handle` (`str`): Handle of the form "owner/model/framework/variation" or "owner/model/framework/variation/version".
- `cacheDir` (`str`): Optional local cache root override.

Returns: Parsed KaggleModelSpec.

```up
import { parseKaggleHandle } from up.ml.hub.kaggle
func main() {
    spec = parseKaggleHandle("google/gemma-3/transformers/gemma-3-1b-it")
    print(spec.downloadUrl())
}
```

### `func kaggleResolveCredentials(spec: KaggleModelSpec, credentialsPath: str = "") -> bool`

Populate missing username and apiKey on a KaggleModelSpec from env vars or a kaggle.json file.

Parameters:

- `spec` (`KaggleModelSpec`): Target KaggleModelSpec to populate in place.
- `credentialsPath` (`str`): Optional path to kaggle.json (defaults to ~/.kaggle/kaggle.json).

Returns: True when both username and apiKey are available.

```up
import { kaggleResolveCredentials } from up.ml

func main() {
    out = kaggleResolveCredentials(spec, "")
    print(out)
}
```

### `class KaggleModelPreset`

Curated Kaggle Models open-weight LLM handle descriptor.

Parameters:

- `family` (`str`): Architecture family ("gemma", "qwen", or "llama").
- `handle` (`str`): Kaggle Models handle.
- `paramsLabel` (`str`): Parameter scale label.
- `notes` (`str`): Usage notes.

```up
import { KaggleModelPreset } from up.ml

func main() {
    obj = KaggleModelPreset("sample", "sample", "sample", "sample")
    print(obj)
}
```

#### `KaggleModelPreset.init(family: str, handle: str, paramsLabel: str, notes: str)`

Construct a KaggleModelPreset.

Parameters:

- `family` (`str`): Architecture family ("gemma", "qwen", or "llama").
- `handle` (`str`): Kaggle Models handle.
- `paramsLabel` (`str`): Parameter scale label.
- `notes` (`str`): Usage notes.

### `func kaggleOpenWeightPresets() -> List<KaggleModelPreset>`

Return curated open-weight Gemma, Qwen, and Llama model handles hosted on Kaggle Models.

Returns: List of KaggleModelPreset entries.

```up
import { kaggleOpenWeightPresets } from up.ml

func main() {
    out = kaggleOpenWeightPresets()
    print(out)
}
```

### `func kaggleDownloadModel(spec: KaggleModelSpec, forceDownload: bool = false) -> str`

Download and extract a Kaggle model archive into the local cache directory (reusing cached files if present).

Parameters:

- `spec` (`KaggleModelSpec`): Configured KaggleModelSpec.
- `forceDownload` (`bool`): When true, re-downloads even when config.json already exists locally.

Returns: Local directory path containing the extracted model files.

```up
import { kaggleDownloadModel } from up.ml

func main() {
    out = kaggleDownloadModel(spec, false)
    print(out)
}
```

### `func kaggleLoadCompactLlm(handle: str, dev: Device, cacheDir: str = "") -> CompactLlmModel`

Download (or reuse cache for) a Kaggle LLM handle and load it directly as a CompactLlmModel.

Parameters:

- `handle` (`str`): Kaggle Models handle ("owner/model/framework/variation[/version]").
- `dev` (`Device`): Target compute device.
- `cacheDir` (`str`): Optional local cache root override.

Returns: Loaded CompactLlmModel.

```up
import { kaggleLoadCompactLlm, deviceCpu } from up.ml

func main() {
    out = kaggleLoadCompactLlm("sample", deviceCpu(), "")
    print(out)
}
```

### `func kaggleLoadTokenizer(handle: str, cacheDir: str = "") -> HfTokenizer`

Download (or reuse cache for) a Kaggle LLM handle and load its HuggingFace tokenizer.json.

Parameters:

- `handle` (`str`): Kaggle Models handle.
- `cacheDir` (`str`): Optional local cache root override.

Returns: Loaded HfTokenizer.

```up
import { kaggleLoadTokenizer } from up.ml

func main() {
    out = kaggleLoadTokenizer("sample", "")
    print(out)
}
```

## Fine-Tuning & LLM Alignment {#finetune}

Source: `src/finetune.up`. LoRA, DoRA, QLoRA, SFT masking, Reward Models, RLHF/PPO KL control, DPO/cDPO, IPO, KTO, ORPO, SimPO, CPO, DAPO, and Best-of-N.

```up
import { AutogradEngine, deviceCpu, LoRALinear, dpoLossScalar } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    baseW = eng.randnTensor([16, 16], 0.1, false)
    lora = LoRALinear(eng, baseW, 4, 8.0)
    out = lora.forward(eng, eng.randnTensor([2, 16], 0.5, false))
    print("LoRA numel:", out.numel(), "DPO loss:", dpoLossScalar(1.2, 0.4, 0.9, 0.5, 0.1))
}
```

### `class LoRALinear`

Low-Rank Adaptation wrapper around a frozen base weight matrix for parameter-efficient fine-tuning.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate adapter tensors.
- `baseWeight` (`Tensor`): Frozen 2D base weight tensor of shape [inDim, outDim].
- `rank` (`int`): Low-rank bottleneck dimension r.
- `alpha` (`float`): Scaling numerator applied as alpha / rank.

```up
import { LoRALinear, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    weight = randn([4, 4], 2, 0.5, true)
    obj = LoRALinear(eng, weight, 4, 1.0)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `LoRALinear.init(eng: AutogradEngine, baseWeight: Tensor, rank: int, alpha: float)`

Wrap a frozen base weight tensor with trainable low-rank matrices A and B.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used to allocate adapter tensors.
- `baseWeight` (`Tensor`): Frozen 2D base weight tensor of shape [inDim, outDim].
- `rank` (`int`): Low-rank bottleneck dimension r.
- `alpha` (`float`): Scaling numerator applied as alpha / rank.

#### `LoRALinear.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Compute x * W + (alpha / rank) * (x * A * B) while keeping the base weight frozen.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine recording the forward graph.
- `x` (`Tensor`): Input activation tensor of shape [batch, inDim].

Returns: Output tensor of shape [batch, outDim].

#### `LoRALinear.trainableParams() -> List<Tensor>`

Return only the trainable LoRA adapter parameters [loraA, loraB].

Returns: List containing loraA and loraB.

#### `LoRALinear.mergeIntoBase() -> Tensor`

Fold the scaled low-rank delta into the base weight matrix for zero-overhead inference.

Returns: Merged weight tensor with requiresGrad set to false.

### `class DoRALinear`

Weight-Decomposed Low-Rank Adaptation (DoRA) decoupling column magnitude vector m from low-rank directional updates.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `baseWeight` (`Tensor`): Frozen 2D base weight tensor [inDim, outDim].
- `rank` (`int`): Low-rank dimension r.
- `alpha` (`float`): Scaling numerator.

```up
import { DoRALinear, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    weight = randn([4, 4], 2, 0.5, true)
    obj = DoRALinear(eng, weight, 4, 1.0)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `DoRALinear.init(eng: AutogradEngine, baseWeight: Tensor, rank: int, alpha: float)`

Construct a DoRALinear wrapper initialized from the column norms of baseWeight.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `baseWeight` (`Tensor`): Frozen 2D base weight tensor [inDim, outDim].
- `rank` (`int`): Low-rank dimension r.
- `alpha` (`float`): Scaling numerator.

#### `DoRALinear.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Forward pass applying DoRA directional column normalization followed by learned per-channel magnitude scaling.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `x` (`Tensor`): Input activation tensor [batch, inDim].

Returns: Output tensor [batch, outDim].

#### `DoRALinear.trainableParams() -> List<Tensor>`

Return trainable DoRA parameters [loraA, loraB, magnitude].

Returns: List of trainable adapter tensors.

### `class QLoRALinear`

QLoRA linear layer keeping frozen base weights packed in 4-bit quantized storage with FP32 trainable LoRA adapters.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `baseWeight` (`List<float>`): Row-major float weights of length outDim * inDim.
- `inDim` (`int`): Input feature dimension.
- `outDim` (`int`): Output feature dimension.
- `rank` (`int`): Low-rank dimension r.
- `alpha` (`float`): Adapter scaling factor.
- `groupSize` (`int`): INT4 quantization group size (defaults to 32).

```up
import { QLoRALinear, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = QLoRALinear(eng, [0.1, 0.2, 0.3, 0.4], 8, 8, 4, 1.0, 32)
    res = obj.forward(eng, x)
    print(res)
}
```

#### `QLoRALinear.init(eng: AutogradEngine, baseWeight: List<float>, inDim: int, outDim: int, rank: int, alpha: float, groupSize: int = 32)`

Quantize baseWeight to group-packed INT4 and attach trainable low-rank adapters A and B.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `baseWeight` (`List<float>`): Row-major float weights of length outDim * inDim.
- `inDim` (`int`): Input feature dimension.
- `outDim` (`int`): Output feature dimension.
- `rank` (`int`): Low-rank dimension r.
- `alpha` (`float`): Adapter scaling factor.
- `groupSize` (`int`): INT4 quantization group size (defaults to 32).

#### `QLoRALinear.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Run frozen INT4 base matvec plus differentiable low-rank LoRA branch on x [batch, inDim].

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `x` (`Tensor`): Input activation tensor [batch, inDim].

Returns: Output tensor [batch, outDim].

#### `QLoRALinear.trainableParams() -> List<Tensor>`

Return the trainable QLoRA adapter tensors [loraA, loraB].

Returns: List containing loraA and loraB.

#### `QLoRALinear.baseCompressionRatio() -> float`

Return the compression ratio of the frozen 4-bit base weight storage relative to FP32.

Returns: Compression ratio multiplier.

### `func sftMaskedCrossEntropy(eng: AutogradEngine, logits: Tensor, targetIds: List<int>, ignoreIndex: int = -100) -> Tensor`

Compute Supervised Fine-Tuning (SFT) cross-entropy loss with prompt-token masking (ignoreIndex, typically -100).

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `logits` (`Tensor`): Model logits tensor of shape [seqLen, vocabSize].
- `targetIds` (`List<int>`): Target token IDs of length seqLen (positions equal to ignoreIndex are masked out).
- `ignoreIndex` (`int`): Sentinel label ID excluded from loss (defaults to -100).

Returns: Scalar mean cross-entropy loss over unmasked assistant response tokens.

```up
import { sftMaskedCrossEntropy, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = randn([2, 4], 1, 0.5, true)
    out = sftMaskedCrossEntropy(eng, x, [0, 1], -100)
    print(out)
}
```

### `func alignSoftplus(x: float) -> float`

Numerically stable softplus log(1 + exp(x)).

Parameters:

- `x` (`float`): Scalar input.

Returns: Softplus value.

```up
import { alignSoftplus } from up.ml

func main() {
    out = alignSoftplus(0.5)
    print(out)
}
```

### `func alignSigmoid(x: float) -> float`

Numerically stable logistic sigmoid 1 / (1 + exp(-x)).

Parameters:

- `x` (`float`): Scalar input.

Returns: Sigmoid value in (0, 1).

```up
import { alignSigmoid } from up.ml

func main() {
    out = alignSigmoid(0.5)
    print(out)
}
```

### `func bradleyTerryRewardLoss(rChosen: float, rRejected: float, margin: float = 0.0) -> float`

Pairwise Bradley-Terry preference loss for RLHF Reward Model training: -log(sigmoid(rChosen - rRejected - margin)).

Parameters:

- `rChosen` (`float`): Predicted scalar reward for the preferred completion.
- `rRejected` (`float`): Predicted scalar reward for the dispreferred completion.
- `margin` (`float`): Optional additive preference margin (defaults to 0.0).

Returns: Non-negative scalar Bradley-Terry loss.

```up
import { bradleyTerryRewardLoss } from up.ml

func main() {
    out = bradleyTerryRewardLoss(0.5, 0.5, 0.0)
    print(out)
}
```

### `class RewardModelHead`

Scalar Reward Model projection head mapping final transformer hidden states to a preference reward score.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `hiddenDim` (`int`): Backbone hidden dimension.

```up
import { RewardModelHead, AutogradEngine, deviceCpu, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    eng = AutogradEngine(deviceCpu(), 42)
    obj = RewardModelHead(eng, 8)
    res = obj.score(eng, x)
    print(res)
}
```

#### `RewardModelHead.init(eng: AutogradEngine, hiddenDim: int)`

Construct a RewardModelHead projecting hiddenDim features to a scalar reward.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `hiddenDim` (`int`): Backbone hidden dimension.

#### `RewardModelHead.score(eng: AutogradEngine, hidden: Tensor) -> Tensor`

Score a batch of pooled hidden representations [batch, hiddenDim] into rewards [batch, 1].

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `hidden` (`Tensor`): Pooled hidden state tensor [batch, hiddenDim].

Returns: Scalar reward tensor [batch, 1].

#### `RewardModelHead.params() -> List<Tensor>`

Return trainable reward head parameters [weight, bias].

Returns: List containing weight and bias tensors.

### `func dpoLossScalar(piChosenLogp: float, piRejectedLogp: float, refChosenLogp: float, refRejectedLogp: float, beta: float) -> float`

Compute the scalar Direct Preference Optimization (DPO) loss for a chosen/rejected log-probability pair.

Parameters:

- `piChosenLogp` (`float`): Policy log-probability on the preferred response.
- `piRejectedLogp` (`float`): Policy log-probability on the rejected response.
- `refChosenLogp` (`float`): Reference model log-probability on the preferred response.
- `refRejectedLogp` (`float`): Reference model log-probability on the rejected response.
- `beta` (`float`): KL penalty temperature coefficient.

Returns: Non-negative scalar DPO loss value.

```up
import { dpoLossScalar } from up.ml
func main() {
    loss = dpoLossScalar(-1.2, -3.4, -1.5, -3.0, 0.1)
    print("loss=" + formatFloat(loss, 4))
}
```

### `func dpoBatchLoss(piChosen: List<float>, piRejected: List<float>, refChosen: List<float>, refRejected: List<float>, beta: float, labelSmoothing: float = 0.0) -> float`

Compute batch DPO / conservative cDPO loss with optional label smoothing over multiple preference pairs.

Parameters:

- `piChosen` (`List<float>`): Policy log-probabilities on chosen completions.
- `piRejected` (`List<float>`): Policy log-probabilities on rejected completions.
- `refChosen` (`List<float>`): Reference log-probabilities on chosen completions.
- `refRejected` (`List<float>`): Reference log-probabilities on rejected completions.
- `beta` (`float`): KL penalty temperature coefficient.
- `labelSmoothing` (`float`): Label smoothing epsilon in [0, 0.5) (0.0 = standard DPO, >0 = conservative cDPO).

Returns: Mean batch DPO/cDPO loss.

```up
import { dpoBatchLoss } from up.ml

func main() {
    out = dpoBatchLoss([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 0.1, 0.0)
    print(out)
}
```

### `func ipoLossScalar(piChosenLogp: float, piRejectedLogp: float, refChosenLogp: float, refRejectedLogp: float, beta: float) -> float`

Compute Identity Preference Optimization (IPO, Azar et al.) squared margin loss resistant to DPO overfitting.

Parameters:

- `piChosenLogp` (`float`): Policy log-probability on chosen response.
- `piRejectedLogp` (`float`): Policy log-probability on rejected response.
- `refChosenLogp` (`float`): Reference log-probability on chosen response.
- `refRejectedLogp` (`float`): Reference log-probability on rejected response.
- `beta` (`float`): Regularization temperature (target margin is 1 / (2 * beta)).

Returns: Non-negative scalar IPO loss.

```up
import { ipoLossScalar } from up.ml

func main() {
    out = ipoLossScalar(0.5, 0.5, 0.5, 0.5, 0.1)
    print(out)
}
```

### `func ktoLossScalar(piLogp: float, refLogp: float, klEstimate: float, isDesirable: bool, beta: float = 0.1, lambdaD: float = 1.0, lambdaU: float = 1.0) -> float`

Compute Kahneman-Tversky Optimization (KTO, Ethayarajh et al.) loss from unpaired binary thumbs-up/down feedback.

Parameters:

- `piLogp` (`float`): Policy log-probability on the completion.
- `refLogp` (`float`): Reference log-probability on the completion.
- `klEstimate` (`float`): Running estimate of KL(pi || ref) across the batch (non-negative).
- `isDesirable` (`bool`): True for positive (thumbs-up) feedback, false for undesirable (thumbs-down) feedback.
- `beta` (`float`): Inverse temperature controlling risk aversion.
- `lambdaD` (`float`): Desirable loss weight (defaults to 1.0).
- `lambdaU` (`float`): Undesirable loss weight (defaults to 1.0).

Returns: Non-negative scalar KTO loss.

```up
import { ktoLossScalar } from up.ml

func main() {
    out = ktoLossScalar(0.5, 0.5, 0.5, false, 0.1, 1.0, 1.0)
    print(out)
}
```

### `func orpoLossScalar(sftNll: float, chosenAvgLogp: float, rejectedAvgLogp: float, lambdaOr: float = 0.1) -> float`

Compute Odds Ratio Preference Optimization (ORPO, Hong et al.) monolithic reference-free SFT + preference loss.

Parameters:

- `sftNll` (`float`): Supervised negative log-likelihood on the chosen response.
- `chosenAvgLogp` (`float`): Length-normalized average log-probability of the chosen response (negative).
- `rejectedAvgLogp` (`float`): Length-normalized average log-probability of the rejected response (negative).
- `lambdaOr` (`float`): Weight on the log-odds-ratio preference term (defaults to 0.1).

Returns: Combined scalar ORPO loss.

```up
import { orpoLossScalar } from up.ml

func main() {
    out = orpoLossScalar(0.5, 0.5, 0.5, 0.1)
    print(out)
}
```

### `func simpoLossScalar(chosenAvgLogp: float, rejectedAvgLogp: float, beta: float = 2.0, gamma: float = 0.5) -> float`

Compute Simple Preference Optimization (SimPO, Meng et al.) reference-free length-normalized preference loss.

Parameters:

- `chosenAvgLogp` (`float`): Length-normalized average log-prob of the chosen response.
- `rejectedAvgLogp` (`float`): Length-normalized average log-prob of the rejected response.
- `beta` (`float`): Reward scaling temperature (typically 2.0 to 2.5).
- `gamma` (`float`): Target reward margin (typically 0.5 to 1.5).

Returns: Non-negative scalar SimPO loss.

```up
import { simpoLossScalar } from up.ml

func main() {
    out = simpoLossScalar(0.5, 0.5, 2.0, 0.5)
    print(out)
}
```

### `func cpoLossScalar(piChosenLogp: float, piRejectedLogp: float, sftNll: float, beta: float = 0.1, sftWeight: float = 1.0) -> float`

Compute Contrastive Preference Optimization (CPO) reference-free preference loss plus NLL regularizer.

Parameters:

- `piChosenLogp` (`float`): Policy log-probability of the chosen completion.
- `piRejectedLogp` (`float`): Policy log-probability of the rejected completion.
- `sftNll` (`float`): Negative log-likelihood on the chosen completion.
- `beta` (`float`): Preference temperature (defaults to 0.1).
- `sftWeight` (`float`): Weight on the NLL behavior cloning term (defaults to 1.0).

Returns: Combined scalar CPO loss.

```up
import { cpoLossScalar } from up.ml

func main() {
    out = cpoLossScalar(0.5, 0.5, 0.5, 0.1, 1.0)
    print(out)
}
```

### `func rlhfPpoReward(rawReward: float, piLogp: float, refLogp: float, klCoef: float) -> float`

Compute RLHF PPO KL-penalized reward: r_total = rawReward - klCoef * (piLogp - refLogp).

Parameters:

- `rawReward` (`float`): Scalar score from the reward model or verifier.
- `piLogp` (`float`): Policy log-probability of the completion.
- `refLogp` (`float`): Frozen reference policy log-probability.
- `klCoef` (`float`): KL divergence penalty weight.

Returns: KL-regularized scalar reward.

```up
import { rlhfPpoReward } from up.ml

func main() {
    out = rlhfPpoReward(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `class AdaptiveKlController`

Adaptive KL penalty controller adjusting beta dynamically to track a target KL divergence during RLHF.

Parameters:

- `initKlCoef` (`float`): Initial KL penalty coefficient beta.
- `targetKl` (`float`): Desired per-step KL divergence target (for example, 0.05).
- `horizon` (`float`): Adaptation horizon controlling adjustment damping (defaults to 1000.0).

```up
import { AdaptiveKlController } from up.ml

func main() {
    obj = AdaptiveKlController(0.05, 0.05, 1000.0)
    res = obj.update(0.5, 1)
    print(res)
}
```

#### `AdaptiveKlController.init(initKlCoef: float = 0.05, targetKl: float = 0.05, horizon: float = 1000.0)`

Initialize an AdaptiveKlController.

Parameters:

- `initKlCoef` (`float`): Initial KL penalty coefficient beta.
- `targetKl` (`float`): Desired per-step KL divergence target (for example, 0.05).
- `horizon` (`float`): Adaptation horizon controlling adjustment damping (defaults to 1000.0).

#### `AdaptiveKlController.update(currentKl: float, nSteps: int = 1) -> float`

Update the KL coefficient given the observed batch KL divergence and batch step size.

Parameters:

- `currentKl` (`float`): Observed mean KL divergence.
- `nSteps` (`int`): Number of samples in the update step.

Returns: Updated KL coefficient.

### `func dapoClipHigherLoss(newLogps: List<float>, oldLogps: List<float>, advantages: List<float>, clipLow: float = 0.2, clipHigh: float = 0.28) -> float`

Compute DAPO (Decoupled Clip and Dynamic Sampling Policy Optimization) asymmetric clip-higher surrogate loss.

Parameters:

- `newLogps` (`List<float>`): Current policy log-probabilities.
- `oldLogps` (`List<float>`): Behavior policy log-probabilities.
- `advantages` (`List<float>`): Group-normalized advantage estimates.
- `clipLow` (`float`): Lower ratio clipping margin epsilon_low (for example, 0.2).
- `clipHigh` (`float`): Higher ratio clipping margin epsilon_high (for example, 0.28 to preserve exploration entropy).

Returns: Mean DAPO clipped surrogate loss.

```up
import { dapoClipHigherLoss } from up.ml

func main() {
    out = dapoClipHigherLoss([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 0.2, 0.28)
    print(out)
}
```

### `func bestOfNSelect(candidates: List<str>, rewards: List<float>) -> int`

Perform Best-of-N (rejection sampling) test-time alignment by selecting the candidate with highest reward score.

Parameters:

- `candidates` (`List<str>`): Candidate response strings.
- `rewards` (`List<float>`): Corresponding scalar reward model or verifier scores.

Returns: Index of the highest-scoring candidate (or -1 if empty).

```up
import { bestOfNSelect } from up.ml

func main() {
    out = bestOfNSelect(["a", "b"], [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

## Classical ML {#regression}

Source: `src/regression.up`. StandardScaler, PCA, KNN, Ridge/Lasso LinearRegression, LogisticRegression, KMeans, DataLoader, and metrics.

```up
import { LinearRegression } from up.ml

func main() {
    lr = LinearRegression(0.01, 0.0)
    lr.fit([[1.0], [2.0], [3.0], [4.0]], [3.0, 5.0, 7.0, 9.0], 0.05, 200)
    print("Predicted x=5:", lr.predict([[5.0]])[0])
}
```

### `func r2Score(yTrue: List<float>, yPred: List<float>) -> float`

Compute the coefficient of determination (R2) between ground-truth and predicted values.

Parameters:

- `yTrue` (`List<float>`): Ground-truth target values.
- `yPred` (`List<float>`): Predicted values.

Returns: R2 score (1.0 indicates a perfect fit).

```up
import { r2Score } from up.ml

func main() {
    out = r2Score([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func mseScore(yTrue: List<float>, yPred: List<float>) -> float`

Compute the Mean Squared Error (MSE) between ground-truth and predicted values.

Parameters:

- `yTrue` (`List<float>`): Ground-truth target values.
- `yPred` (`List<float>`): Predicted values.

Returns: Non-negative MSE scalar.

```up
import { mseScore } from up.ml

func main() {
    out = mseScore([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func rmseScore(yTrue: List<float>, yPred: List<float>) -> float`

Compute the Root Mean Squared Error (RMSE) between ground-truth and predicted values.

Parameters:

- `yTrue` (`List<float>`): Ground-truth target values.
- `yPred` (`List<float>`): Predicted values.

Returns: Non-negative RMSE scalar.

```up
import { rmseScore } from up.ml

func main() {
    out = rmseScore([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func maeScore(yTrue: List<float>, yPred: List<float>) -> float`

Compute the Mean Absolute Error (MAE) between ground-truth and predicted values.

Parameters:

- `yTrue` (`List<float>`): Ground-truth target values.
- `yPred` (`List<float>`): Predicted values.

Returns: Non-negative MAE scalar.

```up
import { maeScore } from up.ml

func main() {
    out = maeScore([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func accuracyScore(yTrue: List<int>, yPred: List<int>) -> float`

Compute classification accuracy as the fraction of matching integer labels.

Parameters:

- `yTrue` (`List<int>`): Ground-truth integer class labels.
- `yPred` (`List<int>`): Predicted integer class labels.

Returns: Accuracy in [0.0, 1.0].

```up
import { accuracyScore } from up.ml

func main() {
    out = accuracyScore([1, 2, 3, 4], [1, 2, 3, 4])
    print(out)
}
```

### `func precisionScore(yTrue: List<int>, yPred: List<int>, positiveClass: int) -> float`

Compute precision TP / (TP + FP) for a specified positive class label.

Parameters:

- `yTrue` (`List<int>`): Ground-truth integer class labels.
- `yPred` (`List<int>`): Predicted integer class labels.
- `positiveClass` (`int`): Integer label treated as positive.

Returns: Precision in [0.0, 1.0].

```up
import { precisionScore } from up.ml

func main() {
    out = precisionScore([1, 2, 3, 4], [1, 2, 3, 4], 4)
    print(out)
}
```

### `func recallScore(yTrue: List<int>, yPred: List<int>, positiveClass: int) -> float`

Compute recall TP / (TP + FN) for a specified positive class label.

Parameters:

- `yTrue` (`List<int>`): Ground-truth integer class labels.
- `yPred` (`List<int>`): Predicted integer class labels.
- `positiveClass` (`int`): Integer label treated as positive.

Returns: Recall in [0.0, 1.0].

```up
import { recallScore } from up.ml

func main() {
    out = recallScore([1, 2, 3, 4], [1, 2, 3, 4], 4)
    print(out)
}
```

### `func f1Score(yTrue: List<int>, yPred: List<int>, positiveClass: int) -> float`

Compute the harmonic mean F1 score for a specified positive class label.

Parameters:

- `yTrue` (`List<int>`): Ground-truth integer class labels.
- `yPred` (`List<int>`): Predicted integer class labels.
- `positiveClass` (`int`): Integer label treated as positive.

Returns: F1 score in [0.0, 1.0].

```up
import { f1Score } from up.ml

func main() {
    out = f1Score([1, 2, 3, 4], [1, 2, 3, 4], 4)
    print(out)
}
```

### `func confusionMatrix(yTrue: List<int>, yPred: List<int>, numClasses: int) -> List<List<int>>`

Build a numClasses x numClasses confusion matrix where entry [true][pred] counts occurrences.

Parameters:

- `yTrue` (`List<int>`): Ground-truth integer labels in [0, numClasses).
- `yPred` (`List<int>`): Predicted integer labels in [0, numClasses).
- `numClasses` (`int`): Number of distinct classes.

Returns: 2D integer count matrix of shape [numClasses, numClasses].

```up
import { confusionMatrix } from up.ml

func main() {
    out = confusionMatrix([1, 2, 3, 4], [1, 2, 3, 4], 4)
    print(out)
}
```

### `func trainTestSplit(n: int, testRatio: float, seed: int) -> List<List<int>>`

Partition sample indices [0, n) into deterministically shuffled train and test index lists.

Parameters:

- `n` (`int`): Total number of dataset samples.
- `testRatio` (`float`): Fraction of samples reserved for testing in (0, 1).
- `seed` (`int`): Deterministic PRNG seed for Fisher-Yates shuffling.

Returns: 2 element list [trainIndices, testIndices].

```up
import { trainTestSplit } from up.ml

func main() {
    out = trainTestSplit(4, 0.5, 42)
    print(out)
}
```

### `class DataLoader`

Minibatch index iterator supporting deterministic epoch shuffling.

Parameters:

- `numSamples` (`int`): Total number of dataset items.
- `batchSize` (`int`): Number of sample indices yielded per batch.
- `shuffle` (`bool`): Whether to Fisher-Yates shuffle indices on each reset.
- `seed` (`int`): Deterministic PRNG seed.

```up
import { DataLoader } from up.ml

func main() {
    obj = DataLoader(4, 8, false, 42)
    obj.shuffleOrder()
}
```

#### `DataLoader.init(numSamples: int, batchSize: int, shuffle: bool, seed: int)`

Initialize a DataLoader over numSamples items with a fixed batchSize.

Parameters:

- `numSamples` (`int`): Total number of dataset items.
- `batchSize` (`int`): Number of sample indices yielded per batch.
- `shuffle` (`bool`): Whether to Fisher-Yates shuffle indices on each reset.
- `seed` (`int`): Deterministic PRNG seed.

#### `DataLoader.shuffleOrder() -> nil`

Shuffle the internal sample index order using deterministic Fisher-Yates swaps.

#### `DataLoader.reset() -> nil`

Reset the batch cursor to the start of the epoch and reshuffle if enabled.

#### `DataLoader.hasNext() -> bool`

Return whether at least one more minibatch remains in the current epoch.

Returns: True if nextBatch will return a non-empty list.

#### `DataLoader.nextBatch() -> List<int>`

Return the next list of sample indices and advance the cursor.

Returns: List of up to batchSize sample indices.

### `class StandardScaler`

Feature standardizer that centers each column to zero mean and unit standard deviation.

```up
import { StandardScaler } from up.ml

func main() {
    obj = StandardScaler()
    obj.fit([])
}
```

#### `StandardScaler.init()`

Initialize an empty StandardScaler before fitting.

#### `StandardScaler.fit(xs: List<List<float>>) -> nil`

Compute per-feature means and standard deviations from a 2D dataset.

Parameters:

- `xs` (`List<List<float>>`): List of feature rows.

#### `StandardScaler.transform(xs: List<List<float>>) -> List<List<float>>`

Standardize every row in xs using the statistics learned by fit.

Parameters:

- `xs` (`List<List<float>>`): Input feature rows.

Returns: Standardized feature matrix.

### `class LinearRegression`

Gradient-descent linear regression model supporting L1 (Lasso) and L2 (Ridge) regularization.

Parameters:

- `l2Reg` (`float`): L2 Ridge regularization strength.
- `l1Reg` (`float`): L1 Lasso regularization strength.

```up
import { LinearRegression } from up.ml

func main() {
    obj = LinearRegression(0.5, 0.5)
    obj.fit([], [0.1, 0.2, 0.3, 0.4], 0.001, 10)
}
```

#### `LinearRegression.init(l2Reg: float, l1Reg: float)`

Initialize a LinearRegression estimator with optional L2 and L1 penalties.

Parameters:

- `l2Reg` (`float`): L2 Ridge regularization strength.
- `l1Reg` (`float`): L1 Lasso regularization strength.

#### `LinearRegression.fit(xs: List<List<float>>, ys: List<float>, lr: float, epochs: int) -> nil`

Fit model weights and bias via batch gradient descent on MSE plus regularization.

Parameters:

- `xs` (`List<List<float>>`): Training feature rows.
- `ys` (`List<float>`): Target regression values.
- `lr` (`float`): Learning rate.
- `epochs` (`int`): Number of gradient descent passes.

#### `LinearRegression.predict(xs: List<List<float>>) -> List<float>`

Predict continuous scalar targets for each feature row in xs.

Parameters:

- `xs` (`List<List<float>>`): Feature rows to score.

Returns: Predicted scalar values.

### `class LogisticRegression`

Binary logistic regression classifier trained with gradient descent and optional L2 decay.

Parameters:

- `l2Reg` (`float`): L2 penalty weight.

```up
import { LogisticRegression } from up.ml

func main() {
    obj = LogisticRegression(0.5)
    obj.fit([], [1, 2, 3, 4], 0.001, 10)
}
```

#### `LogisticRegression.init(l2Reg: float)`

Initialize a LogisticRegression classifier with L2 regularization strength.

Parameters:

- `l2Reg` (`float`): L2 penalty weight.

#### `LogisticRegression.fit(xs: List<List<float>>, ys: List<int>, lr: float, epochs: int) -> nil`

Fit binary logistic regression weights via batch gradient descent on binary cross-entropy.

Parameters:

- `xs` (`List<List<float>>`): Training feature rows.
- `ys` (`List<int>`): Binary integer class labels (0 or 1).
- `lr` (`float`): Learning rate.
- `epochs` (`int`): Number of optimization iterations.

#### `LogisticRegression.predictProba(xs: List<List<float>>) -> List<float>`

Predict positive-class probabilities in (0, 1) for each feature row.

Parameters:

- `xs` (`List<List<float>>`): Feature rows to score.

Returns: Positive-class probabilities.

#### `LogisticRegression.predict(xs: List<List<float>>) -> List<int>`

Predict binary class labels (0 or 1) using a 0.5 probability threshold.

Parameters:

- `xs` (`List<List<float>>`): Feature rows to classify.

Returns: Predicted integer class labels.

### `class KMeans`

Unsupervised K-Means clustering algorithm using Euclidean distance and Lloyd iterations.

Parameters:

- `k` (`int`): Number of clusters.

```up
import { KMeans } from up.ml

func main() {
    obj = KMeans(3)
    res = obj.fit([], 4)
    print(res)
}
```

#### `KMeans.init(k: int)`

Initialize a KMeans clusterer with the target number of clusters k.

Parameters:

- `k` (`int`): Number of clusters.

#### `KMeans.fit(xs: List<List<float>>, maxIter: int) -> List<int>`

Fit cluster centroids on xs and return the assigned cluster index for each sample.

Parameters:

- `xs` (`List<List<float>>`): Input feature rows.
- `maxIter` (`int`): Maximum number of Lloyd update iterations.

Returns: Cluster assignments in [0, k).

### `class Pca`

Principal Component Analysis using covariance power iteration and Hotelling deflation.

Parameters:

- `numComponents` (`int`): Number of principal components to retain.

```up
import { Pca } from up.ml

func main() {
    obj = Pca(4)
    obj.fit([], 4)
}
```

#### `Pca.init(numComponents: int)`

Initialize a Pca projector targeting numComponents orthogonal directions.

Parameters:

- `numComponents` (`int`): Number of principal components to retain.

#### `Pca.fit(xs: List<List<float>>, iters: int) -> nil`

Fit principal axes and explained variances on a 2D feature matrix xs.

Parameters:

- `xs` (`List<List<float>>`): Input feature rows of shape [n, d].
- `iters` (`int`): Number of power-iteration steps per component.

#### `Pca.transform(xs: List<List<float>>) -> List<List<float>>`

Project feature rows xs onto the learned principal components.

Parameters:

- `xs` (`List<List<float>>`): Input feature rows of shape [n, d].

Returns: Reduced feature matrix of shape [n, numComponents].

### `class KnnClassifier`

Non-parametric k-Nearest Neighbors classifier using Euclidean distance and majority voting.

Parameters:

- `k` (`int`): Number of nearest neighbors to consider.

```up
import { KnnClassifier } from up.ml

func main() {
    obj = KnnClassifier(3)
    obj.fit([], [1, 2, 3, 4])
}
```

#### `KnnClassifier.init(k: int)`

Initialize a KnnClassifier that votes across the k closest training samples.

Parameters:

- `k` (`int`): Number of nearest neighbors to consider.

#### `KnnClassifier.fit(xs: List<List<float>>, ys: List<int>) -> nil`

Store training feature vectors and integer class labels.

Parameters:

- `xs` (`List<List<float>>`): Training feature rows.
- `ys` (`List<int>`): Training integer class labels.

#### `KnnClassifier.predict(xs: List<List<float>>) -> List<int>`

Predict integer class labels for each query row in xs.

Parameters:

- `xs` (`List<List<float>>`): Query feature rows.

Returns: Predicted integer class labels.

## RL Environments, Replay & Advantage Estimators {#rl-envs}

Source: `src/rl_envs.up`. BanditEnv, CartPoleEnv, GridWorldEnv, ContinuousPendulumEnv, ReplayBuffer, PrioritizedReplayBuffer, GAE, PPO/GRPO losses, and exploration schedules.

```up
import { CartPoleEnv, computeGae } from up.ml

func main() {
    env = CartPoleEnv()
    obs = env.reset()
    step = env.step(1)
    adv = computeGae([1.0, 1.0, 0.0], [0.5, 0.6, 0.4, 0.0], [0.0, 0.0, 1.0], 0.99, 0.95)
    print("obs dim:", len(obs), "step len:", len(step), "GAE[0]:", adv[0])
}
```

### `class BanditEnv`

Stochastic multi-armed bandit environment with deterministic PRNG noise.

Parameters:

- `means` (`List<float>`): Expected reward for each arm.
- `seed` (`int`): Initial PRNG state.

```up
import { BanditEnv } from up.ml

func main() {
    obj = BanditEnv([0.1, 0.2, 0.3, 0.4], 42)
    res = obj.step(4)
    print(res)
}
```

#### `BanditEnv.init(means: List<float>, seed: int)`

Initialize a multi-armed bandit with per-arm expected rewards and RNG seed.

Parameters:

- `means` (`List<float>`): Expected reward for each arm.
- `seed` (`int`): Initial PRNG state.

#### `BanditEnv.step(action: int) -> float`

Pull the specified arm and return a noisy scalar reward.

Parameters:

- `action` (`int`): Zero-based arm index.

Returns: Observed scalar reward.

### `class CartPoleEnv`

Classic CartPole continuous-state control environment with 2 discrete actions.

```up
import { CartPoleEnv } from up.ml

func main() {
    obj = CartPoleEnv()
    res = obj.reset()
    print(res)
}
```

#### `CartPoleEnv.init()`

Initialize CartPole in its default near-upright starting state.

#### `CartPoleEnv.reset() -> List<float>`

Reset the cart and pole state and return the initial 4 element observation vector.

Returns: Initial state [x, xDot, theta, thetaDot].

#### `CartPoleEnv.step(action: int) -> List<float>`

Advance physics by a 20ms step using action 0 (left) or 1 (right).

Parameters:

- `action` (`int`): Discrete control action (0 pushes left, 1 pushes right).

Returns: 6 element list [x, xDot, theta, thetaDot, reward, done].

### `class GridWorldEnv`

Deterministic 2D GridWorld navigation environment for tabular Q-Learning, SARSA, and policy gradient benchmarks.

Parameters:

- `width` (`int`): Number of grid columns.
- `height` (`int`): Number of grid rows.
- `maxSteps` (`int`): Maximum episode horizon before truncation.

```up
import { GridWorldEnv } from up.ml

func main() {
    obj = GridWorldEnv(4, 4, 40)
    res = obj.reset()
    print(res)
}
```

#### `GridWorldEnv.init(width: int = 4, height: int = 4, maxSteps: int = 40)`

Construct a width x height GridWorld with start at (0, 0) and goal at (height-1, width-1).

Parameters:

- `width` (`int`): Number of grid columns.
- `height` (`int`): Number of grid rows.
- `maxSteps` (`int`): Maximum episode horizon before truncation.

#### `GridWorldEnv.reset() -> int`

Reset agent position to (0, 0) and return the flattened integer state index.

Returns: State index 0.

#### `GridWorldEnv.numStates() -> int`

Return total discrete state count (width * height).

Returns: Number of states.

#### `GridWorldEnv.step(action: int) -> List<float>`

Apply action (0=up, 1=right, 2=down, 3=left) and return [nextState, reward, done].

Parameters:

- `action` (`int`): Discrete directional action in {0, 1, 2, 3}.

Returns: 3 element float list [float(nextState), reward, done].

### `class ContinuousPendulumEnv`

Continuous-action inverted pendulum swing-up environment for DDPG, TD3, and SAC agents.

Parameters:

- `maxSteps` (`int`): Maximum steps per episode.

```up
import { ContinuousPendulumEnv } from up.ml

func main() {
    obj = ContinuousPendulumEnv(100)
    res = obj.reset()
    print(res)
}
```

#### `ContinuousPendulumEnv.init(maxSteps: int = 100)`

Construct a ContinuousPendulumEnv with continuous torque in [-2.0, 2.0].

Parameters:

- `maxSteps` (`int`): Maximum steps per episode.

#### `ContinuousPendulumEnv.reset() -> List<float>`

Reset angle and angular velocity and return [cos(theta), sin(theta), thetaDot].

Returns: 3 element continuous observation vector.

#### `ContinuousPendulumEnv.step(torque: float) -> List<float>`

Apply continuous torque clamped to [-2.0, 2.0] and return [cosT, sinT, thetaDot, reward, done].

Parameters:

- `torque` (`float`): Continuous scalar control action.

Returns: 5 element float list [cos(theta), sin(theta), thetaDot, reward, done].

### `func computeDiscountedReturns(rewards: List<float>, dones: List<float>, gamma: float) -> List<float>`

Compute Monte Carlo discounted returns G_t = sum_{k>=0} gamma^k * r_{t+k} over a trajectory.

Parameters:

- `rewards` (`List<float>`): Per-step rewards.
- `dones` (`List<float>`): Per-step terminal flags (1.0 when terminal, 0.0 otherwise).
- `gamma` (`float`): Discount factor in (0, 1].

Returns: Per-step discounted return list.

```up
import { computeDiscountedReturns } from up.ml

func main() {
    out = computeDiscountedReturns([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 1.0)
    print(out)
}
```

### `func computeGae(rewards: List<float>, values: List<float>, dones: List<float>, gamma: float, lam: float) -> List<float>`

Compute Generalized Advantage Estimation (GAE) over a rollout trajectory.

Parameters:

- `rewards` (`List<float>`): Per-step rewards.
- `values` (`List<float>`): Per-step value function estimates.
- `dones` (`List<float>`): Per-step terminal flags (1.0 when terminal, 0.0 otherwise).
- `gamma` (`float`): Discount factor in (0, 1].
- `lam` (`float`): GAE lambda smoothing factor in [0, 1].

Returns: Per-step advantage estimates.

```up
import { computeGae } from up.ml

func main() {
    out = computeGae([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 1.0, 0.5)
    print(out)
}
```

### `func polyakUpdate(targetParams: List<Tensor>, onlineParams: List<Tensor>, tau: float) -> nil`

Soft-update target network parameters toward online parameters via Polyak averaging: target = (1 - tau) * target + tau * online.

Parameters:

- `targetParams` (`List<Tensor>`): Target network parameter tensors updated in place.
- `onlineParams` (`List<Tensor>`): Online network parameter tensors.
- `tau` (`float`): Interpolation weight in (0, 1].

```up
import { polyakUpdate } from up.ml

func main() {
    polyakUpdate([x], [x], 0.5)
}
```

### `func ppoClippedLoss(newLogps: List<float>, oldLogps: List<float>, advantages: List<float>, clipEps: float) -> float`

Compute the Proximal Policy Optimization clipped surrogate objective loss.

Parameters:

- `newLogps` (`List<float>`): Log-probabilities under the updated policy.
- `oldLogps` (`List<float>`): Log-probabilities under the behavior policy.
- `advantages` (`List<float>`): Advantage estimates for each transition.
- `clipEps` (`float`): Symmetric ratio clipping epsilon (for example, 0.2).

Returns: Mean clipped PPO surrogate loss.

```up
import { ppoClippedLoss } from up.ml

func main() {
    out = ppoClippedLoss([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 1e-5)
    print(out)
}
```

### `func grpoGroupAdvantages(groupRewards: List<float>) -> List<float>`

Normalize rewards within a sampled group to compute GRPO relative advantages.

Parameters:

- `groupRewards` (`List<float>`): Scalar rewards for each completion in the group.

Returns: Zero-mean unit-variance relative advantages.

```up
import { grpoGroupAdvantages } from up.ml

func main() {
    out = grpoGroupAdvantages([0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func grpoLoss(newLogps: List<float>, oldLogps: List<float>, refLogps: List<float>, groupRewards: List<float>, clipEps: float, klBeta: float) -> float`

Compute Group Relative Policy Optimization loss with PPO clipping and KL regularization.

Parameters:

- `newLogps` (`List<float>`): Log-probabilities under the current policy.
- `oldLogps` (`List<float>`): Log-probabilities under the sampling policy.
- `refLogps` (`List<float>`): Log-probabilities under the frozen reference policy.
- `groupRewards` (`List<float>`): Scalar rewards for each sample in the group.
- `clipEps` (`float`): PPO ratio clipping bound.
- `klBeta` (`float`): Weight on the reference KL divergence penalty.

Returns: Combined scalar GRPO loss.

```up
import { grpoLoss } from up.ml

func main() {
    out = grpoLoss([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 1e-5, 0.1)
    print(out)
}
```

### `class ReplayBuffer`

Circular experience replay buffer storing (state, action, reward, nextState, done) transitions.

Parameters:

- `capacity` (`int`): Maximum number of transitions retained before overwriting oldest entries.
- `seed` (`int`): PRNG seed for random batch index sampling.

```up
import { ReplayBuffer } from up.ml

func main() {
    obj = ReplayBuffer(4, 42)
    obj.push([0.1, 0.2, 0.3, 0.4], 4, 0.5, [0.1, 0.2, 0.3, 0.4], false)
}
```

#### `ReplayBuffer.init(capacity: int, seed: int)`

Initialize a fixed-capacity ReplayBuffer with a deterministic sampling seed.

Parameters:

- `capacity` (`int`): Maximum number of transitions retained before overwriting oldest entries.
- `seed` (`int`): PRNG seed for random batch index sampling.

#### `ReplayBuffer.push(state: List<float>, action: int, reward: float, nextState: List<float>, done: bool) -> nil`

Push a single transition into the ring buffer, overwriting the oldest entry when full.

Parameters:

- `state` (`List<float>`): Starting observation vector.
- `action` (`int`): Action taken.
- `reward` (`float`): Observed scalar reward.
- `nextState` (`List<float>`): Resulting observation vector.
- `done` (`bool`): Whether the episode terminated.

#### `ReplayBuffer.size() -> int`

Return the current number of stored transitions.

Returns: Stored transition count in [0, capacity].

#### `ReplayBuffer.sampleIndices(batchSize: int) -> List<int>`

Sample batchSize transition indices uniformly at random with replacement.

Parameters:

- `batchSize` (`int`): Number of indices to draw.

Returns: List of buffer indices in [0, size()).

### `class PrioritizedReplayBuffer`

Proportional Prioritized Experience Replay (PER) buffer sampling transitions weighted by TD-error priority^alpha.

Parameters:

- `capacity` (`int`): Maximum number of transitions stored.
- `alpha` (`float`): Priority exponent in [0, 1] (0 = uniform, 1 = full prioritization).
- `seed` (`int`): Deterministic RNG seed.

```up
import { PrioritizedReplayBuffer } from up.ml

func main() {
    obj = PrioritizedReplayBuffer(4, 0.6, 31)
    obj.push([0.1, 0.2, 0.3, 0.4], 4, 0.5, [0.1, 0.2, 0.3, 0.4], false, 1.0)
}
```

#### `PrioritizedReplayBuffer.init(capacity: int, alpha: float = 0.6, seed: int = 31)`

Initialize a PrioritizedReplayBuffer.

Parameters:

- `capacity` (`int`): Maximum number of transitions stored.
- `alpha` (`float`): Priority exponent in [0, 1] (0 = uniform, 1 = full prioritization).
- `seed` (`int`): Deterministic RNG seed.

#### `PrioritizedReplayBuffer.push(state: List<float>, action: int, reward: float, nextState: List<float>, done: bool, priority: float = 1.0) -> nil`

Insert a transition with an explicit initial priority (for example, |td_error| + eps).

Parameters:

- `state` (`List<float>`): Starting observation.
- `action` (`int`): Action taken.
- `reward` (`float`): Observed scalar reward.
- `nextState` (`List<float>`): Next observation.
- `done` (`bool`): Terminal flag.
- `priority` (`float`): Positive priority score.

#### `PrioritizedReplayBuffer.updatePriority(idx: int, priority: float) -> nil`

Update the stored priority for transition index idx after re-evaluating its TD error.

Parameters:

- `idx` (`int`): Transition buffer index.
- `priority` (`float`): New positive priority score.

#### `PrioritizedReplayBuffer.sampleIndices(batchSize: int) -> List<int>`

Sample batchSize transition indices proportionally to their stored priorities.

Parameters:

- `batchSize` (`int`): Number of indices to draw.

Returns: List of sampled buffer indices.

### `class EpsilonGreedySchedule`

Linear epsilon-greedy exploration decay schedule for value-based RL agents.

Parameters:

- `startEps` (`float`): Initial exploration probability at step 0.
- `endEps` (`float`): Final minimum exploration probability.
- `decaySteps` (`int`): Number of steps over which epsilon decays linearly.

```up
import { EpsilonGreedySchedule } from up.ml

func main() {
    obj = EpsilonGreedySchedule(1e-5, 1e-5, 4)
    res = obj.valueAt(4)
    print(res)
}
```

#### `EpsilonGreedySchedule.init(startEps: float, endEps: float, decaySteps: int)`

Initialize an EpsilonGreedySchedule decaying linearly from startEps to endEps.

Parameters:

- `startEps` (`float`): Initial exploration probability at step 0.
- `endEps` (`float`): Final minimum exploration probability.
- `decaySteps` (`int`): Number of steps over which epsilon decays linearly.

#### `EpsilonGreedySchedule.valueAt(step: int) -> float`

Return the exploration probability epsilon at a given environment step.

Parameters:

- `step` (`int`): Current zero-based environment step.

Returns: Exploration probability clamped to [endEps, startEps].

## Reinforcement Learning Agents {#rl}

Source: `src/rl.up`. Q-Learning, SARSA, DQN, Double DQN, REINFORCE, A2C, PPO, TD3, and SAC agents.

```up
import { AutogradEngine, deviceCpu, CartPoleEnv, Td3Agent } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 7)
    env = CartPoleEnv()
    agent = Td3Agent(eng, 4, 16, 2.0, 0.005, 2)
    obs = env.reset()
    act = agent.selectAction(obs)
    print("TD3 action:", act)
}
```

### `class QLearningAgent`

Off-policy tabular Q-Learning agent for discrete MDPs such as GridWorldEnv.

Parameters:

- `numStates` (`int`): Discrete state space cardinality.
- `numActions` (`int`): Discrete action space cardinality.
- `alpha` (`float`): TD step size learning rate.
- `gamma` (`float`): Discount factor.
- `seed` (`int`): Deterministic exploration RNG seed.

```up
import { QLearningAgent } from up.ml

func main() {
    obj = QLearningAgent(4, 4, 0.2, 0.95, 11)
    res = obj.selectAction(4, 1e-5)
    print(res)
}
```

#### `QLearningAgent.init(numStates: int, numActions: int, alpha: float = 0.2, gamma: float = 0.95, seed: int = 11)`

Initialize a QLearningAgent with zero-initialized Q-table.

Parameters:

- `numStates` (`int`): Discrete state space cardinality.
- `numActions` (`int`): Discrete action space cardinality.
- `alpha` (`float`): TD step size learning rate.
- `gamma` (`float`): Discount factor.
- `seed` (`int`): Deterministic exploration RNG seed.

#### `QLearningAgent.selectAction(state: int, eps: float) -> int`

Select an action using an epsilon-greedy policy over Q(state, a).

Parameters:

- `state` (`int`): Integer state index.
- `eps` (`float`): Exploration probability in [0, 1].

Returns: Chosen action index.

#### `QLearningAgent.update(state: int, action: int, reward: float, nextState: int, done: bool) -> float`

Apply an off-policy Bellman optimality TD update and return the TD error.

Parameters:

- `state` (`int`): Starting state index.
- `action` (`int`): Action taken.
- `reward` (`float`): Observed scalar reward.
- `nextState` (`int`): Resulting state index.
- `done` (`bool`): True if transition terminated the episode.

Returns: Signed temporal-difference error.

### `class SarsaAgent`

On-policy tabular SARSA agent updating Q(s, a) toward the actually executed next action Q(s', a').

Parameters:

- `numStates` (`int`): Discrete state count.
- `numActions` (`int`): Discrete action count.
- `alpha` (`float`): Learning rate.
- `gamma` (`float`): Discount factor.
- `seed` (`int`): Deterministic exploration seed.

```up
import { SarsaAgent } from up.ml

func main() {
    obj = SarsaAgent(4, 4, 0.2, 0.95, 19)
    res = obj.selectAction(4, 1e-5)
    print(res)
}
```

#### `SarsaAgent.init(numStates: int, numActions: int, alpha: float = 0.2, gamma: float = 0.95, seed: int = 19)`

Initialize a SarsaAgent with zero-initialized Q-table.

Parameters:

- `numStates` (`int`): Discrete state count.
- `numActions` (`int`): Discrete action count.
- `alpha` (`float`): Learning rate.
- `gamma` (`float`): Discount factor.
- `seed` (`int`): Deterministic exploration seed.

#### `SarsaAgent.selectAction(state: int, eps: float) -> int`

Select an epsilon-greedy action for the given discrete state.

Parameters:

- `state` (`int`): State index.
- `eps` (`float`): Exploration probability.

Returns: Action index.

#### `SarsaAgent.update(state: int, action: int, reward: float, nextState: int, nextAction: int, done: bool) -> float`

Apply an on-policy SARSA TD update using the chosen nextAction.

Parameters:

- `state` (`int`): Starting state.
- `action` (`int`): Action taken in state.
- `reward` (`float`): Observed scalar reward.
- `nextState` (`int`): Resulting state.
- `nextAction` (`int`): Next action chosen by the current policy.
- `done` (`bool`): Terminal flag.

Returns: Signed TD error.

### `class DqnAgent`

2 layer Deep Q-Network agent backed by AutogradEngine and AdamW.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used for forward and backward passes.
- `stateDim` (`int`): Observation vector length.
- `hidDim` (`int`): Hidden layer width.
- `numActions` (`int`): Number of discrete actions.
- `lr` (`float`): Optimizer learning rate.

```up
import { DqnAgent, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = DqnAgent(eng, 8, 8, 4, 0.001)
    res = obj.qValues([0.1, 0.2, 0.3, 0.4])
    print(res)
}
```

#### `DqnAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, numActions: int, lr: float)`

Construct a DqnAgent with a single ReLU hidden layer and AdamW optimizer.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine used for forward and backward passes.
- `stateDim` (`int`): Observation vector length.
- `hidDim` (`int`): Hidden layer width.
- `numActions` (`int`): Number of discrete actions.
- `lr` (`float`): Optimizer learning rate.

#### `DqnAgent.qValues(state: List<float>) -> Tensor`

Evaluate predicted Q-values for all actions given an observation vector.

Parameters:

- `state` (`List<float>`): Observation vector of length stateDim.

Returns: Tensor of shape [1, numActions] containing action-value estimates.

#### `DqnAgent.selectAction(state: List<float>, eps: float) -> int`

Choose an action using an epsilon-greedy policy over predicted Q-values.

Parameters:

- `state` (`List<float>`): Current observation vector.
- `eps` (`float`): Exploration probability in [0, 1].

Returns: Selected discrete action index.

#### `DqnAgent.trainStep(state: List<float>, action: int, reward: float, nextState: List<float>, done: bool, gamma: float) -> float`

Perform one temporal-difference Q-learning update on a single transition.

Parameters:

- `state` (`List<float>`): Starting observation.
- `action` (`int`): Action taken.
- `reward` (`float`): Observed scalar reward.
- `nextState` (`List<float>`): Resulting observation.
- `done` (`bool`): Whether the transition ended the episode.
- `gamma` (`float`): Discount factor.

Returns: Scalar MSE loss for the TD update.

### `class DoubleDqnAgent`

Double Deep Q-Network agent decoupling action selection (online net) from evaluation (Polyak target net).

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Observation dimension.
- `hidDim` (`int`): Hidden width.
- `numActions` (`int`): Discrete action count.
- `lr` (`float`): Learning rate.
- `tau` (`float`): Soft target Polyak update coefficient (defaults to 0.05).

```up
import { DoubleDqnAgent, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = DoubleDqnAgent(eng, 8, 8, 4, 0.001, 0.05)
    res = obj.onlineParams()
    print(res)
}
```

#### `DoubleDqnAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, numActions: int, lr: float, tau: float = 0.05)`

Construct a DoubleDqnAgent with synchronized online and target networks.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Observation dimension.
- `hidDim` (`int`): Hidden width.
- `numActions` (`int`): Discrete action count.
- `lr` (`float`): Learning rate.
- `tau` (`float`): Soft target Polyak update coefficient (defaults to 0.05).

#### `DoubleDqnAgent.onlineParams() -> List<Tensor>`

Return all trainable parameters of the online Q-network.

Returns: Online parameter list.

#### `DoubleDqnAgent.targetParams() -> List<Tensor>`

Return all parameters of the lagging target Q-network.

Returns: Target parameter list.

#### `DoubleDqnAgent.onlineQ(state: List<float>) -> Tensor`

Evaluate online Q-values for state.

Parameters:

- `state` (`List<float>`): Observation vector.

Returns: Q-value tensor [1, numActions].

#### `DoubleDqnAgent.targetQ(state: List<float>) -> Tensor`

Evaluate target Q-values for state.

Parameters:

- `state` (`List<float>`): Observation vector.

Returns: Target Q-value tensor [1, numActions].

#### `DoubleDqnAgent.trainStep(state: List<float>, action: int, reward: float, nextState: List<float>, done: bool, gamma: float) -> float`

Perform one Double DQN TD update and soft-update the target network via Polyak averaging.

Parameters:

- `state` (`List<float>`): Current state.
- `action` (`int`): Action executed.
- `reward` (`float`): Observed scalar reward.
- `nextState` (`List<float>`): Resulting state.
- `done` (`bool`): Terminal flag.
- `gamma` (`float`): Discount factor.

Returns: Scalar MSE TD loss.

### `class ReinforceAgent`

Monte Carlo REINFORCE policy-gradient agent with baseline normalization.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Observation dimension.
- `hidDim` (`int`): Hidden width.
- `numActions` (`int`): Discrete action count.
- `lr` (`float`): Policy optimizer learning rate.

```up
import { ReinforceAgent, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = ReinforceAgent(eng, 8, 8, 4, 0.01)
    res = obj.actionProbs([0.1, 0.2, 0.3, 0.4])
    print(res)
}
```

#### `ReinforceAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, numActions: int, lr: float = 0.01)`

Construct a ReinforceAgent with a 2 layer stochastic categorical policy network.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Observation dimension.
- `hidDim` (`int`): Hidden width.
- `numActions` (`int`): Discrete action count.
- `lr` (`float`): Policy optimizer learning rate.

#### `ReinforceAgent.actionProbs(state: List<float>) -> List<float>`

Compute softmax action probabilities for a single state.

Parameters:

- `state` (`List<float>`): Observation vector.

Returns: Probability distribution over actions summing to 1.0.

#### `ReinforceAgent.sampleAction(state: List<float>) -> int`

Sample an action from the categorical policy distribution.

Parameters:

- `state` (`List<float>`): Observation vector.

Returns: Sampled action index.

#### `ReinforceAgent.updateEpisode(states: List<List<float>>, actions: List<int>, rewards: List<float>, gamma: float = 0.99) -> float`

Run a full-episode REINFORCE update using baseline-normalized discounted returns.

Parameters:

- `states` (`List<List<float>>`): Trajectory state list.
- `actions` (`List<int>`): Executed action list.
- `rewards` (`List<float>`): Per-step rewards.
- `gamma` (`float`): Discount factor.

Returns: Scalar policy-gradient surrogate loss.

### `class A2cAgent`

Advantage Actor-Critic (A2C) agent with separate policy (actor) and state-value (critic) networks.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Observation vector length.
- `hidDim` (`int`): Hidden layer width.
- `numActions` (`int`): Discrete action count.
- `actorLr` (`float`): Actor learning rate.
- `criticLr` (`float`): Critic learning rate.

```up
import { A2cAgent, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = A2cAgent(eng, 8, 8, 4, 0.005, 0.01)
    res = obj.value([0.1, 0.2, 0.3, 0.4])
    print(res)
}
```

#### `A2cAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, numActions: int, actorLr: float = 0.005, criticLr: float = 0.01)`

Construct an A2cAgent with independent actor and critic optimizers.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Observation vector length.
- `hidDim` (`int`): Hidden layer width.
- `numActions` (`int`): Discrete action count.
- `actorLr` (`float`): Actor learning rate.
- `criticLr` (`float`): Critic learning rate.

#### `A2cAgent.value(state: List<float>) -> float`

Predict scalar state value V(s) from the critic network.

Parameters:

- `state` (`List<float>`): Observation vector.

Returns: Predicted state value.

#### `A2cAgent.logProb(state: List<float>, action: int) -> float`

Evaluate policy log-probability for a given (state, action) pair.

Parameters:

- `state` (`List<float>`): Observation vector.
- `action` (`int`): Action index.

Returns: Log probability log pi(action | state).

#### `A2cAgent.updateTrajectory(states: List<List<float>>, actions: List<int>, rewards: List<float>, dones: List<float>, gamma: float = 0.99, lam: float = 0.95) -> List<float>`

Perform one A2C update over a trajectory using GAE advantages and value-function regression.

Parameters:

- `states` (`List<List<float>>`): Trajectory observations.
- `actions` (`List<int>`): Executed actions.
- `rewards` (`List<float>`): Per-step rewards.
- `dones` (`List<float>`): Terminal flags (1.0 or 0.0).
- `gamma` (`float`): Discount factor.
- `lam` (`float`): GAE smoothing parameter.

Returns: 2 element list [policyLoss, valueLoss].

### `class PpoAgent`

Full Proximal Policy Optimization (PPO-Clip) agent combining GAE, clipped surrogate objective, and multi-epoch critic updates.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Observation dimension.
- `hidDim` (`int`): Hidden width.
- `numActions` (`int`): Discrete action count.
- `lr` (`float`): Learning rate.
- `clipEps` (`float`): PPO ratio clip bound (defaults to 0.2).
- `epochs` (`int`): Number of optimization epochs per rollout (defaults to 3).

```up
import { PpoAgent, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = PpoAgent(eng, 8, 8, 4, 0.005, 0.2, 3)
    res = obj.updateRollout([], [1, 2, 3, 4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 0.99, 0.95)
    print(res)
}
```

#### `PpoAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, numActions: int, lr: float = 0.005, clipEps: float = 0.2, epochs: int = 3)`

Construct a PpoAgent wrapping an actor-critic backbone with clipped updates.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Observation dimension.
- `hidDim` (`int`): Hidden width.
- `numActions` (`int`): Discrete action count.
- `lr` (`float`): Learning rate.
- `clipEps` (`float`): PPO ratio clip bound (defaults to 0.2).
- `epochs` (`int`): Number of optimization epochs per rollout (defaults to 3).

#### `PpoAgent.updateRollout(states: List<List<float>>, actions: List<int>, rewards: List<float>, dones: List<float>, gamma: float = 0.99, lam: float = 0.95) -> float`

Run multi-epoch PPO updates over a collected rollout and return the final clipped surrogate loss.

Parameters:

- `states` (`List<List<float>>`): Rollout states.
- `actions` (`List<int>`): Rollout actions.
- `rewards` (`List<float>`): Per-step rewards.
- `dones` (`List<float>`): Terminal flags.
- `gamma` (`float`): Discount factor.
- `lam` (`float`): GAE lambda.

Returns: Final clipped PPO surrogate objective value.

### `class Td3Agent`

Twin Delayed Deep Deterministic Policy Gradient (TD3) continuous-control agent with twin critics and delayed actor updates.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Continuous state dimension.
- `hidDim` (`int`): Hidden layer width.
- `actionScale` (`float`): Symmetric torque/action bound (for example, 2.0 for Pendulum).
- `lr` (`float`): Learning rate.
- `policyDelay` (`int`): Critic steps per delayed actor update (defaults to 2).

```up
import { Td3Agent, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = Td3Agent(eng, 8, 8, 2.0, 0.005, 2)
    res = obj.selectAction([0.1, 0.2, 0.3, 0.4])
    print(res)
}
```

#### `Td3Agent.init(eng: AutogradEngine, stateDim: int, hidDim: int, actionScale: float = 2.0, lr: float = 0.005, policyDelay: int = 2)`

Construct a Td3Agent for 1D continuous action control in [-actionScale, actionScale].

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Continuous state dimension.
- `hidDim` (`int`): Hidden layer width.
- `actionScale` (`float`): Symmetric torque/action bound (for example, 2.0 for Pendulum).
- `lr` (`float`): Learning rate.
- `policyDelay` (`int`): Critic steps per delayed actor update (defaults to 2).

#### `Td3Agent.selectAction(state: List<float>) -> float`

Compute deterministic squashed continuous action in [-actionScale, actionScale].

Parameters:

- `state` (`List<float>`): Continuous observation vector.

Returns: Continuous scalar action.

#### `Td3Agent.trainStep(state: List<float>, action: float, reward: float, nextState: List<float>, done: bool, gamma: float = 0.99) -> float`

Perform one TD3 twin-critic update with clipped double-Q target and delayed actor gradient step.

Parameters:

- `state` (`List<float>`): Starting continuous state.
- `action` (`float`): Continuous scalar action.
- `reward` (`float`): Observed scalar reward.
- `nextState` (`List<float>`): Next continuous state.
- `done` (`bool`): Terminal flag.
- `gamma` (`float`): Discount factor.

Returns: Combined twin-critic MSE loss.

### `class SacAgent`

Soft Actor-Critic (SAC) maximum-entropy continuous-control agent with entropy temperature alpha.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Observation dimension.
- `hidDim` (`int`): Hidden width.
- `actionScale` (`float`): Action bound.
- `alpha` (`float`): Entropy regularization temperature (defaults to 0.2).
- `lr` (`float`): Learning rate.

```up
import { SacAgent, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    obj = SacAgent(eng, 8, 8, 2.0, 0.2, 0.005)
    res = obj.sampleAction([0.1, 0.2, 0.3, 0.4], 0.15)
    print(res)
}
```

#### `SacAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, actionScale: float = 2.0, alpha: float = 0.2, lr: float = 0.005)`

Construct a SacAgent with twin Q-critics and entropy regularization temperature alpha.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine.
- `stateDim` (`int`): Observation dimension.
- `hidDim` (`int`): Hidden width.
- `actionScale` (`float`): Action bound.
- `alpha` (`float`): Entropy regularization temperature (defaults to 0.2).
- `lr` (`float`): Learning rate.

#### `SacAgent.sampleAction(state: List<float>, noiseStd: float = 0.15) -> float`

Sample a stochastic continuous action with Gaussian exploration noise squashed to [-actionScale, actionScale].

Parameters:

- `state` (`List<float>`): Continuous observation vector.
- `noiseStd` (`float`): Exploration standard deviation.

Returns: Continuous scalar action.

#### `SacAgent.trainStep(state: List<float>, action: float, reward: float, nextState: List<float>, done: bool, gamma: float = 0.99) -> float`

Perform one maximum-entropy SAC Bellman update incorporating -alpha * log pi(a'|s').

Parameters:

- `state` (`List<float>`): Current state.
- `action` (`float`): Executed continuous action.
- `reward` (`float`): Observed scalar reward.
- `nextState` (`List<float>`): Next continuous state.
- `done` (`bool`): Terminal flag.
- `gamma` (`float`): Discount factor.

Returns: Twin-critic soft Bellman MSE loss.

## Distributed & Parallel Training {#distributed}

Source: `src/distributed.up`. ProcessGroup collectives (AllReduce, ReduceScatter, AllGather, AllToAll, P2P), DDP, ZeRO-1/2/3 FSDP, Megatron TP, GPipe/1F1B PP, Ring CP, MoE EP, and 3D DeviceMesh.

```up
import { ProcessGroup, DeviceMesh } from up.ml

func main() {
    pg = ProcessGroup(4, "cpu")
    mesh = DeviceMesh(2, 2, 1, 1, 1)
    reduced = pg.allReduceMean([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    print("AllReduce rank0[0]:", reduced[0][0], "mesh worldSize:", mesh.worldSize())
}
```

### `class ProcessGroup`

Collective communication group for multi-rank data, tensor, pipeline, context, and expert parallel training.

Parameters:

- `worldSize` (`int`): Total number of participating ranks (clamped to at least 1).
- `backend` (`str`): Backend identifier such as "nccl", "gloo", "xla", or "ring".

```up
import { ProcessGroup } from up.ml

func main() {
    obj = ProcessGroup(4, "sample")
    res = obj.allReduceSum([])
    print(res)
}
```

#### `ProcessGroup.init(worldSize: int, backend: str)`

Initialize a ProcessGroup with the given world size and transport backend.

Parameters:

- `worldSize` (`int`): Total number of participating ranks (clamped to at least 1).
- `backend` (`str`): Backend identifier such as "nccl", "gloo", "xla", or "ring".

#### `ProcessGroup.allReduceSum(buffersByRank: List<List<float>>) -> List<List<float>>`

Sum buffers across all ranks and return identical reduced copies to every rank (used by RowParallelLinear).

Parameters:

- `buffersByRank` (`List<List<float>>`): Per-rank float buffers of equal length.

Returns: Summed buffers replicated across all ranks.

#### `ProcessGroup.allReduceMean(gradsByRank: List<List<float>>) -> List<List<float>>`

Average gradient buffers across all ranks and return synchronized copies per rank (core DDP collective).

Parameters:

- `gradsByRank` (`List<List<float>>`): Gradient vectors indexed by rank.

Returns: Synchronized mean gradient vectors for every rank.

#### `ProcessGroup.reduceScatterMean(gradsByRank: List<List<float>>) -> List<List<float>>`

Reduce-scatter mean gradients across ranks so each rank receives only its disjoint shard (core ZeRO-2/FSDP collective).

Parameters:

- `gradsByRank` (`List<List<float>>`): Full gradient vectors indexed by rank.

Returns: List of disjoint reduced gradient shards, one per rank.

#### `ProcessGroup.broadcast(srcData: List<float>) -> List<List<float>>`

Replicate a source buffer from rank 0 to every rank in the process group.

Parameters:

- `srcData` (`List<float>`): Source parameter or tensor buffer.

Returns: List of cloned buffers, one per rank.

#### `ProcessGroup.allGather(shards: List<List<float>>) -> List<float>`

Concatenate parameter or activation shards from all ranks into a flat buffer (core ZeRO-3/FSDP & ColumnParallel collective).

Parameters:

- `shards` (`List<List<float>>`): Per-rank shard buffers.

Returns: Concatenated full buffer.

#### `ProcessGroup.allToAll(sendChunks: List<List<List<float>>>) -> List<List<List<float>>>`

Transpose an R x R grid of payload chunks across ranks so rank j receives chunk j from every rank i (core MoE EP & Ulysses CP collective).

Parameters:

- `sendChunks` (`List<List<List<float>>>`): 2D list where sendChunks[srcRank][dstRank] is the payload sent from srcRank to dstRank.

Returns: 2D list where recv[dstRank][srcRank] holds the received payloads.

#### `ProcessGroup.sendRecv(payload: List<float>) -> List<float>`

Point-to-point activation or gradient transfer between adjacent pipeline stages.

Parameters:

- `payload` (`List<float>`): Activation or gradient buffer sent from srcRank to dstRank.

Returns: Cloned payload received by dstRank.

### `class GradAccumulator`

Micro-batch gradient accumulator enabling large effective batch sizes with constant activation memory.

Parameters:

- `params` (`List<Tensor>`): Model parameter tensors.
- `accumSteps` (`int`): Number of micro-batches accumulated before each optimizer step.

```up
import { GradAccumulator } from up.ml

func main() {
    obj = GradAccumulator([x], 4)
    res = obj.accumulate([x])
    print(res)
}
```

#### `GradAccumulator.init(params: List<Tensor>, accumSteps: int)`

Initialize a GradAccumulator for a parameter list and micro-batch accumulation count.

Parameters:

- `params` (`List<Tensor>`): Model parameter tensors.
- `accumSteps` (`int`): Number of micro-batches accumulated before each optimizer step.

#### `GradAccumulator.accumulate(params: List<Tensor>) -> bool`

Accumulate current parameter gradients scaled by 1/accumSteps and return true when ready to step.

Parameters:

- `params` (`List<Tensor>`): Parameter tensors whose .grad buffers hold the latest micro-batch gradients.

Returns: True on the final micro-batch when averaged gradients have been written back to params.

### `class ZeroShard`

ZeRO / FSDP parameter partition holding the contiguous slice owned by a single rank.

Parameters:

- `fullParam` (`List<float>`): Full flat parameter buffer.
- `rank` (`int`): Zero-based rank index.
- `worldSize` (`int`): Total number of ranks sharing the parameter.

```up
import { ZeroShard } from up.ml

func main() {
    obj = ZeroShard([0.1, 0.2, 0.3, 0.4], 4, 4)
    res = obj.localSize()
    print(res)
}
```

#### `ZeroShard.init(fullParam: List<float>, rank: int, worldSize: int)`

Partition a full parameter vector and store the slice assigned to rank.

Parameters:

- `fullParam` (`List<float>`): Full flat parameter buffer.
- `rank` (`int`): Zero-based rank index.
- `worldSize` (`int`): Total number of ranks sharing the parameter.

#### `ZeroShard.localSize() -> int`

Return the number of scalar parameters stored in this local shard.

Returns: Local shard element count.

### `class ZeroOptimizerShard`

ZeRO Stage 1/2/3 (FSDP) sharded AdamW optimizer keeping first/second moments partitioned across data-parallel ranks.

Parameters:

- `fullParam` (`List<float>`): Full flat parameter vector replicated or sharded across ranks.
- `rank` (`int`): Zero-based rank index.
- `worldSize` (`int`): Number of data-parallel ranks.
- `stage` (`int`): ZeRO optimization stage (1 = optimizer states, 2 = +grads, 3 = +parameters/FSDP).
- `lr` (`float`): Learning rate.
- `weightDecay` (`float`): Decoupled weight decay coefficient.

```up
import { ZeroOptimizerShard } from up.ml

func main() {
    obj = ZeroOptimizerShard([0.1, 0.2, 0.3, 0.4], 4, 4, 3, 0.001, 0.01)
    res = obj.stepLocal([0.1, 0.2, 0.3, 0.4])
    print(res)
}
```

#### `ZeroOptimizerShard.init(fullParam: List<float>, rank: int, worldSize: int, stage: int = 3, lr: float = 0.001, weightDecay: float = 0.01)`

Initialize a ZeRO sharded AdamW optimizer partition for a single rank.

Parameters:

- `fullParam` (`List<float>`): Full flat parameter vector replicated or sharded across ranks.
- `rank` (`int`): Zero-based rank index.
- `worldSize` (`int`): Number of data-parallel ranks.
- `stage` (`int`): ZeRO optimization stage (1 = optimizer states, 2 = +grads, 3 = +parameters/FSDP).
- `lr` (`float`): Learning rate.
- `weightDecay` (`float`): Decoupled weight decay coefficient.

#### `ZeroOptimizerShard.stepLocal(localGrad: List<float>) -> List<float>`

Apply one sharded AdamW update on this rank's local parameter slice using its reduced gradient shard.

Parameters:

- `localGrad` (`List<float>`): Reduced gradient slice matching this rank's localSize().

Returns: Updated local parameter shard ready for pg.allGather.

### `class ColumnParallelLinear`

Megatron-LM Column-Parallel Linear layer splitting output columns across tpSize tensor-parallel ranks.

Parameters:

- `fullWeight` (`List<float>`): Flat row-major weight matrix of shape [inDim, outDim].
- `inDim` (`int`): Input feature dimension.
- `outDim` (`int`): Total output feature dimension (must be divisible by tpSize).
- `tpSize` (`int`): Tensor parallel group size.

```up
import { ColumnParallelLinear } from up.ml

func main() {
    obj = ColumnParallelLinear([0.1, 0.2, 0.3, 0.4], 8, 8, 4)
    res = obj.forwardSharded([0.1, 0.2, 0.3, 0.4])
    print(res)
}
```

#### `ColumnParallelLinear.init(fullWeight: List<float>, inDim: int, outDim: int, tpSize: int)`

Partition a full weight matrix W [inDim, outDim] column-wise across tpSize ranks.

Parameters:

- `fullWeight` (`List<float>`): Flat row-major weight matrix of shape [inDim, outDim].
- `inDim` (`int`): Input feature dimension.
- `outDim` (`int`): Total output feature dimension (must be divisible by tpSize).
- `tpSize` (`int`): Tensor parallel group size.

#### `ColumnParallelLinear.forwardSharded(x: List<float>) -> List<List<float>>`

Execute local column-sharded projections Y_r = X @ W_r on every tensor-parallel rank without communication.

Parameters:

- `x` (`List<float>`): Flat input vector of length inDim.

Returns: Per-rank output shards of length outDim / tpSize.

### `class RowParallelLinear`

Megatron-LM Row-Parallel Linear layer splitting input rows across tpSize ranks followed by AllReduceSum.

Parameters:

- `fullWeight` (`List<float>`): Flat row-major weight matrix of shape [inDim, outDim].
- `inDim` (`int`): Total input feature dimension (must be divisible by tpSize).
- `outDim` (`int`): Output feature dimension.
- `tpSize` (`int`): Tensor parallel group size.

```up
import { RowParallelLinear } from up.ml

func main() {
    obj = RowParallelLinear([0.1, 0.2, 0.3, 0.4], 8, 8, 4)
    res = obj.forward(pg, [])
    print(res)
}
```

#### `RowParallelLinear.init(fullWeight: List<float>, inDim: int, outDim: int, tpSize: int)`

Partition a full weight matrix W [inDim, outDim] row-wise across tpSize ranks.

Parameters:

- `fullWeight` (`List<float>`): Flat row-major weight matrix of shape [inDim, outDim].
- `inDim` (`int`): Total input feature dimension (must be divisible by tpSize).
- `outDim` (`int`): Output feature dimension.
- `tpSize` (`int`): Tensor parallel group size.

#### `RowParallelLinear.forward(pg: ProcessGroup, xShards: List<List<float>>) -> List<float>`

Execute local partial matmuls Y_r = X_r @ W_r and synchronize with a single ProcessGroup.allReduceSum.

Parameters:

- `pg` (`ProcessGroup`): Tensor-parallel ProcessGroup.
- `xShards` (`List<List<float>>`): Per-rank input shards of length inDim / tpSize (for example, directly from ColumnParallelLinear).

Returns: Replicated full output vector of length outDim matching unsharded X @ W.

### `func pipelineBubbleRatio(numStages: int, numMicroBatches: int) -> float`

Compute the analytical pipeline bubble overhead fraction (P - 1) / (M + P - 1) for GPipe / 1F1B schedules.

Parameters:

- `numStages` (`int`): Number of pipeline stages P.
- `numMicroBatches` (`int`): Number of micro-batches M per global step.

Returns: Pipeline idle bubble fraction in [0, 1).

```up
import { pipelineBubbleRatio } from up.ml

func main() {
    out = pipelineBubbleRatio(4, 8)
    print(out)
}
```

### `func pipelineScheduleGpipe(numStages: int, numMicroBatches: int) -> List<str>`

Generate a GPipe execution schedule for stage 0 (all M forwards followed by all M backwards; O(M) activation memory).

Parameters:

- `numStages` (`int`): Number of pipeline stages P.
- `numMicroBatches` (`int`): Number of micro-batches M.

Returns: Ordered step labels such as ["F0", "F1", ..., "B1", "B0"].

```up
import { pipelineScheduleGpipe } from up.ml

func main() {
    out = pipelineScheduleGpipe(4, 8)
    print(out)
}
```

### `func pipelineSchedule1f1b(stageId: int, numStages: int, numMicroBatches: int) -> List<str>`

Generate a 1F1B (One-Forward-One-Backward) schedule for a given stage bounding in-flight activations to O(P).

Parameters:

- `stageId` (`int`): Zero-based pipeline stage index in [0, numStages).
- `numStages` (`int`): Total number of pipeline stages P.
- `numMicroBatches` (`int`): Total micro-batches M.

Returns: Ordered step labels ("F<id>" and "B<id>") for the stage.

```up
import { pipelineSchedule1f1b } from up.ml

func main() {
    out = pipelineSchedule1f1b(4, 4, 8)
    print(out)
}
```

### `func ringAttentionStep(qVec: List<float>, kShards: List<List<float>>, vShards: List<List<float>>) -> List<float>`

Execute one Context Parallelism Ring Attention pass over sequence-sharded K/V blocks using online softmax accumulation.

Parameters:

- `qVec` (`List<float>`): Local query vector of length headDim.
- `kShards` (`List<List<float>>`): List of key vectors sharded across context-parallel ranks (each of length headDim).
- `vShards` (`List<List<float>>`): List of value vectors sharded across context-parallel ranks (each of length headDim).

Returns: Exact attention output vector of length headDim matching unsharded attention.

```up
import { ringAttentionStep } from up.ml

func main() {
    out = ringAttentionStep([0.1, 0.2, 0.3, 0.4], [], [])
    print(out)
}
```

### `class ExpertParallelRouter`

Mixture-of-Experts (MoE) Expert Parallelism router computing Top-K assignments and Switch Transformer load-balancing auxiliary loss.

Parameters:

- `numExperts` (`int`): Total number of experts distributed across EP ranks.
- `topK` (`int`): Number of active experts routed per token (typically 1 or 2).

```up
import { ExpertParallelRouter } from up.ml

func main() {
    obj = ExpertParallelRouter(4, 2)
    res = obj.routeTopK([])
    print(res)
}
```

#### `ExpertParallelRouter.init(numExperts: int, topK: int = 2)`

Initialize an ExpertParallelRouter.

Parameters:

- `numExperts` (`int`): Total number of experts distributed across EP ranks.
- `topK` (`int`): Number of active experts routed per token (typically 1 or 2).

#### `ExpertParallelRouter.routeTopK(gateLogits: List<List<float>>) -> List<List<int>>`

Route a batch of gate logits [numTokens][numExperts] to top-K expert indices per token.

Parameters:

- `gateLogits` (`List<List<float>>`): Per-token router logits over all experts.

Returns: Per-token list of selected top-K expert IDs.

#### `ExpertParallelRouter.loadBalanceLoss(gateLogits: List<List<float>>) -> float`

Compute the Switch Transformer load-balancing auxiliary loss E * sum_i (f_i * P_i) (1.0 when perfectly balanced).

Parameters:

- `gateLogits` (`List<List<float>>`): Per-token router logits over all experts.

Returns: Scalar load-balancing auxiliary loss (>= 1.0 ideally near 1.0).

### `class DeviceMesh`

Multi-dimensional 3D/4D/5D Hybrid Parallelism DeviceMesh mapping global rank IDs to (DP, TP, PP, CP, EP) coordinates.

Parameters:

- `dpSize` (`int`): Data parallel replicas (DDP / FSDP).
- `tpSize` (`int`): Tensor parallel degree (intra-node NVLink).
- `ppSize` (`int`): Pipeline parallel stages (inter-node).
- `cpSize` (`int`): Context / sequence parallel degree (Ring / Ulysses).
- `epSize` (`int`): Expert parallel degree for MoE models.

```up
import { DeviceMesh } from up.ml

func main() {
    obj = DeviceMesh(4, 1, 1, 1, 1)
    res = obj.worldSize()
    print(res)
}
```

#### `DeviceMesh.init(dpSize: int, tpSize: int = 1, ppSize: int = 1, cpSize: int = 1, epSize: int = 1)`

Construct a DeviceMesh specifying Data, Tensor, Pipeline, Context, and Expert parallelism degrees.

Parameters:

- `dpSize` (`int`): Data parallel replicas (DDP / FSDP).
- `tpSize` (`int`): Tensor parallel degree (intra-node NVLink).
- `ppSize` (`int`): Pipeline parallel stages (inter-node).
- `cpSize` (`int`): Context / sequence parallel degree (Ring / Ulysses).
- `epSize` (`int`): Expert parallel degree for MoE models.

#### `DeviceMesh.worldSize() -> int`

Return total number of accelerators required by the mesh.

Returns: Product dpSize * tpSize * ppSize * cpSize * epSize.

#### `DeviceMesh.coordsOf(globalRank: int) -> List<int>`

Decode a global rank into [dpRank, tpRank, ppRank, cpRank, epRank] coordinates.

Parameters:

- `globalRank` (`int`): Zero-based rank in [0, worldSize()).

Returns: 5 element integer coordinate list [dp, tp, pp, cp, ep].

### `func estimateParallelMemoryMb(numParamsMillions: float, dpSize: int = 1, tpSize: int = 1, ppSize: int = 1, zeroStage: int = 0, mixedPrecision: bool = true) -> float`

Analytical per-GPU training memory estimator (MB) across DDP, ZeRO-1/2/3 (FSDP), Tensor Parallel, and Pipeline Parallel.

Parameters:

- `numParamsMillions` (`float`): Model parameter count in millions (for example, 7000.0 for a 7B LLM).
- `dpSize` (`int`): Data parallel degree.
- `tpSize` (`int`): Tensor parallel degree.
- `ppSize` (`int`): Pipeline parallel degree.
- `zeroStage` (`int`): ZeRO sharding stage (0 = DDP, 1 = optimizer states, 2 = +grads, 3 = +weights/FSDP).
- `mixedPrecision` (`bool`): True for BF16/FP16 weights+grads with FP32 AdamW master states (16 bytes/param total), false for pure FP32.

Returns: Estimated per-device static model+grad+optimizer memory in megabytes.

```up
import { estimateParallelMemoryMb } from up.ml

func main() {
    out = estimateParallelMemoryMb(0.5, 1, 1, 1, 0, true)
    print(out)
}
```

### `func ddpSyncGrads(pg: ProcessGroup, rankParams: List<List<Tensor>>) -> nil`

Synchronize parameter gradients across data-parallel replicas in place via mean AllReduce.

Parameters:

- `pg` (`ProcessGroup`): Active ProcessGroup.
- `rankParams` (`List<List<Tensor>>`): Parameter lists indexed by rank.

```up
import { AutogradEngine, ProcessGroup, ddpSyncGrads, deviceCpu } from up.ml
func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    p0 = eng.makeTensor([2], [1.0, 2.0], true)
    p1 = eng.makeTensor([2], [1.0, 2.0], true)
    p0.grad = [2.0, 4.0]
    p1.grad = [6.0, 8.0]
    pg = ProcessGroup(2, "ring")
    ddpSyncGrads(pg, [[p0], [p1]])
    print("synced=" + formatFloat(p0.grad[0], 1))
}
```

## Hyperparameter Optimization (HPO) {#hpo}

Source: `src/hpo.up`. SearchSpace, Grid, Random, TPE Bayesian, GP-UCB/EI, MedianPruner, Successive Halving/ASHA, Hyperband, and PBT.

```up
import { SearchSpace, HpoStudy, TpeSampler } from up.ml

func main() {
    space = SearchSpace()
    space.addLogFloat("lr", 1e-4, 1e-1, 4)
    space.addInt("hidden", 16, 128, 4)
    study = HpoStudy("demo", space, true)
    sampler = TpeSampler(space, 42)
    trial = sampler.suggest(study)
    print("Suggested lr:", trial.getFloat("lr"), "hidden:", trial.getInt("hidden"))
}
```

### `class HpoRng`

Deterministic LCG pseudo-random helper used by HPO samplers and schedulers.

Parameters:

- `seed` (`int`): Initial RNG seed.

```up
import { HpoRng } from up.ml

func main() {
    obj = HpoRng(42)
    res = obj.nextFloat()
    print(res)
}
```

#### `HpoRng.init(seed: int)`

Initialize an HpoRng with a positive seed.

Parameters:

- `seed` (`int`): Initial RNG seed.

#### `HpoRng.nextFloat() -> float`

Draw a uniform float in [0.0, 1.0).

Returns: Uniform pseudo-random float.

#### `HpoRng.nextInt(lo: int, hi: int) -> int`

Draw a uniform integer in [lo, hi] inclusive.

Parameters:

- `lo` (`int`): Lower inclusive integer bound.
- `hi` (`int`): Upper inclusive integer bound.

Returns: Sampled integer.

#### `HpoRng.nextGaussian() -> float`

Draw an approximate standard normal N(0, 1) variate via Box-Muller transform.

Returns: Sampled Gaussian scalar.

### `class ParamSpec`

Definition of a single hyperparameter dimension in a SearchSpace.

Parameters:

- `name` (`str`): Unique parameter name.
- `kind` (`str`): One of "float", "log_float", "int", or "categorical".
- `low` (`float`): Lower bound (ignored for categorical).
- `high` (`float`): Upper bound (ignored for categorical).
- `choices` (`List<str>`): Categorical string choices (empty for numeric parameters).
- `gridSteps` (`int`): Number of grid points used by GridSampler for numeric parameters.

```up
import { ParamSpec } from up.ml

func main() {
    obj = ParamSpec("demo", "sample", 0.5, 0.5, ["a", "b"], 3)
    res = obj.fromUnit(0.5)
    print(res)
}
```

#### `ParamSpec.init(name: str, kind: str, low: float, high: float, choices: List<str>, gridSteps: int = 3)`

Construct a ParamSpec describing a continuous, log-continuous, integer, or categorical parameter.

Parameters:

- `name` (`str`): Unique parameter name.
- `kind` (`str`): One of "float", "log_float", "int", or "categorical".
- `low` (`float`): Lower bound (ignored for categorical).
- `high` (`float`): Upper bound (ignored for categorical).
- `choices` (`List<str>`): Categorical string choices (empty for numeric parameters).
- `gridSteps` (`int`): Number of grid points used by GridSampler for numeric parameters.

#### `ParamSpec.fromUnit(u: float) -> float`

Map a normalized coordinate u in [0, 1] into this parameter's numeric representation.

Parameters:

- `u` (`float`): Normalized value in [0, 1].

Returns: Decoded numeric value (index for categorical).

#### `ParamSpec.toUnit(val: float) -> float`

Map a parameter's numeric value back into the normalized unit interval [0, 1].

Parameters:

- `val` (`float`): Parameter value (or category index for categorical).

Returns: Normalized coordinate in [0, 1].

### `class SearchSpace`

Collection of hyperparameter dimensions defining an HPO search space.

```up
import { SearchSpace } from up.ml

func main() {
    obj = SearchSpace()
    obj.addFloat("demo", 0.5, 0.5, 3)
}
```

#### `SearchSpace.init()`

Initialize an empty SearchSpace.

#### `SearchSpace.addFloat(name: str, low: float, high: float, gridSteps: int = 3) -> nil`

Register a uniform continuous float hyperparameter.

Parameters:

- `name` (`str`): Parameter name.
- `low` (`float`): Lower bound.
- `high` (`float`): Upper bound.
- `gridSteps` (`int`): Discretization count for GridSampler.

#### `SearchSpace.addLogFloat(name: str, low: float, high: float, gridSteps: int = 3) -> nil`

Register a log-uniform continuous float hyperparameter (ideal for learning rates and weight decay).

Parameters:

- `name` (`str`): Parameter name.
- `low` (`float`): Positive lower bound.
- `high` (`float`): Positive upper bound.
- `gridSteps` (`int`): Discretization count for GridSampler.

#### `SearchSpace.addInt(name: str, low: int, high: int, gridSteps: int = 3) -> nil`

Register an integer hyperparameter in [low, high].

Parameters:

- `name` (`str`): Parameter name.
- `low` (`int`): Lower integer bound.
- `high` (`int`): Upper integer bound.
- `gridSteps` (`int`): Discretization count for GridSampler.

#### `SearchSpace.addCategorical(name: str, choices: List<str>) -> nil`

Register a categorical string hyperparameter.

Parameters:

- `name` (`str`): Parameter name.
- `choices` (`List<str>`): Non-empty list of allowed string labels.

#### `SearchSpace.dim() -> int`

Return the number of dimensions in the search space.

Returns: Parameter count.

### `class TrialConfig`

Concrete sampled hyperparameter assignment for a single HPO trial.

```up
import { TrialConfig } from up.ml

func main() {
    obj = TrialConfig()
    res = obj.getFloat("demo")
    print(res)
}
```

#### `TrialConfig.init()`

Initialize an empty TrialConfig.

#### `TrialConfig.getFloat(name: str) -> float`

Read a floating-point hyperparameter by name.

Parameters:

- `name` (`str`): Parameter name.

Returns: Float value (or 0.0 if absent).

#### `TrialConfig.getInt(name: str) -> int`

Read an integer hyperparameter by name.

Parameters:

- `name` (`str`): Parameter name.

Returns: Rounded integer value.

#### `TrialConfig.getStr(name: str) -> str`

Read a categorical string hyperparameter by name.

Parameters:

- `name` (`str`): Parameter name.

Returns: Categorical choice string (or empty string if absent).

#### `TrialConfig.describe(space: SearchSpace) -> str`

Format this configuration into a concise human-readable key=value string.

Parameters:

- `space` (`SearchSpace`): SearchSpace defining parameter order and types.

Returns: Formatted summary string.

### `func decodeUnitConfig(space: SearchSpace, unitVec: List<float>) -> TrialConfig`

Build a TrialConfig by decoding a normalized unit-cube vector against a SearchSpace.

Parameters:

- `space` (`SearchSpace`): SearchSpace definition.
- `unitVec` (`List<float>`): Normalized coordinates in [0, 1] of length space.dim().

Returns: Decoded TrialConfig.

```up
import { decodeUnitConfig } from up.ml

func main() {
    out = decodeUnitConfig(space, [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `class TrialResult`

Recorded outcome of one evaluated or pruned HPO trial.

Parameters:

- `trialId` (`int`): Zero-based sequential trial index.
- `config` (`TrialConfig`): Evaluated hyperparameter configuration.
- `score` (`float`): Objective metric value.
- `status` (`str`): Outcome tag ("completed" or "pruned").

```up
import { TrialResult } from up.ml

func main() {
    obj = TrialResult(4, config, 0.5, "completed")
    print(obj)
}
```

#### `TrialResult.init(trialId: int, config: TrialConfig, score: float, status: str = "completed")`

Construct a TrialResult.

Parameters:

- `trialId` (`int`): Zero-based sequential trial index.
- `config` (`TrialConfig`): Evaluated hyperparameter configuration.
- `score` (`float`): Objective metric value.
- `status` (`str`): Outcome tag ("completed" or "pruned").

### `class HpoStudy`

Experiment tracker storing HPO trials, finding the best configuration, and computing parameter importance.

Parameters:

- `name` (`str`): Study identifier.
- `space` (`SearchSpace`): Hyperparameter search space.
- `minimize` (`bool`): True to minimize the objective (for example, loss); false to maximize (for example, accuracy).

```up
import { HpoStudy } from up.ml

func main() {
    obj = HpoStudy("demo", space, true)
    res = obj.record(config, 0.5, "completed")
    print(res)
}
```

#### `HpoStudy.init(name: str, space: SearchSpace, minimize: bool = true)`

Initialize an HpoStudy for minimization or maximization over a SearchSpace.

Parameters:

- `name` (`str`): Study identifier.
- `space` (`SearchSpace`): Hyperparameter search space.
- `minimize` (`bool`): True to minimize the objective (for example, loss); false to maximize (for example, accuracy).

#### `HpoStudy.record(config: TrialConfig, score: float, status: str = "completed") -> TrialResult`

Record a completed or pruned trial result into the study history.

Parameters:

- `config` (`TrialConfig`): Evaluated TrialConfig.
- `score` (`float`): Final objective value.
- `status` (`str`): Outcome tag ("completed" or "pruned").

Returns: Newly created TrialResult.

#### `HpoStudy.isBetter(a: float, b: float) -> bool`

Return true when score a is strictly better than score b under this study's direction.

Parameters:

- `a` (`float`): First objective value.
- `b` (`float`): Second objective value.

Returns: True if a improves on b.

#### `HpoStudy.bestIndex() -> int`

Return the index of the best completed trial in trials, or -1 if none exist.

Returns: Best trial index or -1.

#### `HpoStudy.bestScore() -> float`

Return the best recorded objective value (or 0.0 when no completed trials exist).

Returns: Best objective score.

#### `HpoStudy.bestTrial() -> TrialResult`

Return the best completed TrialResult (throws if no completed trials exist).

Returns: Best TrialResult.

#### `HpoStudy.paramImportance() -> Map<str, float>`

Estimate normalized hyperparameter importance scores via absolute correlation with objective score.

Returns: Map from parameter name to normalized importance weight summing to 1.0.

### `class GridSampler`

Exhaustive Cartesian-product grid search sampler over a discretized SearchSpace.

Parameters:

- `space` (`SearchSpace`): SearchSpace whose specs define gridSteps or choices.

```up
import { GridSampler } from up.ml

func main() {
    obj = GridSampler(space)
    res = obj.totalPoints()
    print(res)
}
```

#### `GridSampler.init(space: SearchSpace)`

Construct a GridSampler enumerating all grid combinations in space.

Parameters:

- `space` (`SearchSpace`): SearchSpace whose specs define gridSteps or choices.

#### `GridSampler.totalPoints() -> int`

Return the total number of grid points.

Returns: Grid cardinality.

#### `GridSampler.suggest() -> TrialConfig`

Return the next grid TrialConfig (wrapping around after a full sweep).

Returns: Next TrialConfig.

### `class RandomSampler`

Uniform / log-uniform Random Search sampler (Bergstra & Bengio).

Parameters:

- `space` (`SearchSpace`): Target SearchSpace.
- `seed` (`int`): PRNG seed.

```up
import { RandomSampler } from up.ml

func main() {
    obj = RandomSampler(space, 42)
    res = obj.suggest()
    print(res)
}
```

#### `RandomSampler.init(space: SearchSpace, seed: int = 42)`

Construct a RandomSampler with a deterministic seed.

Parameters:

- `space` (`SearchSpace`): Target SearchSpace.
- `seed` (`int`): PRNG seed.

#### `RandomSampler.suggest() -> TrialConfig`

Sample a single random TrialConfig from the search space.

Returns: Sampled TrialConfig.

### `class TpeSampler`

Tree-structured Parzen Estimator (TPE) Bayesian hyperparameter sampler (Optuna algorithm).

Parameters:

- `space` (`SearchSpace`): SearchSpace to optimize.
- `seed` (`int`): PRNG seed.
- `startupTrials` (`int`): Number of initial random trials before KDE modeling starts.
- `gamma` (`float`): Quantile fraction of best trials forming the good density l(x) (defaults to 0.25).
- `numCandidates` (`int`): Number of candidate draws scored by l(x)/g(x) per suggestion.

```up
import { TpeSampler } from up.ml

func main() {
    obj = TpeSampler(space, 42, 6, 0.25, 24)
    res = obj.kde1d(0.5, [0.1, 0.2, 0.3, 0.4], 0.5)
    print(res)
}
```

#### `TpeSampler.init(space: SearchSpace, seed: int = 42, startupTrials: int = 6, gamma: float = 0.25, numCandidates: int = 24)`

Construct a TpeSampler with configurable startup exploration and quantile split gamma.

Parameters:

- `space` (`SearchSpace`): SearchSpace to optimize.
- `seed` (`int`): PRNG seed.
- `startupTrials` (`int`): Number of initial random trials before KDE modeling starts.
- `gamma` (`float`): Quantile fraction of best trials forming the good density l(x) (defaults to 0.25).
- `numCandidates` (`int`): Number of candidate draws scored by l(x)/g(x) per suggestion.

#### `TpeSampler.kde1d(x: float, samples: List<float>, bandwidth: float) -> float`

Evaluate a 1D Gaussian Parzen window density plus uniform prior at coordinate x.

Parameters:

- `x` (`float`): Query coordinate in [0, 1].
- `samples` (`List<float>`): Observed coordinates in [0, 1].
- `bandwidth` (`float`): Kernel standard deviation.

Returns: Positive density estimate.

#### `TpeSampler.suggest(study: HpoStudy) -> TrialConfig`

Suggest the next TrialConfig maximizing the TPE Expected Improvement proxy l(x) / g(x).

Parameters:

- `study` (`HpoStudy`): HpoStudy containing past trial observations.

Returns: Suggested TrialConfig.

### `func hpoSolveLinear(a: List<List<float>>, b: List<float>) -> List<float>`

Solve a small dense linear system A * x = b via Gaussian elimination with partial pivoting.

Parameters:

- `a` (`List<List<float>>`): Matrix A as n x n list of lists (cloned internally).
- `b` (`List<float>`): Right-hand-side vector of length n.

Returns: Solution vector x of length n.

```up
import { hpoSolveLinear } from up.ml

func main() {
    out = hpoSolveLinear([], [0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `class BayesianGpSampler`

Gaussian Process Bayesian Optimization sampler using an RBF kernel with UCB / EI acquisition.

Parameters:

- `space` (`SearchSpace`): SearchSpace to optimize.
- `seed` (`int`): PRNG seed.
- `lengthScale` (`float`): RBF kernel length scale in unit coordinates (defaults to 0.35).
- `noiseVar` (`float`): Observation noise variance for numerical stability (defaults to 1e-4).
- `kappa` (`float`): Upper/Lower Confidence Bound exploration multiplier (defaults to 1.96).
- `startupTrials` (`int`): Initial random warmup trials before GP fitting.

```up
import { BayesianGpSampler } from up.ml

func main() {
    obj = BayesianGpSampler(space, 101, 0.35, 1e-4, 1.96, 4)
    res = obj.rbf([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4])
    print(res)
}
```

#### `BayesianGpSampler.init(space: SearchSpace, seed: int = 101, lengthScale: float = 0.35, noiseVar: float = 1e-4, kappa: float = 1.96, startupTrials: int = 4)`

Construct a BayesianGpSampler with RBF kernel length scale, observation noise, and exploration weight kappa.

Parameters:

- `space` (`SearchSpace`): SearchSpace to optimize.
- `seed` (`int`): PRNG seed.
- `lengthScale` (`float`): RBF kernel length scale in unit coordinates (defaults to 0.35).
- `noiseVar` (`float`): Observation noise variance for numerical stability (defaults to 1e-4).
- `kappa` (`float`): Upper/Lower Confidence Bound exploration multiplier (defaults to 1.96).
- `startupTrials` (`int`): Initial random warmup trials before GP fitting.

#### `BayesianGpSampler.rbf(a: List<float>, b: List<float>) -> float`

Evaluate the squared-exponential RBF kernel between 2 unit-cube points.

Parameters:

- `a` (`List<float>`): First unit vector.
- `b` (`List<float>`): Second unit vector.

Returns: Kernel similarity in (0, 1].

#### `BayesianGpSampler.suggest(study: HpoStudy, numCandidates: int = 48) -> TrialConfig`

Suggest the next TrialConfig maximizing the GP acquisition score (UCB for maximize, LCB for minimize).

Parameters:

- `study` (`HpoStudy`): HpoStudy containing past evaluations.
- `numCandidates` (`int`): Random candidate pool evaluated against the GP posterior.

Returns: Next TrialConfig.

### `class MedianPruner`

Early-stopping Median Pruner that stops unpromising trials whose intermediate score trails the median.

Parameters:

- `warmupSteps` (`int`): Minimum intermediate step before pruning can trigger.
- `minTrials` (`int`): Minimum prior observations at a step before pruning is enabled.
- `minimize` (`bool`): True when lower intermediate metrics are better.

```up
import { MedianPruner } from up.ml

func main() {
    obj = MedianPruner(2, 3, true)
    res = obj.shouldPrune(4, 0.5)
    print(res)
}
```

#### `MedianPruner.init(warmupSteps: int = 2, minTrials: int = 3, minimize: bool = true)`

Initialize a MedianPruner.

Parameters:

- `warmupSteps` (`int`): Minimum intermediate step before pruning can trigger.
- `minTrials` (`int`): Minimum prior observations at a step before pruning is enabled.
- `minimize` (`bool`): True when lower intermediate metrics are better.

#### `MedianPruner.shouldPrune(step: int, value: float) -> bool`

Report an intermediate metric at a given step and check whether the trial should be pruned.

Parameters:

- `step` (`int`): Zero-based intermediate epoch or step index.
- `value` (`float`): Observed intermediate metric value.

Returns: True if the trial should be pruned early.

### `class SuccessiveHalvingScheduler`

Multi-fidelity Successive Halving / ASHA resource scheduler promoting top 1/eta configurations per rung.

Parameters:

- `minResource` (`int`): Starting resource budget per trial (for example, 1 epoch).
- `maxResource` (`int`): Maximum resource budget (for example, 27 epochs).
- `eta` (`int`): Reduction factor per rung (typically 2 or 3).
- `minimize` (`bool`): True when lower scores are better.

```up
import { SuccessiveHalvingScheduler } from up.ml

func main() {
    obj = SuccessiveHalvingScheduler(1, 27, 3, true)
    res = obj.rungs()
    print(res)
}
```

#### `SuccessiveHalvingScheduler.init(minResource: int = 1, maxResource: int = 27, eta: int = 3, minimize: bool = true)`

Initialize a SuccessiveHalvingScheduler.

Parameters:

- `minResource` (`int`): Starting resource budget per trial (for example, 1 epoch).
- `maxResource` (`int`): Maximum resource budget (for example, 27 epochs).
- `eta` (`int`): Reduction factor per rung (typically 2 or 3).
- `minimize` (`bool`): True when lower scores are better.

#### `SuccessiveHalvingScheduler.rungs() -> List<int>`

Compute the list of resource rungs [minResource, minResource*eta, ..., maxResource].

Returns: Ordered integer resource levels.

#### `SuccessiveHalvingScheduler.promoteIndices(scores: List<float>) -> List<int>`

Select the indices of the top 1/eta performing candidates to promote to the next rung.

Parameters:

- `scores` (`List<float>`): Objective scores for the current rung's active candidates.

Returns: Sorted list of promoted candidate indices.

### `class HyperbandBracket`

Hyperband bracket specification pairing initial configuration count with starting resource.

Parameters:

- `bracketId` (`int`): Bracket index s from sMax down to 0.
- `numConfigs` (`int`): Initial number of configurations allocated to this bracket.
- `initResource` (`int`): Starting resource budget per configuration in this bracket.

```up
import { HyperbandBracket } from up.ml

func main() {
    obj = HyperbandBracket(3, 4, 8)
    print(obj)
}
```

#### `HyperbandBracket.init(bracketId: int, numConfigs: int, initResource: int)`

Construct a HyperbandBracket.

Parameters:

- `bracketId` (`int`): Bracket index s from sMax down to 0.
- `numConfigs` (`int`): Initial number of configurations allocated to this bracket.
- `initResource` (`int`): Starting resource budget per configuration in this bracket.

### `class HyperbandScheduler`

Hyperband multi-bracket scheduler balancing exploration (many short trials) and exploitation (fewer long trials).

Parameters:

- `maxResource` (`int`): Maximum resource per configuration (for example, 81 epochs).
- `eta` (`int`): Reduction factor (typically 3).

```up
import { HyperbandScheduler } from up.ml

func main() {
    obj = HyperbandScheduler(81, 3)
    res = obj.brackets()
    print(res)
}
```

#### `HyperbandScheduler.init(maxResource: int = 81, eta: int = 3)`

Initialize a HyperbandScheduler.

Parameters:

- `maxResource` (`int`): Maximum resource per configuration (for example, 81 epochs).
- `eta` (`int`): Reduction factor (typically 3).

#### `HyperbandScheduler.brackets() -> List<HyperbandBracket>`

Generate all Hyperband brackets from sMax (most aggressive pruning) down to 0 (full budget).

Returns: Ordered list of HyperbandBracket plans.

### `class PbtScheduler`

Population-Based Training (PBT) scheduler that periodically exploits top workers and perturbs hyperparameters.

Parameters:

- `exploitFraction` (`float`): Fraction of top/bottom workers eligible for exploit-and-explore (defaults to 0.25).
- `perturbLow` (`float`): Multiplicative shrink factor (defaults to 0.8).
- `perturbHigh` (`float`): Multiplicative growth factor (defaults to 1.2).
- `minimize` (`bool`): True when lower scores are better.
- `seed` (`int`): Deterministic RNG seed.

```up
import { PbtScheduler } from up.ml

func main() {
    obj = PbtScheduler(0.25, 0.8, 1.2, true, 77)
    res = obj.stepPopulation([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 0.5, 0.5)
    print(res)
}
```

#### `PbtScheduler.init(exploitFraction: float = 0.25, perturbLow: float = 0.8, perturbHigh: float = 1.2, minimize: bool = true, seed: int = 77)`

Initialize a PbtScheduler.

Parameters:

- `exploitFraction` (`float`): Fraction of top/bottom workers eligible for exploit-and-explore (defaults to 0.25).
- `perturbLow` (`float`): Multiplicative shrink factor (defaults to 0.8).
- `perturbHigh` (`float`): Multiplicative growth factor (defaults to 1.2).
- `minimize` (`bool`): True when lower scores are better.
- `seed` (`int`): Deterministic RNG seed.

#### `PbtScheduler.stepPopulation(hyperparams: List<float>, scores: List<float>, low: float, high: float) -> List<float>`

Perform one PBT exploit-and-explore generation on a population of hyperparameter scalars.

Parameters:

- `hyperparams` (`List<float>`): Current hyperparameter value per worker (for example, learning rates).
- `scores` (`List<float>`): Current validation score per worker.
- `low` (`float`): Minimum allowed hyperparameter value.
- `high` (`float`): Maximum allowed hyperparameter value.

Returns: Updated hyperparameter vector for the next training epoch.

## Visualization & Live Progress {#viz}

Source: `src/viz.up`. In-place animated for-loop ProgressBar, Unicode sparklines, terminal ASCII line charts, confusion matrices, SVG/CSV exporters, and up.num interop.

```up
import { sparkline, asciiLineChart } from up.ml

func main() {
    losses = [1.42, 0.95, 0.64, 0.41, 0.25, 0.14]
    print("Loss sparkline:", sparkline(losses))
    print(asciiLineChart(losses, 36, 6, "Training Loss"))
}
```

### `func sparkline(values: List<float>) -> str`

Render a list of scalar metrics into a compact single-line Unicode sparkline.

Parameters:

- `values` (`List<float>`): Sequence of scalar measurements (for example, per-step training loss).

Returns: Unicode block sparkline string (using ▁▂▃▄▅▆▇█).

```up
import { sparkline } from up.ml
func main() {
    print(sparkline([0.9, 0.7, 0.5, 0.35, 0.2, 0.12, 0.08]))
}
```

### `func formatDurationMs(ms: int) -> str`

Format a duration in milliseconds into a human-readable compact ETA string.

Parameters:

- `ms` (`int`): Duration in milliseconds.

Returns: Formatted string such as "00:12" or "1.4s".

```up
import { formatDurationMs } from up.ml

func main() {
    out = formatDurationMs(4)
    print(out)
}
```

### `class ProgressBar`

Live in-place animated progress bar for training and evaluation for-loops.

Parameters:

- `total` (`int`): Total number of iterations in the loop (clamped to >= 1).
- `width` (`int`): Visual bar width in characters (defaults to 24).
- `title` (`str`): Short label displayed before the bar (defaults to "train").
- `quiet` (`bool`): When true, suppresses stdout writes (useful for silent tests or batch logs).

```up
import { ProgressBar } from up.ml

func main() {
    obj = ProgressBar(4, 24, "train", false)
    res = obj.renderLine(4, "")
    print(res)
}
```

#### `ProgressBar.init(total: int, width: int = 24, title: str = "train", quiet: bool = false)`

Initialize a ProgressBar for a fixed-length training or evaluation loop.

Parameters:

- `total` (`int`): Total number of iterations in the loop (clamped to >= 1).
- `width` (`int`): Visual bar width in characters (defaults to 24).
- `title` (`str`): Short label displayed before the bar (defaults to "train").
- `quiet` (`bool`): When true, suppresses stdout writes (useful for silent tests or batch logs).

#### `ProgressBar.renderLine(step: int, metricsText: str = "") -> str`

Render a single progress line string with spinner, bar, percentage, rate, ETA, sparkline, and metrics.

Parameters:

- `step` (`int`): One-based completed step count in [0, total].
- `metricsText` (`str`): Formatted metrics text such as "loss=0.142 lr=0.003".

Returns: Formatted single-line progress string without trailing newline.

#### `ProgressBar.update(step: int, metricVal: float, metricsText: str = "") -> nil`

Advance the progress bar in-place using ANSI carriage return and flush stdout.

Parameters:

- `step` (`int`): One-based completed step index.
- `metricVal` (`float`): Primary scalar metric (for example, loss) appended to the inline sparkline.
- `metricsText` (`str`): Human-readable metrics suffix.

#### `ProgressBar.finish(summaryText: str = "") -> nil`

Finalize the progress bar at 100 percent and emit a trailing newline.

Parameters:

- `summaryText` (`str`): Optional final summary metrics suffix.

### `func asciiLineChart(values: List<float>, width: int = 44, height: int = 8, title: str = "Metric Curve") -> str`

Render a multi-line terminal ASCII/Unicode line chart for loss or reward trajectories.

Parameters:

- `values` (`List<float>`): Ordered scalar values to plot.
- `width` (`int`): Plot canvas width in columns (clamped to >= 16).
- `height` (`int`): Plot canvas height in rows (clamped to >= 4).
- `title` (`str`): Chart header title.

Returns: Multi-line formatted terminal chart string.

```up
import { asciiLineChart } from up.ml
func main() {
    print(asciiLineChart([1.0, 0.72, 0.45, 0.28, 0.15, 0.08], 32, 6, "Training Loss"))
}
```

### `func confusionMatrixAscii(yTrue: List<int>, yPred: List<int>, numClasses: int) -> str`

Render a formatted terminal confusion matrix table for multi-class classification outputs.

Parameters:

- `yTrue` (`List<int>`): Ground-truth integer class labels.
- `yPred` (`List<int>`): Predicted integer class labels.
- `numClasses` (`int`): Total number of classes.

Returns: Formatted multi-line confusion matrix table.

```up
import { confusionMatrixAscii } from up.ml

func main() {
    out = confusionMatrixAscii([1, 2, 3, 4], [1, 2, 3, 4], 4)
    print(out)
}
```

### `func exportLossCurveSvg(trainVals: List<float>, valVals: List<float>, title: str, subtitle: str, dark: bool = true) -> str`

Export a clean dual-series (train + optional validation) SVG training curve.

Parameters:

- `trainVals` (`List<float>`): Training metric series (for example, loss per step).
- `valVals` (`List<float>`): Optional validation metric series (may be empty).
- `title` (`str`): Chart title.
- `subtitle` (`str`): Subtitle metadata.
- `dark` (`bool`): When true, emits a dark-mode monochrome palette; otherwise light-mode.

Returns: Self-contained SVG markup string.

```up
import { exportLossCurveSvg } from up.ml

func main() {
    out = exportLossCurveSvg([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], "sample", "sample", true)
    print(out)
}
```

### `func exportMetricsCsv(path: str, headers: List<str>, rows: List<List<float>>) -> int`

Export training metrics to a CSV file consumable by up.num, up.plot, or external analysis tools.

Parameters:

- `path` (`str`): Destination CSV file path.
- `headers` (`List<str>`): Column names (for example, ["step", "train_loss", "val_loss", "lr"]).
- `rows` (`List<List<float>>`): 2D row-major numeric values matching headers.

Returns: Number of bytes written.

```up
import { exportMetricsCsv } from up.ml

func main() {
    out = exportMetricsCsv("/tmp/model.upgraph", ["a", "b"], [])
    print(out)
}
```

### `func tensorToNdArrayView(t: Tensor) -> NdArrayView`

Wrap a Tensor's backing buffer as an up.num-compatible strided NdArrayView without copying.

Parameters:

- `t` (`Tensor`): Source up.ml Tensor.

Returns: Zero-copy NdArrayView sharing shape and backing float list.

```up
import { tensorToNdArrayView, randn } from up.ml

func main() {
    x = randn([2, 4], 1, 0.5, true)
    out = tensorToNdArrayView(x)
    print(out)
}
```

### `func ndArrayViewToTensor(eng: AutogradEngine, view: NdArrayView, requiresGrad: bool = false) -> Tensor`

Materialize an up.num-compatible NdArrayView into an AutogradEngine Tensor.

Parameters:

- `eng` (`AutogradEngine`): Target AutogradEngine.
- `view` (`NdArrayView`): Source NdArrayView.
- `requiresGrad` (`bool`): Whether gradients should be tracked on the created Tensor.

Returns: Newly registered Tensor on eng.

```up
import { ndArrayViewToTensor, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    out = ndArrayViewToTensor(eng, view, false)
    print(out)
}
```

## Edge Serving & Quantization {#serving}

Source: `src/serving.up`. INT8/INT4 post-training linear quantization, dynamic batching, latency telemetry, and OpenAI JSON/SSE serving.

```up
import { randn, QuantizedLinearInt8, EdgeServingEngine } from up.ml

func main() {
    w = randn([8, 16], 42, 0.5, false)
    q = QuantizedLinearInt8(w.data, 8, 16)
    srv = EdgeServingEngine("upml-tiny-int8", 128)
    print("INT8 weight bytes:", q.weightBytes(), "serving:", srv.modelName)
}
```

### `class QuantizedLinearInt8`

Per-channel symmetric INT8 quantized linear projection layer storing true 1-byte signed int8 weights.

Parameters:

- `weights` (`List<float>`): Flat row-major FP32 weight values.
- `outDim` (`int`): Output feature dimension.
- `inDim` (`int`): Input feature dimension.

```up
import { QuantizedLinearInt8 } from up.ml

func main() {
    obj = QuantizedLinearInt8([0.1, 0.2, 0.3, 0.4], 8, 8)
    obj.matvecInto([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4])
}
```

#### `QuantizedLinearInt8.init(weights: List<float>, outDim: int, inDim: int)`

Quantize a flat FP32 weight matrix of shape [outDim, inDim] into 1-byte symmetric INT8 channels.

Parameters:

- `weights` (`List<float>`): Flat row-major FP32 weight values.
- `outDim` (`int`): Output feature dimension.
- `inDim` (`int`): Input feature dimension.

#### `QuantizedLinearInt8.matvecInto(x: List<float>, out: List<float>) -> nil`

Compute a dequantized matrix-vector product directly into a caller-provided output buffer.

Parameters:

- `x` (`List<float>`): Input activation vector of length inDim.
- `out` (`List<float>`): Preallocated output vector of length outDim.

#### `QuantizedLinearInt8.matvec(x: List<float>) -> List<float>`

Compute a dequantized matrix-vector product against input vector x.

Parameters:

- `x` (`List<float>`): Input activation vector of length inDim.

Returns: Output vector of length outDim.

#### `QuantizedLinearInt8.weightBytes() -> int`

Return the resident quantized weight storage size in bytes (1 byte per weight plus per-channel scales).

Returns: Quantized weight storage footprint in bytes.

#### `QuantizedLinearInt8.compressionRatio() -> float`

Return the storage compression ratio of INT8 weights plus scales relative to FP32.

Returns: Compression ratio (approximately 4x for large layers).

#### `QuantizedLinearInt8.dequantizeMse(origWeights: List<float>) -> float`

Compute Mean Squared Error between original FP32 weights and dequantized INT8 weights.

Parameters:

- `origWeights` (`List<float>`): Original flat FP32 weights of length outDim * inDim.

Returns: Dequantization MSE scalar.

### `func quantizedLinearInt8FromBytes(qBytes: Bytes, scales: List<float>, outDim: int, inDim: int) -> QuantizedLinearInt8`

Construct a QuantizedLinearInt8 layer directly from pre-quantized 1-byte signed int8 weights and per-row scales without FP64 staging.

Parameters:

- `qBytes` (`Bytes`): Contiguous signed int8 weight buffer of length outDim * inDim.
- `scales` (`List<float>`): Per-output-channel dequantization scales of length outDim.
- `outDim` (`int`): Output feature dimension.
- `inDim` (`int`): Input feature dimension.

Returns: Ready-to-serve QuantizedLinearInt8 layer.

```up
import { quantizedLinearInt8FromBytes } from up.ml

func main() {
    out = quantizedLinearInt8FromBytes(rawBytes, [0.1, 0.2, 0.3, 0.4], 8, 8)
    print(out)
}
```

### `class QuantizedLinearInt4`

Group-wise symmetric INT4 quantized linear projection layer for compact edge deployment.

Parameters:

- `weights` (`List<float>`): Flat row-major FP32 weight values.
- `outDim` (`int`): Output feature dimension.
- `inDim` (`int`): Input feature dimension.
- `groupSize` (`int`): Number of consecutive weights sharing each scale factor.

```up
import { QuantizedLinearInt4 } from up.ml

func main() {
    obj = QuantizedLinearInt4([0.1, 0.2, 0.3, 0.4], 8, 8, 32)
    res = obj.matvec([0.1, 0.2, 0.3, 0.4])
    print(res)
}
```

#### `QuantizedLinearInt4.init(weights: List<float>, outDim: int, inDim: int, groupSize: int)`

Quantize a flat FP32 weight matrix into symmetric INT4 groups of size groupSize.

Parameters:

- `weights` (`List<float>`): Flat row-major FP32 weight values.
- `outDim` (`int`): Output feature dimension.
- `inDim` (`int`): Input feature dimension.
- `groupSize` (`int`): Number of consecutive weights sharing each scale factor.

#### `QuantizedLinearInt4.matvec(x: List<float>) -> List<float>`

Compute a group-dequantized matrix-vector product against input vector x.

Parameters:

- `x` (`List<float>`): Input activation vector of length inDim.

Returns: Output vector of length outDim.

#### `QuantizedLinearInt4.compressionRatio() -> float`

Return the storage compression ratio of packed INT4 weights plus group scales relative to FP32.

Returns: Compression ratio (approaching 8x for large group sizes).

#### `QuantizedLinearInt4.dequantizeMse(origWeights: List<float>) -> float`

Compute Mean Squared Error between original FP32 weights and dequantized INT4 weights.

Parameters:

- `origWeights` (`List<float>`): Original flat FP32 weights of length outDim * inDim.

Returns: Dequantization MSE scalar.

### `class EdgeServingEngine`

Lightweight edge serving formatter for OpenAI-compatible chat completion and SSE responses.

Parameters:

- `modelName` (`str`): Public model name reported in JSON responses.
- `maxContext` (`int`): Maximum supported context length in tokens.

```up
import { EdgeServingEngine } from up.ml

func main() {
    obj = EdgeServingEngine("demo", 4)
    res = obj.formatCompletionResponse("demo", "sample", 3, 3)
    print(res)
}
```

#### `EdgeServingEngine.init(modelName: str, maxContext: int)`

Create an EdgeServingEngine for the specified model identifier and context window.

Parameters:

- `modelName` (`str`): Public model name reported in JSON responses.
- `maxContext` (`int`): Maximum supported context length in tokens.

#### `EdgeServingEngine.formatCompletionResponse(id: str, text: str, promptTokens: int, completionTokens: int) -> str`

Serialize a complete OpenAI-compatible chat.completion JSON payload with usage counters.

Parameters:

- `id` (`str`): Unique completion identifier.
- `text` (`str`): Assistant message content.
- `promptTokens` (`int`): Number of input prompt tokens.
- `completionTokens` (`int`): Number of generated output tokens.

Returns: JSON string ready for HTTP response bodies.

#### `EdgeServingEngine.formatSseDelta(id: str, tokenText: str) -> str`

Serialize a single Server-Sent Events streaming token delta frame.

Parameters:

- `id` (`str`): Unique completion identifier.
- `tokenText` (`str`): Incremental token text emitted in this chunk.

Returns: Formatted SSE line ending with double newline.

### `class LatencyTelemetry`

Request latency recorder computing exact p50, p95, p99, mean, and max percentiles.

```up
import { LatencyTelemetry } from up.ml

func main() {
    obj = LatencyTelemetry()
    obj.recordUs(0.5)
}
```

#### `LatencyTelemetry.init()`

Initialize an empty LatencyTelemetry collector.

#### `LatencyTelemetry.recordUs(latencyUs: float) -> nil`

Record a single observed request latency in microseconds.

Parameters:

- `latencyUs` (`float`): Elapsed duration in microseconds.

#### `LatencyTelemetry.count() -> int`

Return the number of recorded latency samples.

Returns: Sample count.

#### `LatencyTelemetry.meanUs() -> float`

Compute the arithmetic mean latency in microseconds across all samples.

Returns: Mean latency in microseconds (0.0 when empty).

#### `LatencyTelemetry.percentileUs(p: float) -> float`

Compute an arbitrary percentile in [0.0, 1.0] (for example, 0.50, 0.95, 0.99).

Parameters:

- `p` (`float`): Percentile quantile in [0.0, 1.0].

Returns: Latency at quantile p in microseconds.

#### `LatencyTelemetry.p50Us() -> float`

Return the median (p50) latency in microseconds.

Returns: p50 latency in microseconds.

#### `LatencyTelemetry.p95Us() -> float`

Return the 95th percentile (p95) latency in microseconds.

Returns: p95 latency in microseconds.

#### `LatencyTelemetry.p99Us() -> float`

Return the 99th percentile (p99) latency in microseconds.

Returns: p99 latency in microseconds.

### `class BatchInferenceQueue`

Bounded FIFO batch inference queue pairing request batching with EdgeServingEngine formatting.

Parameters:

- `maxBatchSize` (`int`): Maximum number of requests flushed per dispatch batch.

```up
import { BatchInferenceQueue } from up.ml

func main() {
    obj = BatchInferenceQueue(8)
    obj.enqueue("demo", "sample")
}
```

#### `BatchInferenceQueue.init(maxBatchSize: int)`

Initialize a BatchInferenceQueue with an upper bound on batch size.

Parameters:

- `maxBatchSize` (`int`): Maximum number of requests flushed per dispatch batch.

#### `BatchInferenceQueue.enqueue(reqId: str, prompt: str) -> nil`

Enqueue a single inference request identifier and prompt text.

Parameters:

- `reqId` (`str`): Request identifier.
- `prompt` (`str`): Input prompt text.

#### `BatchInferenceQueue.pendingCount() -> int`

Return the number of requests currently waiting in the queue.

Returns: Pending request count.

#### `BatchInferenceQueue.flushBatch(engine: EdgeServingEngine, latencyUsPerItem: float) -> List<str>`

Pop up to maxBatchSize requests, format OpenAI completion payloads, and record telemetry.

Parameters:

- `engine` (`EdgeServingEngine`): EdgeServingEngine used to serialize responses.
- `latencyUsPerItem` (`float`): Simulated or measured per-item serving latency in microseconds.

Returns: List of formatted JSON response strings for the flushed batch.

## Native Model Graph IR (.upgraph) {#graph-ir}

Source: `src/graph_ir.up`. Symbolic-shape N-D ModelGraph IR supporting static/dynamic shapes, control-flow subgraphs (If/Loop/Scan), fused LLM ops, quantization, and training metadata.

```up
import { ModelGraph, GraphDType } from up.ml

func main() {
    g = ModelGraph("tiny-mlp", 18)
    _ = g.addInput("x", GraphDType.F32, [1, 4]).addOutput("y", GraphDType.F32, [1, 2])
    print("Graph:", g.name, "inputs:", len(g.inputs))
}
```

### `enum GraphDType`

Data type identifier for tensors and weights inside a ModelGraph.

```up
import { GraphDType } from up.ml

func main() {
    mode = GraphDType.F64 # also: GraphDType.F32, GraphDType.F16
    print("selected:", mode)
}
```

Variants: `F64`, `F32`, `F16`, `BF16`, `I64`, `I32`, `I8`, `I4`, `Bool`

### `enum WeightEncoding`

Weight storage encoding strategy inside a serialized .upgraph archive.

```up
import { WeightEncoding } from up.ml

func main() {
    mode = WeightEncoding.RawF32 # also: WeightEncoding.Fp16Packed, WeightEncoding.Bf16Packed
    print("selected:", mode)
}
```

Variants: `RawF32`, `Fp16Packed`, `Bf16Packed`, `Int8Symmetric`, `Int4Symmetric`, `SparseCsrF32`, `DeltaRleF32`

### `func graphDTypeName(dt: GraphDType) -> str`

Convert a GraphDType enum variant to its canonical string name.

Parameters:

- `dt` (`GraphDType`): GraphDType variant.

Returns: Canonical uppercase type name string.

```up
import { graphDTypeName } from up.ml

func main() {
    out = graphDTypeName(dt)
    print(out)
}
```

### `func parseGraphDType(name: str) -> GraphDType`

Parse a canonical uppercase dtype string into a GraphDType variant.

Parameters:

- `name` (`str`): Canonical dtype name string.

Returns: Matching GraphDType variant (defaults to F32).

```up
import { parseGraphDType } from up.ml

func main() {
    out = parseGraphDType("demo")
    print(out)
}
```

### `func graphDTypeTag(dt: GraphDType) -> int`

Convert a GraphDType variant to its integer tag for compact binary encoding.

Parameters:

- `dt` (`GraphDType`): GraphDType variant.

Returns: Integer tag in 0..8.

```up
import { graphDTypeTag } from up.ml

func main() {
    out = graphDTypeTag(dt)
    print(out)
}
```

### `func graphDTypeFromTag(tag: int) -> GraphDType`

Decode an integer tag back into a GraphDType variant.

Parameters:

- `tag` (`int`): Integer tag in 0..8.

Returns: Decoded GraphDType variant.

```up
import { graphDTypeFromTag } from up.ml

func main() {
    out = graphDTypeFromTag(4)
    print(out)
}
```

### `func weightEncodingTag(enc: WeightEncoding) -> int`

Convert a WeightEncoding variant to its integer tag for binary serialization.

Parameters:

- `enc` (`WeightEncoding`): WeightEncoding variant.

Returns: Integer tag in 0..6.

```up
import { weightEncodingTag } from up.ml

func main() {
    out = weightEncodingTag(enc)
    print(out)
}
```

### `func weightEncodingFromTag(tag: int) -> WeightEncoding`

Decode an integer tag into a WeightEncoding variant.

Parameters:

- `tag` (`int`): Integer tag in 0..6.

Returns: Decoded WeightEncoding variant.

```up
import { weightEncodingFromTag } from up.ml

func main() {
    out = weightEncodingFromTag(4)
    print(out)
}
```

### `class GraphTensorSpec`

Named tensor specification supporting both static integers and symbolic dynamic dimensions.

Parameters:

- `name` (`str`): Tensor name inside the graph.
- `dtype` (`GraphDType`): Element data type.
- `dims` (`List<int>`): Static integer shape (-1 denotes a dynamic dimension).
- `symDims` (`List<str>`): Optional symbolic dimension names (empty string for static dims).

```up
import { GraphTensorSpec } from up.ml

func main() {
    obj = GraphTensorSpec("demo", dtype, [1, 2, 3, 4], List<str>())
    res = obj.isDynamic()
    print(res)
}
```

#### `GraphTensorSpec.init(name: str, dtype: GraphDType, dims: List<int>, symDims: List<str> = List<str>())`

Construct a GraphTensorSpec with static integer dimensions (use -1 for dynamic dims).

Parameters:

- `name` (`str`): Tensor name inside the graph.
- `dtype` (`GraphDType`): Element data type.
- `dims` (`List<int>`): Static integer shape (-1 denotes a dynamic dimension).
- `symDims` (`List<str>`): Optional symbolic dimension names (empty string for static dims).

#### `GraphTensorSpec.isDynamic() -> bool`

Return true when any dimension in this tensor spec is dynamic or symbolic.

Returns: True if symbolic or negative dimensions exist.

### `class GraphAttr`

Typed key-value attribute attached to a GraphNode.

Parameters:

- `key` (`str`): Attribute key name.
- `kind` (`str`): Attribute payload kind.

```up
import { GraphAttr } from up.ml

func main() {
    obj = GraphAttr("sample", "sample")
    print(obj)
}
```

#### `GraphAttr.init(key: str, kind: str)`

Construct a GraphAttr with explicit kind ("int", "float", "str", "ints", "floats").

Parameters:

- `key` (`str`): Attribute key name.
- `kind` (`str`): Attribute payload kind.

### `func graphAttrInt(key: str, val: int) -> GraphAttr`

Create an integer GraphAttr.

Parameters:

- `key` (`str`): Attribute name.
- `val` (`int`): Integer value.

Returns: Configured GraphAttr instance.

```up
import { graphAttrInt } from up.ml

func main() {
    out = graphAttrInt("sample", 4)
    print(out)
}
```

### `func graphAttrFloat(key: str, val: float) -> GraphAttr`

Create a floating-point GraphAttr.

Parameters:

- `key` (`str`): Attribute name.
- `val` (`float`): Float value.

Returns: Configured GraphAttr instance.

```up
import { graphAttrFloat } from up.ml

func main() {
    out = graphAttrFloat("sample", 0.5)
    print(out)
}
```

### `func graphAttrStr(key: str, val: str) -> GraphAttr`

Create a string GraphAttr.

Parameters:

- `key` (`str`): Attribute name.
- `val` (`str`): String value.

Returns: Configured GraphAttr instance.

```up
import { graphAttrStr } from up.ml

func main() {
    out = graphAttrStr("sample", "sample")
    print(out)
}
```

### `func graphAttrInts(key: str, vals: List<int>) -> GraphAttr`

Create an integer-list GraphAttr.

Parameters:

- `key` (`str`): Attribute name.
- `vals` (`List<int>`): Integer list value.

Returns: Configured GraphAttr instance.

```up
import { graphAttrInts } from up.ml

func main() {
    out = graphAttrInts("sample", [1, 2, 3, 4])
    print(out)
}
```

### `class GraphWeight`

Weight tensor stored inside a ModelGraph with selectable compression encoding.

Parameters:

- `name` (`str`): Unique initializer name.
- `shape` (`List<int>`): Tensor dimensions.
- `data` (`List<float>`): Flat floating-point values.
- `encoding` (`WeightEncoding`): Binary storage encoding strategy.

```up
import { GraphWeight } from up.ml

func main() {
    obj = GraphWeight("demo", [2, 4], [0.1, 0.2, 0.3, 0.4], WeightEncoding.RawF32)
    print(obj)
}
```

#### `GraphWeight.init(name: str, shape: List<int>, data: List<float>, encoding: WeightEncoding = WeightEncoding.RawF32)`

Construct a GraphWeight with float values and target storage encoding.

Parameters:

- `name` (`str`): Unique initializer name.
- `shape` (`List<int>`): Tensor dimensions.
- `data` (`List<float>`): Flat floating-point values.
- `encoding` (`WeightEncoding`): Binary storage encoding strategy.

### `class GraphNode`

Single computation operator node inside a ModelGraph DAG or control-flow subgraph.

Parameters:

- `name` (`str`): Unique node identifier.
- `opType` (`str`): Canonical operator name (for example, "Gemm", "RMSNorm", "FusedLinearBiasAct", "If").
- `inputs` (`List<str>`): Ordered input tensor names.
- `outputs` (`List<str>`): Ordered output tensor names.

```up
import { GraphNode } from up.ml

func main() {
    obj = GraphNode("demo", "sample", ["a", "b"], ["a", "b"])
    res = obj.addAttr(attr)
    print(res)
}
```

#### `GraphNode.init(name: str, opType: str, inputs: List<str>, outputs: List<str>)`

Construct a GraphNode with op type, input tensor names, and output tensor names.

Parameters:

- `name` (`str`): Unique node identifier.
- `opType` (`str`): Canonical operator name (for example, "Gemm", "RMSNorm", "FusedLinearBiasAct", "If").
- `inputs` (`List<str>`): Ordered input tensor names.
- `outputs` (`List<str>`): Ordered output tensor names.

#### `GraphNode.addAttr(attr: GraphAttr) -> GraphNode`

Attach a typed attribute to this node.

Parameters:

- `attr` (`GraphAttr`): GraphAttr instance to append.

Returns: Self for fluent chaining.

#### `GraphNode.getIntAttr(key: str, fallback: int) -> int`

Look up an integer attribute by key with a fallback default.

Parameters:

- `key` (`str`): Attribute key.
- `fallback` (`int`): Default value when absent.

Returns: Integer attribute value or fallback.

#### `GraphNode.getFloatAttr(key: str, fallback: float) -> float`

Look up a float attribute by key with a fallback default.

Parameters:

- `key` (`str`): Attribute key.
- `fallback` (`float`): Default value when absent.

Returns: Float attribute value or fallback.

#### `GraphNode.getStrAttr(key: str, fallback: str) -> str`

Look up a string attribute by key with a fallback default.

Parameters:

- `key` (`str`): Attribute key.
- `fallback` (`str`): Default value when absent.

Returns: String attribute value or fallback.

### `class GraphSubgraph`

Embedded subgraph for structured control flow (If branches, Loop bodies, Scan steps).

Parameters:

- `id` (`str`): Unique subgraph identifier referenced by parent control-flow nodes.
- `inputs` (`List<str>`): Subgraph input tensor names.
- `outputs` (`List<str>`): Subgraph output tensor names.

```up
import { GraphSubgraph } from up.ml

func main() {
    obj = GraphSubgraph("demo", ["a", "b"], ["a", "b"])
    print(obj)
}
```

#### `GraphSubgraph.init(id: str, inputs: List<str>, outputs: List<str>)`

Construct a named control-flow GraphSubgraph.

Parameters:

- `id` (`str`): Unique subgraph identifier referenced by parent control-flow nodes.
- `inputs` (`List<str>`): Subgraph input tensor names.
- `outputs` (`List<str>`): Subgraph output tensor names.

### `class GraphTrainingMeta`

Optional training, LoRA, and provenance metadata embedded directly in a .upgraph file.

```up
import { GraphTrainingMeta } from up.ml

func main() {
    obj = GraphTrainingMeta()
    print(obj)
}
```

#### `GraphTrainingMeta.init()`

Construct empty GraphTrainingMeta.

### `class GraphExpressivityReport`

Expressivity audit comparing a ModelGraph against standard static inference formats.

Parameters:

- `opCount` (`int`): Total number of operator nodes.
- `uniqueOps` (`int`): Number of distinct operator types.
- `paramCount` (`int`): Total scalar weight parameters.

```up
import { GraphExpressivityReport } from up.ml

func main() {
    obj = GraphExpressivityReport(4, 4, 4)
    print(obj)
}
```

#### `GraphExpressivityReport.init(opCount: int, uniqueOps: int, paramCount: int)`

Construct a GraphExpressivityReport summary.

Parameters:

- `opCount` (`int`): Total number of operator nodes.
- `uniqueOps` (`int`): Number of distinct operator types.
- `paramCount` (`int`): Total scalar weight parameters.

### `class ModelGraph`

Native up.ml computation graph container supporting inference, training, control flow, and quantization.

Parameters:

- `name` (`str`): Human-readable model graph name.
- `opsetVersion` (`int`): Target ONNX-compatible opset version (default 18).

```up
import { ModelGraph } from up.ml

func main() {
    obj = ModelGraph("demo", 18)
    res = obj.addInput("demo", dtype, [1, 2, 3, 4], List<str>())
    print(res)
}
```

#### `ModelGraph.init(name: str, opsetVersion: int = 18)`

Create an empty ModelGraph with producer and opset metadata.

Parameters:

- `name` (`str`): Human-readable model graph name.
- `opsetVersion` (`int`): Target ONNX-compatible opset version (default 18).

#### `ModelGraph.addInput(name: str, dtype: GraphDType, dims: List<int>, symDims: List<str> = List<str>()) -> ModelGraph`

Declare a graph input tensor specification.

Parameters:

- `name` (`str`): Input tensor name.
- `dtype` (`GraphDType`): Element data type.
- `dims` (`List<int>`): Static dimensions (-1 for dynamic).
- `symDims` (`List<str>`): Optional symbolic dimension labels.

Returns: Self for fluent chaining.

#### `ModelGraph.addOutput(name: str, dtype: GraphDType, dims: List<int>, symDims: List<str> = List<str>()) -> ModelGraph`

Declare a graph output tensor specification.

Parameters:

- `name` (`str`): Output tensor name.
- `dtype` (`GraphDType`): Element data type.
- `dims` (`List<int>`): Static dimensions (-1 for dynamic).
- `symDims` (`List<str>`): Optional symbolic dimension labels.

Returns: Self for fluent chaining.

#### `ModelGraph.addWeight(name: str, shape: List<int>, data: List<float>, encoding: WeightEncoding = WeightEncoding.RawF32) -> ModelGraph`

Add a constant parameter/weight tensor to the graph.

Parameters:

- `name` (`str`): Weight tensor name.
- `shape` (`List<int>`): Tensor dimensions.
- `data` (`List<float>`): Flat float payload.
- `encoding` (`WeightEncoding`): Storage encoding strategy.

Returns: Self for fluent chaining.

#### `ModelGraph.addNode(node: GraphNode) -> ModelGraph`

Append an operator node to the graph.

Parameters:

- `node` (`GraphNode`): GraphNode instance.

Returns: Self for fluent chaining.

#### `ModelGraph.addSubgraph(sub: GraphSubgraph) -> ModelGraph`

Register an embedded control-flow subgraph (for If, Loop, or Scan nodes).

Parameters:

- `sub` (`GraphSubgraph`): GraphSubgraph instance.

Returns: Self for fluent chaining.

#### `ModelGraph.setMeta(key: str, val: str) -> ModelGraph`

Attach a string key-value metadata pair to the graph header.

Parameters:

- `key` (`str`): Metadata key.
- `val` (`str`): Metadata value.

Returns: Self for fluent chaining.

#### `ModelGraph.paramCount() -> int`

Count the total number of scalar parameters stored in all weights.

Returns: Total scalar parameter count.

#### `ModelGraph.findWeightIndex(name: str) -> int`

Find a weight tensor index by name, or return -1 if not found.

Parameters:

- `name` (`str`): Weight tensor name.

Returns: Zero-based index into this.weights, or -1.

#### `ModelGraph.findSubgraphIndex(id: str) -> int`

Find a control-flow subgraph index by ID, or return -1 if absent.

Parameters:

- `id` (`str`): Subgraph identifier.

Returns: Zero-based index into this.subgraphs, or -1.

#### `ModelGraph.validate() -> bool`

Validate graph topological soundness, ensuring every node input is produced before use.

Returns: True if all node inputs and graph outputs resolve cleanly without cycles.

#### `ModelGraph.expressivityReport() -> GraphExpressivityReport`

Compute an expressivity audit report summarizing symbolic shapes, control flow, fused ops, quantization, and training metadata.

Returns: Populated GraphExpressivityReport instance.

## High-Compression .upgraph Codec {#graph-codec}

Source: `src/graph_codec.up`. Binary UPGR v1 container with string interning, varint encoding, FP16/BF16/INT8/INT4/SparseCSR/DeltaRLE adaptive compression, and FNV-64a integrity verification.

```up
import { ModelGraph, GraphDType, encodeUpGraph, decodeUpGraph } from up.ml

func main() {
    g = ModelGraph("edge-net", 18)
    _ = g.addInput("x", GraphDType.F32, [1, 8]).addOutput("y", GraphDType.F32, [1, 4])
    raw = encodeUpGraph(g)
    restored = decodeUpGraph(raw)
    print("UPGR bytes:", len(raw), "restored:", restored.name)
}
```

### `func upGraphChecksumParts(data: Bytes) -> List<int>`

Compute a deterministic FNV-1a 64 bit integrity hash split into [lo32, hi30] limbs for exact parity across native 64-bit and JS/Web runtimes.

Parameters:

- `data` (`Bytes`): Raw binary buffer.

Returns: Two-element list [lo32, hi30] representing the masked 62 bit FNV-1a digest.

```up
import { upGraphChecksumParts } from up.ml

func main() {
    out = upGraphChecksumParts(rawBytes)
    print(out)
}
```

### `func upGraphChecksum(data: Bytes) -> int`

Compute a deterministic FNV-1a 64 bit integrity hash (masked to positive 62 bit int) over raw bytes.

Parameters:

- `data` (`Bytes`): Raw binary buffer.

Returns: Positive integer checksum digest.

```up
import { upGraphChecksum } from up.ml

func main() {
    out = upGraphChecksum(rawBytes)
    print(out)
}
```

### `func floatToF16Bits(val: float) -> int`

Encode a float value into its 16 bit IEEE 754 binary16 (FP16) bit pattern.

Parameters:

- `val` (`float`): Input floating-point value.

Returns: Unsigned 16 bit FP16 integer.

```up
import { floatToF16Bits } from up.ml

func main() {
    out = floatToF16Bits(0.5)
    print(out)
}
```

### `func floatToBf16Bits(val: float) -> int`

Encode a float value into its 16 bit bfloat16 bit pattern (upper 16 bits of IEEE 754 F32).

Parameters:

- `val` (`float`): Input floating-point value.

Returns: Unsigned 16 bit BF16 integer.

```up
import { floatToBf16Bits } from up.ml

func main() {
    out = floatToBf16Bits(0.5)
    print(out)
}
```

### `class UpBinWriter`

Growable binary writer supporting varints, zigzag signed ints, F32, F64, and length-prefixed strings.

```up
import { UpBinWriter } from up.ml

func main() {
    obj = UpBinWriter()
    obj.writeU8(4)
}
```

#### `UpBinWriter.init()`

Initialize an empty UpBinWriter.

#### `UpBinWriter.writeU8(b: int) -> nil`

Append a single unsigned byte (0..255).

Parameters:

- `b` (`int`): Byte value.

#### `UpBinWriter.writeU16Le(v: int) -> nil`

Append a little-endian unsigned 16 bit integer.

Parameters:

- `v` (`int`): 16 bit value.

#### `UpBinWriter.writeU32Le(v: int) -> nil`

Append a little-endian unsigned 32 bit integer.

Parameters:

- `v` (`int`): 32 bit value.

#### `UpBinWriter.writeVarUInt(val: int) -> nil`

Append an unsigned LEB128 varint (1 to 9 bytes).

Parameters:

- `val` (`int`): Non-negative integer.

#### `UpBinWriter.writeVarSInt(val: int) -> nil`

Append a ZigZag-encoded signed LEB128 varint.

Parameters:

- `val` (`int`): Signed integer.

#### `UpBinWriter.writeF32(v: float) -> nil`

Append a little-endian IEEE 754 float32 (4 bytes).

Parameters:

- `v` (`float`): Floating-point value.

#### `UpBinWriter.writeF64(v: float) -> nil`

Append a little-endian IEEE 754 float64 (8 bytes).

Parameters:

- `v` (`float`): Floating-point value.

#### `UpBinWriter.writeStr(s: str) -> nil`

Append a varint length-prefixed UTF-8 string.

Parameters:

- `s` (`str`): String payload.

#### `UpBinWriter.writeRawBytes(raw: Bytes) -> nil`

Append raw bytes directly without a length prefix.

Parameters:

- `raw` (`Bytes`): Byte buffer to append.

#### `UpBinWriter.toBytes() -> Bytes`

Materialize the accumulated stream into an immutable Bytes buffer.

Returns: Finalized Bytes object.

### `class UpBinReader`

Cursor-based binary reader paired with UpBinWriter.

Parameters:

- `data` (`Bytes`): Binary buffer to read.

```up
import { UpBinReader } from up.ml

func main() {
    obj = UpBinReader(rawBytes)
    res = obj.readU8()
    print(res)
}
```

#### `UpBinReader.init(data: Bytes)`

Construct an UpBinReader positioned at byte 0.

Parameters:

- `data` (`Bytes`): Binary buffer to read.

#### `UpBinReader.readU8() -> int`

Read a single unsigned byte.

Returns: Byte value in 0..255.

#### `UpBinReader.readU16Le() -> int`

Read a little-endian unsigned 16 bit integer.

Returns: 16 bit integer value.

#### `UpBinReader.readU32Le() -> int`

Read a little-endian unsigned 32 bit integer.

Returns: 32 bit integer value.

#### `UpBinReader.readVarUInt() -> int`

Read an unsigned LEB128 varint.

Returns: Decoded non-negative integer.

#### `UpBinReader.readVarSInt() -> int`

Read a ZigZag-encoded signed LEB128 varint.

Returns: Decoded signed integer.

#### `UpBinReader.readF32() -> float`

Read a little-endian IEEE 754 float32.

Returns: Decoded float value.

#### `UpBinReader.readF64() -> float`

Read a little-endian IEEE 754 float64.

Returns: Decoded float value.

#### `UpBinReader.readStr() -> str`

Read a varint length-prefixed UTF-8 string.

Returns: Decoded string.

#### `UpBinReader.readBytesSlice(n: int) -> Bytes`

Read and advance past a fixed-length Bytes sub-slice.

Parameters:

- `n` (`int`): Number of bytes to read from the current cursor.

Returns: Bytes buffer of length n.

### `class UpStringTable`

String interning table for compact symbol-ID encoding inside .upgraph archives.

```up
import { UpStringTable } from up.ml

func main() {
    obj = UpStringTable()
    res = obj.intern("sample")
    print(res)
}
```

#### `UpStringTable.init()`

Construct an empty UpStringTable.

#### `UpStringTable.intern(s: str) -> int`

Intern a string and return its compact integer symbol ID.

Parameters:

- `s` (`str`): String to intern.

Returns: Zero-based integer ID.

### `class UpGraphStats`

Summary statistics of an encoded .upgraph archive.

Parameters:

- `totalBytes` (`int`): Encoded .upgraph file size in bytes.
- `rawF32Bytes` (`int`): Equivalent uncompressed FP32 payload size in bytes.

```up
import { UpGraphStats } from up.ml

func main() {
    obj = UpGraphStats(4, 4)
    print(obj)
}
```

#### `UpGraphStats.init(totalBytes: int, rawF32Bytes: int)`

Construct an UpGraphStats summary.

Parameters:

- `totalBytes` (`int`): Encoded .upgraph file size in bytes.
- `rawF32Bytes` (`int`): Equivalent uncompressed FP32 payload size in bytes.

### `func encodeWeightPayload(w: UpBinWriter, wt: GraphWeight) -> nil`

Encode a single GraphWeight payload using its selected WeightEncoding strategy.

Parameters:

- `w` (`UpBinWriter`): Target UpBinWriter.
- `wt` (`GraphWeight`): GraphWeight to encode.

```up
import { encodeWeightPayload } from up.ml

func main() {
    encodeWeightPayload(w, wt)
}
```

### `func decodeWeightPayload(r: UpBinReader, enc: WeightEncoding) -> List<float>`

Decode a single GraphWeight payload according to its WeightEncoding tag.

Parameters:

- `r` (`UpBinReader`): Source UpBinReader.
- `enc` (`WeightEncoding`): WeightEncoding variant.

Returns: Decoded flat List<float> tensor values.

```up
import { decodeWeightPayload } from up.ml

func main() {
    out = decodeWeightPayload(r, enc)
    print(out)
}
```

### `func encodeGraphNode(w: UpBinWriter, st: UpStringTable, nd: GraphNode) -> nil`

Helper to encode a single GraphNode using interned symbol IDs.

Parameters:

- `w` (`UpBinWriter`): Target UpBinWriter.
- `st` (`UpStringTable`): String interning table.
- `nd` (`GraphNode`): GraphNode to serialize.

```up
import { encodeGraphNode } from up.ml

func main() {
    encodeGraphNode(w, st, nd)
}
```

### `func decodeGraphNode(r: UpBinReader, strTab: List<str>) -> GraphNode`

Helper to decode a single GraphNode from an UpBinReader and string table.

Parameters:

- `r` (`UpBinReader`): Source UpBinReader.
- `strTab` (`List<str>`): Decoded string table.

Returns: Reconstructed GraphNode.

```up
import { decodeGraphNode } from up.ml

func main() {
    out = decodeGraphNode(r, ["a", "b"])
    print(out)
}
```

### `func encodeUpGraph(g: ModelGraph) -> Bytes`

Serialize a ModelGraph into compact binary .upgraph (UPGR v1) bytes with string interning and FNV-64a integrity trailer.

Parameters:

- `g` (`ModelGraph`): Source ModelGraph.

Returns: Encoded .upgraph binary Bytes buffer.

```up
import { encodeUpGraph, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = encodeUpGraph(graph)
    print(out)
}
```

### `func decodeUpGraph(data: Bytes) -> ModelGraph`

Decode and verify a binary .upgraph (UPGR v1) buffer back into a ModelGraph.

Parameters:

- `data` (`Bytes`): Raw .upgraph binary bytes.

Returns: Decoded and checksum-verified ModelGraph.

```up
import { decodeUpGraph } from up.ml

func main() {
    out = decodeUpGraph(rawBytes)
    print(out)
}
```

### `func saveUpGraph(path: str, g: ModelGraph) -> int`

Save a ModelGraph to disk in native .upgraph format.

Parameters:

- `path` (`str`): Destination .upgraph path.
- `g` (`ModelGraph`): ModelGraph to save.

Returns: Number of bytes written to disk.

```up
import { saveUpGraph, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = saveUpGraph("/tmp/model.upgraph", graph)
    print(out)
}
```

### `func loadUpGraph(path: str) -> ModelGraph`

Load and verify a ModelGraph from a .upgraph file on disk.

Parameters:

- `path` (`str`): Source .upgraph path.

Returns: Decoded ModelGraph.

```up
import { loadUpGraph } from up.ml

func main() {
    out = loadUpGraph("/tmp/model.upgraph")
    print(out)
}
```

### `func inspectUpGraph(data: Bytes) -> UpGraphStats`

Inspect an encoded .upgraph byte buffer and report compression ratio, sizes, and integrity status.

Parameters:

- `data` (`Bytes`): Encoded .upgraph bytes.

Returns: UpGraphStats report.

```up
import { inspectUpGraph } from up.ml

func main() {
    out = inspectUpGraph(rawBytes)
    print(out)
}
```

## Graph Optimizer & InferenceSession {#graph-opt}

Source: `src/graph_opt.up`. Dead-node elimination, operator fusion (FusedLinearBiasAct, FusedResidualRMSNorm), adaptive weight compression, and standalone zero-tape GraphInferenceSession.

```up
import { ModelGraph, GraphDType, optimizeModelGraph } from up.ml

func main() {
    g = ModelGraph("opt-net", 18)
    _ = g.addInput("x", GraphDType.F32, [1, 4]).addOutput("y", GraphDType.F32, [1, 4])
    opt = optimizeModelGraph(g)
    print("Optimized nodes:", len(opt.nodes))
}
```

### `class GraphOptReport`

Result summary of running optimization passes on a ModelGraph.

Parameters:

- `origNodes` (`int`): Node count before optimization.
- `optNodes` (`int`): Node count after optimization.

```up
import { GraphOptReport } from up.ml

func main() {
    obj = GraphOptReport(4, 4)
    print(obj)
}
```

#### `GraphOptReport.init(origNodes: int, optNodes: int)`

Construct a GraphOptReport summary.

Parameters:

- `origNodes` (`int`): Node count before optimization.
- `optNodes` (`int`): Node count after optimization.

### `func cloneModelGraph(g: ModelGraph) -> ModelGraph`

Deep-clone a ModelGraph so optimization passes remain pure and non-destructive.

Parameters:

- `g` (`ModelGraph`): Source ModelGraph.

Returns: Independent copy of the ModelGraph.

```up
import { cloneModelGraph, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = cloneModelGraph(graph)
    print(out)
}
```

### `func eliminateDeadNodes(g: ModelGraph) -> ModelGraph`

Eliminate unreachable dead nodes whose outputs never feed any graph output.

Parameters:

- `g` (`ModelGraph`): Input ModelGraph.

Returns: New ModelGraph with dead nodes removed.

```up
import { eliminateDeadNodes, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = eliminateDeadNodes(graph)
    print(out)
}
```

### `func fuseGraphOperators(g: ModelGraph) -> ModelGraph`

Fuse adjacent operator patterns (MatMul+Add -> Gemm, Gemm+Act -> FusedLinearBiasAct, Add+RMSNorm -> FusedResidualRMSNorm).

Parameters:

- `g` (`ModelGraph`): Input ModelGraph.

Returns: Optimized ModelGraph with fused nodes.

```up
import { fuseGraphOperators, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = fuseGraphOperators(graph)
    print(out)
}
```

### `func compressGraphWeights(g: ModelGraph, mode: str = "auto") -> ModelGraph`

Apply an adaptive weight storage compression policy across weights in a ModelGraph. Modes: "auto" (sparse CSR if >=55% zero, DeltaRle if repeated, else FP16), "fp16", "bf16", "int8", "int4", "lossless".

Parameters:

- `g` (`ModelGraph`): Input ModelGraph.
- `mode` (`str`): Compression mode string.

Returns: ModelGraph with updated WeightEncoding fields.

```up
import { compressGraphWeights, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = compressGraphWeights(graph, "auto")
    print(out)
}
```

### `func optimizeModelGraph(g: ModelGraph, weightMode: str = "auto") -> ModelGraph`

Run the full optimization pipeline (Dead Node Elimination, Operator Fusion, and Weight Compression).

Parameters:

- `g` (`ModelGraph`): Input ModelGraph.
- `weightMode` (`str`): Target weight compression mode ("lossless", "auto", "fp16", "int8", "int4").

Returns: Optimized ModelGraph.

```up
import { optimizeModelGraph, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = optimizeModelGraph(graph, "auto")
    print(out)
}
```

### `func graphTanhScalar(x: float) -> float`

Compute scalar hyperbolic tangent tanh(x) numerically stably using math.exp.

Parameters:

- `x` (`float`): Input scalar.

Returns: Hyperbolic tangent value in [-1, 1].

```up
import { graphTanhScalar } from up.ml

func main() {
    out = graphTanhScalar(0.5)
    print(out)
}
```

### `func graphApplyAct(x: float, actName: str) -> float`

Apply an elementwise activation function by canonical name.

Parameters:

- `x` (`float`): Input scalar.
- `actName` (`str`): Activation name ("Relu", "Gelu", "Silu", "Sigmoid", "Tanh").

Returns: Activated scalar value.

```up
import { graphApplyAct } from up.ml

func main() {
    out = graphApplyAct(0.5, "demo")
    print(out)
}
```

### `class GraphInferenceSession`

Standalone zero-autograd-overhead inference runtime for ModelGraph and .upgraph archives.

Parameters:

- `g` (`ModelGraph`): ModelGraph to execute.

```up
import { GraphInferenceSession, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    obj = GraphInferenceSession(graph)
    obj.evalLinearNode(nd, {})
}
```

#### `GraphInferenceSession.init(g: ModelGraph)`

Initialize a GraphInferenceSession from a ModelGraph.

Parameters:

- `g` (`ModelGraph`): ModelGraph to execute.

#### `GraphInferenceSession.evalLinearNode(nd: GraphNode, tensors: Map<str, List<float>>) -> nil`

Execute MatMul, Gemm, or FusedLinearBiasAct node against live tensors.

Parameters:

- `nd` (`GraphNode`): GraphNode to execute.
- `tensors` (`Map<str, List<float>>`): Mutable tensor activation map.

#### `GraphInferenceSession.evalElemNormNode(nd: GraphNode, tensors: Map<str, List<float>>) -> bool`

Execute elementwise arithmetic, activation, clip, and softmax/normalization nodes.

Parameters:

- `nd` (`GraphNode`): GraphNode to execute.
- `tensors` (`Map<str, List<float>>`): Mutable tensor activation map.

Returns: True if op was handled.

#### `GraphInferenceSession.evalSpatialAttnNode(nd: GraphNode, tensors: Map<str, List<float>>) -> bool`

Execute Conv, Reshape, Transpose, Concat, Slice, RoPE, and Attention ONNX OpSet 18 nodes.

Parameters:

- `nd` (`GraphNode`): GraphNode to execute.
- `tensors` (`Map<str, List<float>>`): Mutable tensor activation map.

Returns: True if op was handled.

#### `GraphInferenceSession.evalNodes(nodes: List<GraphNode>, tensors: Map<str, List<float>>) -> nil`

Execute a list of GraphNodes against a live tensor map.

Parameters:

- `nodes` (`List<GraphNode>`): Nodes in topological order.
- `tensors` (`Map<str, List<float>>`): Mutable tensor activation map.

#### `GraphInferenceSession.run(feedMap: Map<str, List<float>>) -> Map<str, List<float>>`

Run forward inference given a named input tensor map and return named output tensors.

Parameters:

- `feedMap` (`Map<str, List<float>>`): Map of input tensor name to flat List<float>.

Returns: Map of graph output tensor name to flat List<float>.

#### `GraphInferenceSession.avgLatencyUs() -> float`

Return the average inference latency in microseconds across all run() invocations.

Returns: Mean latency in microseconds.

### `func loadInferenceSession(path: str) -> GraphInferenceSession`

Load a .upgraph file directly into an executable GraphInferenceSession.

Parameters:

- `path` (`str`): Filesystem path to a .upgraph file.

Returns: Ready-to-run GraphInferenceSession.

```up
import { loadInferenceSession } from up.ml

func main() {
    out = loadInferenceSession("/tmp/model.upgraph")
    print(out)
}
```

## Bidirectional ONNX Protobuf Codec {#onnx-codec}

Source: `src/onnx_codec.up`. Pure-up ONNX IR v9 / Opset 18 binary Protobuf encoder and decoder with automatic fused-op lowering and cross-format compression benchmarks.

```up
import { ModelGraph, GraphDType, exportToOnnxBytes, importFromOnnxBytes } from up.ml

func main() {
    g = ModelGraph("onnx-demo", 18)
    _ = g.addInput("x", GraphDType.F32, [1, 4]).addOutput("y", GraphDType.F32, [1, 4])
    proto = exportToOnnxBytes(g)
    back = importFromOnnxBytes(proto)
    print("ONNX IR round-trip bytes:", len(proto), "name:", back.name)
}
```

### `func graphDTypeToOnnx(dt: GraphDType) -> int`

Convert a GraphDType to its official ONNX TensorProto.DataType integer code.

Parameters:

- `dt` (`GraphDType`): GraphDType variant.

Returns: ONNX TensorProto DataType enum integer (1=FLOAT, 11=DOUBLE, 10=FLOAT16, 16=BFLOAT16, 7=INT64, 6=INT32, 3=INT8, 9=BOOL).

```up
import { graphDTypeToOnnx } from up.ml

func main() {
    out = graphDTypeToOnnx(dt)
    print(out)
}
```

### `func onnxToGraphDType(code: int) -> GraphDType`

Convert an ONNX TensorProto.DataType integer code into a GraphDType variant.

Parameters:

- `code` (`int`): ONNX DataType integer.

Returns: Corresponding GraphDType variant.

```up
import { onnxToGraphDType } from up.ml

func main() {
    out = onnxToGraphDType(4)
    print(out)
}
```

### `func pbWriteVarintField(w: UpBinWriter, fieldNum: int, val: int) -> nil`

Append a Protobuf field tag and varint value to an UpBinWriter.

Parameters:

- `w` (`UpBinWriter`): Target writer.
- `fieldNum` (`int`): Protobuf field number.
- `val` (`int`): Non-negative integer value.

```up
import { pbWriteVarintField } from up.ml

func main() {
    pbWriteVarintField(w, 4, 4)
}
```

### `func pbWriteBytesField(w: UpBinWriter, fieldNum: int, payload: Bytes) -> nil`

Append a Protobuf length-delimited byte field to an UpBinWriter.

Parameters:

- `w` (`UpBinWriter`): Target writer.
- `fieldNum` (`int`): Protobuf field number.
- `payload` (`Bytes`): Embedded bytes payload.

```up
import { pbWriteBytesField } from up.ml

func main() {
    pbWriteBytesField(w, 4, rawBytes)
}
```

### `func pbWriteStrField(w: UpBinWriter, fieldNum: int, s: str) -> nil`

Append a Protobuf UTF-8 string field to an UpBinWriter.

Parameters:

- `w` (`UpBinWriter`): Target writer.
- `fieldNum` (`int`): Protobuf field number.
- `s` (`str`): String payload.

```up
import { pbWriteStrField } from up.ml

func main() {
    pbWriteStrField(w, 4, "sample")
}
```

### `func pbWriteFloatField(w: UpBinWriter, fieldNum: int, v: float) -> nil`

Append a Protobuf 32 bit float field (wire type 5) to an UpBinWriter.

Parameters:

- `w` (`UpBinWriter`): Target writer.
- `fieldNum` (`int`): Protobuf field number.
- `v` (`float`): Float value.

```up
import { pbWriteFloatField } from up.ml

func main() {
    pbWriteFloatField(w, 4, 0.5)
}
```

### `func onnxEncodeValueInfo(sp: GraphTensorSpec) -> Bytes`

Encode an ONNX ValueInfoProto (tensor name, dtype, and static/symbolic shape).

Parameters:

- `sp` (`GraphTensorSpec`): GraphTensorSpec to encode.

Returns: Serialized ValueInfoProto bytes.

```up
import { onnxEncodeValueInfo } from up.ml

func main() {
    out = onnxEncodeValueInfo(sp)
    print(out)
}
```

### `func onnxEncodeTensor(wt: GraphWeight) -> Bytes`

Encode an ONNX TensorProto (initializer weight tensor in standard IEEE 754 F32 raw_data).

Parameters:

- `wt` (`GraphWeight`): GraphWeight to encode.

Returns: Serialized TensorProto bytes.

```up
import { onnxEncodeTensor } from up.ml

func main() {
    out = onnxEncodeTensor(wt)
    print(out)
}
```

### `func onnxEncodeAttr(a: GraphAttr) -> Bytes`

Encode an ONNX AttributeProto (INT=2, FLOAT=1, STRING=3, INTS=7).

Parameters:

- `a` (`GraphAttr`): GraphAttr to encode.

Returns: Serialized AttributeProto bytes.

```up
import { onnxEncodeAttr } from up.ml

func main() {
    out = onnxEncodeAttr(a)
    print(out)
}
```

### `func onnxEncodeNode(nd: GraphNode) -> Bytes`

Encode a single ONNX NodeProto.

Parameters:

- `nd` (`GraphNode`): GraphNode to encode.

Returns: Serialized NodeProto bytes.

```up
import { onnxEncodeNode } from up.ml

func main() {
    out = onnxEncodeNode(nd)
    print(out)
}
```

### `func lowerNodeToStandardOnnx(nd: GraphNode) -> List<GraphNode>`

Lower up.ml native fused operators into standard ONNX Opset 18 operators for universal runtime compatibility.

Parameters:

- `nd` (`GraphNode`): Input GraphNode.

Returns: One or more standard ONNX-compatible GraphNodes.

```up
import { lowerNodeToStandardOnnx } from up.ml

func main() {
    out = lowerNodeToStandardOnnx(nd)
    print(out)
}
```

### `func exportToOnnxBytes(g: ModelGraph) -> Bytes`

Export a ModelGraph to standards-compliant ONNX Protobuf binary bytes (IR v9, Opset 18). Automatically lowers up.ml fused ops into standard ONNX operators.

Parameters:

- `g` (`ModelGraph`): Source ModelGraph.

Returns: Serialized .onnx ModelProto binary bytes.

```up
import { exportToOnnxBytes, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = exportToOnnxBytes(graph)
    print(out)
}
```

### `func pbSkipField(r: UpBinReader, wireType: int) -> nil`

Skip an unknown Protobuf field according to its wire type.

Parameters:

- `r` (`UpBinReader`): UpBinReader positioned immediately after the field tag.
- `wireType` (`int`): Protobuf wire type (0, 1, 2, 5).

```up
import { pbSkipField } from up.ml

func main() {
    pbSkipField(r, 4)
}
```

### `func onnxDecodeTensor(data: Bytes) -> GraphWeight`

Decode an ONNX TensorProto binary slice into a GraphWeight.

Parameters:

- `data` (`Bytes`): Serialized TensorProto bytes.

Returns: Decoded GraphWeight.

```up
import { onnxDecodeTensor } from up.ml

func main() {
    out = onnxDecodeTensor(rawBytes)
    print(out)
}
```

### `func onnxDecodeAttr(data: Bytes) -> GraphAttr`

Decode an ONNX AttributeProto binary slice into a GraphAttr.

Parameters:

- `data` (`Bytes`): Serialized AttributeProto bytes.

Returns: Decoded GraphAttr.

```up
import { onnxDecodeAttr } from up.ml

func main() {
    out = onnxDecodeAttr(rawBytes)
    print(out)
}
```

### `func onnxDecodeNode(data: Bytes) -> GraphNode`

Decode an ONNX NodeProto binary slice into a GraphNode.

Parameters:

- `data` (`Bytes`): Serialized NodeProto bytes.

Returns: Decoded GraphNode.

```up
import { onnxDecodeNode } from up.ml

func main() {
    out = onnxDecodeNode(rawBytes)
    print(out)
}
```

### `func onnxDecodeValueInfo(data: Bytes) -> GraphTensorSpec`

Decode an ONNX ValueInfoProto binary slice into a GraphTensorSpec.

Parameters:

- `data` (`Bytes`): Serialized ValueInfoProto bytes.

Returns: Decoded GraphTensorSpec.

```up
import { onnxDecodeValueInfo } from up.ml

func main() {
    out = onnxDecodeValueInfo(rawBytes)
    print(out)
}
```

### `func importFromOnnxBytes(data: Bytes) -> ModelGraph`

Import a standard ONNX ModelProto binary buffer into an up.ml ModelGraph.

Parameters:

- `data` (`Bytes`): Raw .onnx Protobuf bytes.

Returns: Parsed ModelGraph.

```up
import { importFromOnnxBytes } from up.ml

func main() {
    out = importFromOnnxBytes(rawBytes)
    print(out)
}
```

### `func saveOnnx(path: str, g: ModelGraph) -> int`

Save a ModelGraph as a standards-compliant .onnx file on disk.

Parameters:

- `path` (`str`): Destination .onnx file path.
- `g` (`ModelGraph`): ModelGraph to export.

Returns: Number of bytes written.

```up
import { saveOnnx, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = saveOnnx("/tmp/model.upgraph", graph)
    print(out)
}
```

### `func loadOnnx(path: str) -> ModelGraph`

Load a standard .onnx file from disk into a ModelGraph.

Parameters:

- `path` (`str`): Source .onnx file path.

Returns: Imported ModelGraph.

```up
import { loadOnnx } from up.ml

func main() {
    out = loadOnnx("/tmp/model.upgraph")
    print(out)
}
```

### `class GraphFormatComparison`

Comparative metrics across .upgraph (Lossless, FP16, INT8, INT4) vs standard ONNX Protobuf and Safetensors+JSON.

```up
import { GraphFormatComparison } from up.ml

func main() {
    obj = GraphFormatComparison()
    print(obj)
}
```

#### `GraphFormatComparison.init()`

Construct an empty GraphFormatComparison result.

### `func benchmarkGraphFormats(g: ModelGraph) -> GraphFormatComparison`

Benchmark .upgraph storage modes against ONNX Protobuf and Safetensors+JSON on a given ModelGraph.

Parameters:

- `g` (`ModelGraph`): ModelGraph to benchmark.

Returns: Populated GraphFormatComparison report.

```up
import { benchmarkGraphFormats, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = benchmarkGraphFormats(graph)
    print(out)
}
```

## ONNX OpSet 18 Interoperability Facade {#onnx}

Source: `src/onnx.up`. High-level ONNX OpSet 18 model exporters (MLP/LayerNorm, Conv2d, RoPE/Attention/Slice/Concat/Reshape/Transpose), operator catalog, and numerical equivalence verifier.

```up
import { Linear, LayerNorm, buildOnnxMlpNormGraph, exportToOnnxBytes, importFromOnnxBytes, onnxSupportedOps } from up.ml

func main() {
    fc1 = Linear(4, 8, true, 1)
    norm = LayerNorm(8)
    fc2 = Linear(8, 2, true, 2)
    graph = buildOnnxMlpNormGraph(fc1, norm, fc2, 2)
    raw = exportToOnnxBytes(graph)
    imported = importFromOnnxBytes(raw)
    print("ONNX ops:", len(onnxSupportedOps()), "protobuf bytes:", len(raw), "nodes:", len(imported.nodes))
}
```

### `func onnxSupportedOps() -> List<str>`

Return the list of standard ONNX OpSet 18 operators supported end-to-end by up.ml export, import, and GraphInferenceSession.

Returns: List of canonical ONNX operator names.

```up
import { onnxSupportedOps } from up.ml

func main() {
    out = onnxSupportedOps()
    print(out)
}
```

### `class OnnxEquivalenceReport`

Numerical equivalence report comparing eager up.ml Tensor output against exported-and-reimported ONNX execution.

Parameters:

- `passed` (`bool`): True when maxAbsDiff <= tol.
- `onnxBytes` (`int`): Serialized .onnx Protobuf byte size.
- `nodeCount` (`int`): Number of decoded ONNX GraphNodes.
- `maxAbsDiff` (`float`): Maximum absolute elementwise difference between eager and ONNX outputs.
- `cosineSim` (`float`): Cosine similarity between eager and ONNX outputs.

```up
import { OnnxEquivalenceReport } from up.ml

func main() {
    obj = OnnxEquivalenceReport(false, 4, 4, 0.5, 0.5)
    print(obj)
}
```

#### `OnnxEquivalenceReport.init(passed: bool, onnxBytes: int, nodeCount: int, maxAbsDiff: float, cosineSim: float)`

Construct an OnnxEquivalenceReport.

Parameters:

- `passed` (`bool`): True when maxAbsDiff <= tol.
- `onnxBytes` (`int`): Serialized .onnx Protobuf byte size.
- `nodeCount` (`int`): Number of decoded ONNX GraphNodes.
- `maxAbsDiff` (`float`): Maximum absolute elementwise difference between eager and ONNX outputs.
- `cosineSim` (`float`): Cosine similarity between eager and ONNX outputs.

### `func buildOnnxMlpNormGraph(fc1: Linear, norm: LayerNorm, fc2: Linear, batchSize: int = 1) -> ModelGraph`

Export an up.ml Linear + LayerNorm + Gelu + Linear + Softmax block into an ONNX OpSet 18 ModelGraph.

Parameters:

- `fc1` (`Linear`): First Linear layer.
- `norm` (`LayerNorm`): LayerNorm applied after fc1.
- `fc2` (`Linear`): Second Linear layer.
- `batchSize` (`int`): Batch size B for static shape metadata.

Returns: ModelGraph ready for exportToOnnxBytes or saveOnnx.

```up
import { Linear, LayerNorm, buildOnnxMlpNormGraph, exportToOnnxBytes } from up.ml

func main() {
    fc1 = Linear(4, 8, true, 1)
    norm = LayerNorm(8)
    fc2 = Linear(8, 3, true, 2)
    g = buildOnnxMlpNormGraph(fc1, norm, fc2, 2)
    onnxBytes = exportToOnnxBytes(g)
    print("Exported ONNX OpSet 18 bytes:", len(onnxBytes))
}
```

### `func buildOnnxConv2dGraph(conv: Conv2d, height: int, width: int) -> ModelGraph`

Export an up.ml Conv2d layer into an ONNX OpSet 18 ModelGraph.

Parameters:

- `conv` (`Conv2d`): Conv2d layer instance.
- `height` (`int`): Input spatial height H.
- `width` (`int`): Input spatial width W.

Returns: ModelGraph executing ONNX Conv.

```up
import { buildOnnxConv2dGraph } from up.ml

func main() {
    out = buildOnnxConv2dGraph(conv, 4, 4)
    print(out)
}
```

### `func buildOnnxTransformerOpsGraph(seqLen: int, headDim: int, causal: bool = true, theta: float = 10000.0) -> ModelGraph`

Export an ONNX ModelGraph combining RoPE, Attention, Slice, Concat, Transpose, and Reshape.

Parameters:

- `seqLen` (`int`): Sequence length T.
- `headDim` (`int`): Per-head dimension D (even integer).
- `causal` (`bool`): Enable causal lower-triangular masking when true.
- `theta` (`float`): RoPE frequency base (default 10000.0).

Returns: ModelGraph exercising RoPE, Attention, Slice, Concat, Transpose, and Reshape.

```up
import { buildOnnxTransformerOpsGraph } from up.ml

func main() {
    out = buildOnnxTransformerOpsGraph(4, 8, true, 10000.0)
    print(out)
}
```

### `func verifyOnnxEquivalence(g: ModelGraph, feedMap: Map<str, List<float>>, outputName: str, eagerExpected: List<float>, tol: float = 1e-4) -> OnnxEquivalenceReport`

Round-trip a ModelGraph through standards-compliant ONNX Protobuf bytes, execute via GraphInferenceSession, and verify numerical equivalence against eager reference values.

Parameters:

- `g` (`ModelGraph`): ModelGraph to serialize and re-import as ONNX.
- `feedMap` (`Map<str, List<float>>`): Named flat input buffers.
- `outputName` (`str`): Target output tensor name in g.
- `eagerExpected` (`List<float>`): Expected flat output vector computed by eager up.ml execution.
- `tol` (`float`): Maximum absolute tolerance (default 1e-4).

Returns: OnnxEquivalenceReport with pass/fail status, maxAbsDiff, and cosine similarity.

```up
import { verifyOnnxEquivalence, ModelGraph } from up.ml

func main() {
    graph = ModelGraph("demo", 18)
    out = verifyOnnxEquivalence(graph, {}, "demo", [0.1, 0.2, 0.3, 0.4], 1e-4)
    print(out)
}
```

## Production Checkpointing Manager {#checkpoint}

Source: `src/checkpoint.up`. Atomic safetensors+JSON checkpoint bundles (model weights, optimizer moments, LR, RNG seed), FNV-64a integrity checks, best-metric tracking, and keep-last-K rotation.

```up
import { CheckpointMeta, CheckpointBundle } from up.ml

func main() {
    meta = CheckpointMeta(10, 1, "val/loss", 0.12, 1e-3, 42)
    bundle = CheckpointBundle(meta)
    print("Checkpoint step:", bundle.meta.step, "loss:", bundle.meta.metricValue)
}
```

### `class CheckpointMeta`

Metadata header describing a saved training checkpoint.

Parameters:

- `step` (`int`): Global optimizer step count.
- `epoch` (`int`): Current training epoch index.
- `metricName` (`str`): Monitored validation or loss metric name.
- `metricValue` (`float`): Monitored metric scalar value.
- `learningRate` (`float`): Active learning rate at checkpoint time.
- `rngSeed` (`int`): Deterministic RNG seed for reproducible resume.

```up
import { CheckpointMeta } from up.ml

func main() {
    obj = CheckpointMeta(4, 10, "demo", 0.5, 0.5, 42)
    print(obj)
}
```

#### `CheckpointMeta.init(step: int, epoch: int, metricName: str, metricValue: float, learningRate: float, rngSeed: int)`

Construct a CheckpointMeta record.

Parameters:

- `step` (`int`): Global optimizer step count.
- `epoch` (`int`): Current training epoch index.
- `metricName` (`str`): Monitored validation or loss metric name.
- `metricValue` (`float`): Monitored metric scalar value.
- `learningRate` (`float`): Active learning rate at checkpoint time.
- `rngSeed` (`int`): Deterministic RNG seed for reproducible resume.

### `class CheckpointBundle`

Full training state bundle containing model parameters, optimizer states, and CheckpointMeta.

Parameters:

- `meta` (`CheckpointMeta`): CheckpointMeta header.

```up
import { CheckpointBundle, randn } from up.ml

func main() {
    x = randn([2, 4], 1)
    obj = CheckpointBundle(meta)
    obj.addModelTensor("demo", x)
}
```

#### `CheckpointBundle.init(meta: CheckpointMeta)`

Initialize an empty CheckpointBundle attached to metadata.

Parameters:

- `meta` (`CheckpointMeta`): CheckpointMeta header.

#### `CheckpointBundle.addModelTensor(name: str, t: Tensor) -> nil`

Register a model parameter tensor into the checkpoint bundle.

Parameters:

- `name` (`str`): Unique parameter key (for example, "fc1.weight").
- `t` (`Tensor`): Tensor containing current parameter values.

#### `CheckpointBundle.addOptimState(name: str, shape: List<int>, data: List<float>) -> nil`

Register an optimizer state buffer (for example, AdamW first/second moments).

Parameters:

- `name` (`str`): Unique state key (for example, "optim.m.fc1.weight").
- `shape` (`List<int>`): Buffer shape.
- `data` (`List<float>`): Flat float values.

#### `CheckpointBundle.restoreModelTensor(name: str, dst: Tensor) -> bool`

Restore a named model parameter tensor in place from this bundle, validating exact shape compatibility.

Parameters:

- `name` (`str`): Parameter key.
- `dst` (`Tensor`): Target Tensor whose data buffer will be overwritten.

Returns: True if restored, false if key was missing.

#### `CheckpointBundle.getOptimState(name: str) -> List<float>`

Retrieve a named optimizer state buffer from this bundle.

Parameters:

- `name` (`str`): Optimizer state key.

Returns: Stored List<float> buffer, or empty list if absent.

### `class CheckpointManager`

Production checkpoint manager with atomic safetensors+JSON persistence, integrity checks, best-metric tracking, and keep-last-K rotation.

Parameters:

- `dir` (`str`): Directory path where checkpoint folders/files are written.
- `keepLastK` (`int`): Maximum number of recent step checkpoints to retain (minimum 1).
- `lowerIsBetter` (`bool`): True when lower metric values are better (for example, loss).

```up
import { CheckpointManager } from up.ml

func main() {
    obj = CheckpointManager("/tmp/model.upgraph", 3, true)
    res = obj.weightsPathFor(4)
    print(res)
}
```

#### `CheckpointManager.init(dir: str, keepLastK: int = 3, lowerIsBetter: bool = true)`

Create a CheckpointManager rooted at a directory with rotation and best-metric policy.

Parameters:

- `dir` (`str`): Directory path where checkpoint folders/files are written.
- `keepLastK` (`int`): Maximum number of recent step checkpoints to retain (minimum 1).
- `lowerIsBetter` (`bool`): True when lower metric values are better (for example, loss).

#### `CheckpointManager.weightsPathFor(step: int) -> str`

Compute the weights file path for a given step.

Parameters:

- `step` (`int`): Step integer.

Returns: Path to the .safetensors weights archive.

#### `CheckpointManager.metaPathFor(step: int) -> str`

Compute the metadata manifest file path for a given step.

Parameters:

- `step` (`int`): Step integer.

Returns: Path to the .json manifest file.

#### `CheckpointManager.save(bundle: CheckpointBundle) -> int`

Atomically persist a CheckpointBundle to disk with FNV-64a integrity checksum, updating best pointer and pruning old checkpoints.

Parameters:

- `bundle` (`CheckpointBundle`): Complete CheckpointBundle containing model and optimizer state.

Returns: Total bytes written for the weights archive.

#### `CheckpointManager.pruneOld() -> nil`

Prune older checkpoints beyond keepLastK while always preserving the current best checkpoint.

#### `CheckpointManager.verify(metaPath: str) -> bool`

Verify the FNV-64a integrity checksum of a saved checkpoint manifest and its safetensors weights file.

Parameters:

- `metaPath` (`str`): Path to a checkpoint JSON manifest (for example, latest.json or best.json).

Returns: True when the manifest and weights bytes match their recorded checksum.

#### `CheckpointManager.loadFromManifest(metaPath: str) -> CheckpointBundle`

Load and integrity-verify a CheckpointBundle from a manifest JSON path.

Parameters:

- `metaPath` (`str`): Path to checkpoint JSON manifest.

Returns: Restored CheckpointBundle with model and optimizer state.

#### `CheckpointManager.loadLatest() -> CheckpointBundle`

Load the most recently saved checkpoint in this manager's directory.

Returns: Restored latest CheckpointBundle.

#### `CheckpointManager.loadBest() -> CheckpointBundle`

Load the highest-scoring (best metric) checkpoint in this manager's directory.

Returns: Restored best CheckpointBundle.

#### `CheckpointManager.loadLatestOrFallback() -> CheckpointBundle`

Load the latest integrity-verified checkpoint, falling back to best.json or older retained step snapshots if latest.json or its weights are corrupted.

Returns: Restored verified CheckpointBundle.

## Experiment Tracking & Remote Telemetry {#tracking}

Source: `src/tracking.up`. Structured local JSONL and remote HTTP Webhook / MLflow / W&B-compatible metric, hyperparameter, and system telemetry tracking with offline queue fallback.

```up
import { TrackerConfig, ExperimentTracker } from up.ml

func main() {
    cfg = TrackerConfig("demo-proj", "run-001", "/tmp/upml-ref-runs")
    tracker = ExperimentTracker(cfg)
    tracker.logParam("lr", "0.001")
    tracker.logMetric(10, "loss", 0.24)
    print("Logged metrics for run-001")
}
```

### `enum TrackerSinkKind`

Remote or local telemetry backend target for ExperimentTracker.

```up
import { TrackerSinkKind } from up.ml

func main() {
    mode = TrackerSinkKind.LocalJsonl # also: TrackerSinkKind.HttpWebhook, TrackerSinkKind.MlflowRest
    print("selected:", mode)
}
```

Variants: `LocalJsonl`, `HttpWebhook`, `MlflowRest`, `WandbCompatible`

### `class MetricPoint`

Single timestamped scalar metric observation recorded during a training run.

Parameters:

- `step` (`int`): Optimizer or epoch step index.
- `name` (`str`): Metric key (for example, "train/loss" or "val/accuracy").
- `value` (`float`): Observed scalar value.

```up
import { MetricPoint } from up.ml

func main() {
    obj = MetricPoint(4, "demo", 0.5)
    print(obj)
}
```

#### `MetricPoint.init(step: int, name: str, value: float)`

Construct a MetricPoint for a named metric at a given step.

Parameters:

- `step` (`int`): Optimizer or epoch step index.
- `name` (`str`): Metric key (for example, "train/loss" or "val/accuracy").
- `value` (`float`): Observed scalar value.

### `class TrackerConfig`

Configuration for an ExperimentTracker instance including local log directory and optional remote endpoint.

Parameters:

- `project` (`str`): Project or experiment group name.
- `runName` (`str`): Unique human-readable run name.
- `logDir` (`str`): Local directory for run manifests and NDJSON telemetry.

```up
import { TrackerConfig } from up.ml

func main() {
    obj = TrackerConfig("sample", "demo", "/tmp/model.upgraph")
    res = obj.withRemote(kind, "sample", "")
    print(res)
}
```

#### `TrackerConfig.init(project: str, runName: str, logDir: str)`

Construct a TrackerConfig defaulting to local JSONL logging with optional remote sync.

Parameters:

- `project` (`str`): Project or experiment group name.
- `runName` (`str`): Unique human-readable run name.
- `logDir` (`str`): Local directory for run manifests and NDJSON telemetry.

#### `TrackerConfig.withRemote(kind: TrackerSinkKind, endpoint: str, apiToken: str = "") -> TrackerConfig`

Configure a remote HTTP webhook, MLflow REST, or W&B-compatible endpoint with optional bearer token.

Parameters:

- `kind` (`TrackerSinkKind`): Remote sink protocol variant.
- `endpoint` (`str`): Full HTTP/HTTPS endpoint URL.
- `apiToken` (`str`): Optional API bearer token.

Returns: Self for fluent chaining.

### `class ExperimentRunSummary`

Compact summary of a completed or in-progress experiment run for multi-run comparison.

Parameters:

- `runId` (`str`): Unique run identifier.
- `project` (`str`): Project name.
- `runName` (`str`): Run display name.

```up
import { ExperimentRunSummary } from up.ml

func main() {
    obj = ExperimentRunSummary("demo", "sample", "demo")
    print(obj)
}
```

#### `ExperimentRunSummary.init(runId: str, project: str, runName: str)`

Construct an ExperimentRunSummary.

Parameters:

- `runId` (`str`): Unique run identifier.
- `project` (`str`): Project name.
- `runName` (`str`): Run display name.

### `class ExperimentTracker`

Full-featured experiment tracker supporting local JSONL, batched remote HTTP/MLflow/W&B delivery, and offline fallback queues.

Parameters:

- `config` (`TrackerConfig`): TrackerConfig specifying project, run name, log directory, and optional remote sink.

```up
import { ExperimentTracker } from up.ml

func main() {
    obj = ExperimentTracker(config)
    obj.logParam("sample", "sample")
}
```

#### `ExperimentTracker.init(config: TrackerConfig)`

Create and start a new ExperimentTracker run, preparing its local log directory.

Parameters:

- `config` (`TrackerConfig`): TrackerConfig specifying project, run name, log directory, and optional remote sink.

#### `ExperimentTracker.logParam(key: str, val: str) -> nil`

Record a hyperparameter key-value pair for this run.

Parameters:

- `key` (`str`): Hyperparameter name (for example, "lr" or "batch_size").
- `val` (`str`): Stringified hyperparameter value.

#### `ExperimentTracker.logTag(key: str, val: str) -> nil`

Attach a metadata tag to this run (for example, "arch": "llama-3").

Parameters:

- `key` (`str`): Tag key.
- `val` (`str`): Tag value.

#### `ExperimentTracker.logMetric(step: int, name: str, value: float) -> nil`

Log a single scalar metric at a given step and auto-flush when batchSize is reached.

Parameters:

- `step` (`int`): Global training step.
- `name` (`str`): Metric name.
- `value` (`float`): Scalar float observation.

#### `ExperimentTracker.logMetrics(step: int, metrics: Map<str, float>) -> nil`

Log a batch of named metrics recorded at the same training step.

Parameters:

- `step` (`int`): Global training step.
- `metrics` (`Map<str, float>`): Map of metric name to float value.

#### `ExperimentTracker.logSystemTelemetry(step: int, stepMs: float, throughput: float, rssMb: float) -> nil`

Log system performance telemetry (step latency, throughput samples/sec, and peak RSS MB).

Parameters:

- `step` (`int`): Global step.
- `stepMs` (`float`): Step duration in milliseconds.
- `throughput` (`float`): Samples or tokens processed per second.
- `rssMb` (`float`): Process resident memory in megabytes.

#### `ExperimentTracker.logArtifactRef(refPath: str) -> nil`

Register an external artifact path or URI (checkpoint, .upgraph, .onnx, or HTML report) with this run.

Parameters:

- `refPath` (`str`): Artifact path or URI.

#### `ExperimentTracker.buildRemotePayload() -> str`

Format the pending telemetry batch as a protocol-specific JSON payload for HTTP/MLflow/W&B delivery.

Returns: Serialized JSON batch string.

#### `ExperimentTracker.flush() -> int`

Flush pending events to the local NDJSON log and attempt remote HTTP delivery when a remoteEndpoint is set. Falls back cleanly to a local offline replay queue if the remote endpoint is unreachable.

Returns: Number of events flushed.

#### `ExperimentTracker.metricSeries(name: str) -> List<float>`

Retrieve the chronological list of float values for a named metric.

Parameters:

- `name` (`str`): Metric key.

Returns: Ordered List<float> of recorded values.

#### `ExperimentTracker.metricSteps(name: str) -> List<int>`

Retrieve the chronological step indices for a named metric.

Parameters:

- `name` (`str`): Metric key.

Returns: Ordered List<int> of step numbers.

#### `ExperimentTracker.summarize() -> ExperimentRunSummary`

Build an ExperimentRunSummary capturing final and best (minimum) values per metric.

Returns: Populated ExperimentRunSummary.

#### `ExperimentTracker.exportCsv(path: str) -> int`

Export all recorded metrics to a flat CSV file (step,metric,value,timestamp_ms).

Parameters:

- `path` (`str`): Destination CSV file path.

Returns: Number of bytes written.

#### `ExperimentTracker.finish(finalStatus: str = "completed") -> ExperimentRunSummary`

Finalize the run, flush remaining buffered telemetry, and write a summary JSON manifest.

Parameters:

- `finalStatus` (`str`): Final status string ("completed", "failed", or "cancelled").

Returns: Final ExperimentRunSummary.

### `func selectBestRun(runs: List<ExperimentRunSummary>, metricName: str, lowerIsBetter: bool = true) -> str`

Compare multiple ExperimentRunSummary records on a target metric and return the winning runId.

Parameters:

- `runs` (`List<ExperimentRunSummary>`): List of ExperimentRunSummary objects.
- `metricName` (`str`): Metric key to rank by.
- `lowerIsBetter` (`bool`): True when lower values win (for example, loss).

Returns: Winning runId, or empty string if no run recorded the metric.

```up
import { selectBestRun } from up.ml

func main() {
    out = selectBestRun([], "demo", true)
    print(out)
}
```

## Model Artifacts & Web Training Reports {#artifacts}

Source: `src/artifacts.up`. Versioned ModelArtifact registry, ModelCard provenance, FNV-64a file manifests, and self-contained interactive HTML5 monochrome training report dashboards.

```up
import { ModelCard, ModelArtifact } from up.ml

func main() {
    card = ModelCard("mnist-cnn", "1.0.0", "INT8 3-layer CNN", "MNIST-60k")
    art = ModelArtifact("art-001", card)
    print("Artifact:", art.artifactId, card.modelName, card.version)
}
```

### `class ArtifactFileRef`

Reference to a single serialized file belonging to a ModelArtifact (weights, graph, ONNX, or report).

Parameters:

- `role` (`str`): Logical artifact role (for example, "graph", "onnx", "checkpoint", "report").
- `path` (`str`): Filesystem path.
- `format` (`str`): File format tag (for example, "upgraph", "onnx", "safetensors", "html").
- `sizeBytes` (`int`): File size in bytes.
- `checksum` (`int`): FNV-64a integrity checksum.

```up
import { ArtifactFileRef } from up.ml

func main() {
    obj = ArtifactFileRef("sample", "/tmp/model.upgraph", "sample", 4, 3)
    print(obj)
}
```

#### `ArtifactFileRef.init(role: str, path: str, format: str, sizeBytes: int, checksum: int)`

Construct an ArtifactFileRef by recording role, path, format, byte size, and FNV-64a digest.

Parameters:

- `role` (`str`): Logical artifact role (for example, "graph", "onnx", "checkpoint", "report").
- `path` (`str`): Filesystem path.
- `format` (`str`): File format tag (for example, "upgraph", "onnx", "safetensors", "html").
- `sizeBytes` (`int`): File size in bytes.
- `checksum` (`int`): FNV-64a integrity checksum.

### `class ModelCard`

Structured Model Card metadata describing architecture, dataset, license, and hardware provenance.

Parameters:

- `modelName` (`str`): Model display name.
- `version` (`str`): Semantic version tag (for example, "v1.0.0").
- `architecture` (`str`): Architecture summary (for example, "2 Layer SiLU MLP" or "Llama-3 4L").
- `dataset` (`str`): Dataset description.

```up
import { ModelCard } from up.ml

func main() {
    obj = ModelCard("demo", "sample", "sample", "sample")
    print(obj)
}
```

#### `ModelCard.init(modelName: str, version: str, architecture: str, dataset: str)`

Construct a ModelCard with core model identity fields.

Parameters:

- `modelName` (`str`): Model display name.
- `version` (`str`): Semantic version tag (for example, "v1.0.0").
- `architecture` (`str`): Architecture summary (for example, "2 Layer SiLU MLP" or "Llama-3 4L").
- `dataset` (`str`): Dataset description.

### `class ModelArtifact`

Complete versioned model artifact bundling ModelCard, hyperparameters, evaluation metrics, training curves, and file manifests.

Parameters:

- `artifactId` (`str`): Unique artifact identifier.
- `card` (`ModelCard`): ModelCard metadata.

```up
import { ModelArtifact } from up.ml

func main() {
    obj = ModelArtifact("demo", card)
    obj.attachFile("sample", "/tmp/model.upgraph", "sample")
}
```

#### `ModelArtifact.init(artifactId: str, card: ModelCard)`

Construct a ModelArtifact around a ModelCard.

Parameters:

- `artifactId` (`str`): Unique artifact identifier.
- `card` (`ModelCard`): ModelCard metadata.

#### `ModelArtifact.attachFile(role: str, path: str, format: str) -> nil`

Attach an existing file on disk to this artifact and automatically compute its byte size and FNV-64a digest.

Parameters:

- `role` (`str`): Logical role (for example, "graph", "onnx", "checkpoint").
- `path` (`str`): Path to an existing file on disk.
- `format` (`str`): File format tag.

#### `ModelArtifact.populateFromTracker(tracker: ExperimentTracker, trainKey: str = "train/loss", valKey: str = "val/loss") -> nil`

Populate hyperparameters and training/validation curves directly from an ExperimentTracker run.

Parameters:

- `tracker` (`ExperimentTracker`): Completed or active ExperimentTracker.
- `trainKey` (`str`): Metric key for the primary training curve (default "train/loss").
- `valKey` (`str`): Metric key for the validation curve (default "val/loss").

#### `ModelArtifact.attachGraphSummary(g: ModelGraph) -> nil`

Attach topology statistics from a ModelGraph into this artifact.

Parameters:

- `g` (`ModelGraph`): ModelGraph instance.

#### `ModelArtifact.toJson() -> str`

Serialize this ModelArtifact into a portable JSON manifest string.

Returns: JSON string representation.

### `func htmlEscape(s: str) -> str`

Escape HTML special characters for safe interpolation in generated web training reports.

Parameters:

- `s` (`str`): Raw text string.

Returns: HTML-escaped string.

```up
import { htmlEscape } from up.ml

func main() {
    out = htmlEscape("sample")
    print(out)
}
```

### `func fmtReportFloat(v: float) -> str`

Format a float compactly to 4 decimal places for web report cards and tooltips.

Parameters:

- `v` (`float`): Floating-point number.

Returns: Formatted decimal string.

```up
import { fmtReportFloat } from up.ml

func main() {
    out = fmtReportFloat(0.5)
    print(out)
}
```

### `func buildSvgPolylinePoints(vals: List<float>, minV: float, maxV: float, x0: float, y0: float, w: float, h: float) -> str`

Build an inline polyline points attribute for an SVG chart inside the HTML training report.

Parameters:

- `vals` (`List<float>`): Metric series.
- `minV` (`float`): Minimum Y value.
- `maxV` (`float`): Maximum Y value.
- `x0` (`float`): Left plot offset.
- `y0` (`float`): Top plot offset.
- `w` (`float`): Plot width.
- `h` (`float`): Plot height.

Returns: SVG polyline points string.

```up
import { buildSvgPolylinePoints } from up.ml

func main() {
    out = buildSvgPolylinePoints([0.1, 0.2, 0.3, 0.4], 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func generateTrainingReportHtml(art: ModelArtifact) -> str`

Generate a self-contained, interactive single-file HTML web training report for a ModelArtifact. Features monochrome light/dark theme toggle, interactive metric tabs, animated SVG curves, model card, and file digests.

Parameters:

- `art` (`ModelArtifact`): Populated ModelArtifact.

Returns: Complete standalone HTML5 document string.

```up
import { generateTrainingReportHtml } from up.ml

func main() {
    out = generateTrainingReportHtml(art)
    print(out)
}
```

## Web Demos: Classical ML Kernels {#web-demos-classical}

Source: `src/web_demos_classical.up`. Browser & native isomorphic classical ML live demo kernels (LinearRegression, LogisticRegression, KMeans, PCA, KNN).

```up
import { mlDemoLinearRegression, mlDemoKMeans } from up.ml

func main() {
    lr = mlDemoLinearRegression(2.5, 0.15, 40)
    km = mlDemoKMeans(3, 12, 0.5, 0.5)
    print("LR pred:", lr[0], "KMeans inertia:", km[0])
}
```

### `func mlDemoLinearRegression(queryX: float, l2Reg: float, epochs: int) -> List<float>`

Fit and run live inference with up.ml LinearRegression on a 1D dataset.

Parameters:

- `queryX` (`float`): Query x coordinate to predict.
- `l2Reg` (`float`): L2 Ridge regularization strength.
- `epochs` (`int`): Number of gradient descent epochs.

Returns: List containing [predQuery, weight0, bias, r2Score, y0..y5].

```up
import { mlDemoLinearRegression } from up.ml

func main() {
    out = mlDemoLinearRegression(0.5, 0.5, 10)
    print(out)
}
```

### `func mlDemoLinearRegressionCustom(xsFlat: List<float>, ys: List<float>, queryX: float, l2Reg: float, epochs: int) -> List<float>`

Fit up.ml LinearRegression on custom user-supplied 1D (x, y) points and predict queryX.

Parameters:

- `xsFlat` (`List<float>`): Flat list of 1D x coordinates.
- `ys` (`List<float>`): Corresponding target y values.
- `queryX` (`float`): Query x coordinate to predict.
- `l2Reg` (`float`): L2 Ridge penalty.
- `epochs` (`int`): Number of gradient descent epochs.

Returns: List containing [predQuery, slope, bias, r2Score].

```up
import { mlDemoLinearRegressionCustom } from up.ml

func main() {
    out = mlDemoLinearRegressionCustom([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 0.5, 0.5, 10)
    print(out)
}
```

### `func mlDemoLogisticRegression(qx: float, qy: float, epochs: int) -> List<float>`

Fit and run live 2D classification with up.ml LogisticRegression.

Parameters:

- `qx` (`float`): Query x coordinate in [-2, 2].
- `qy` (`float`): Query y coordinate in [-2, 2].
- `epochs` (`int`): Number of gradient descent epochs.

Returns: List containing [probaQuery, predClass, accuracy, w0, w1, bias, ...36 grid probabilities].

```up
import { mlDemoLogisticRegression } from up.ml

func main() {
    out = mlDemoLogisticRegression(0.5, 0.5, 10)
    print(out)
}
```

### `func mlDemoLogisticRegressionCustom(xsFlat: List<float>, ys: List<int>, qx: float, qy: float, epochs: int) -> List<float>`

Fit up.ml LogisticRegression on custom user-supplied 2D points and evaluate a live 6x6 probability boundary.

Parameters:

- `xsFlat` (`List<float>`): Flat interleaved [x0, y0, x1, y1, ...] coordinates.
- `ys` (`List<int>`): Binary class labels (0 or 1) for each point.
- `qx` (`float`): Query x coordinate.
- `qy` (`float`): Query y coordinate.
- `epochs` (`int`): Gradient descent epochs.

Returns: List containing [qProb, qCls, accuracy, w0, w1, bias, ...36 grid probabilities].

```up
import { mlDemoLogisticRegressionCustom } from up.ml

func main() {
    out = mlDemoLogisticRegressionCustom([0.1, 0.2, 0.3, 0.4], [1, 2, 3, 4], 0.5, 0.5, 10)
    print(out)
}
```

### `func mlDemoKMeans(k: int, maxIter: int, qx: float, qy: float) -> List<float>`

Fit up.ml KMeans clustering and classify a query point against learned centroids.

Parameters:

- `k` (`int`): Number of clusters (clamped to [2, 4]).
- `maxIter` (`int`): Maximum Lloyd iterations.
- `qx` (`float`): Query x coordinate.
- `qy` (`float`): Query y coordinate.

Returns: List containing [queryCluster, k, ...2*k centroid coords, ...12 sample cluster labels].

```up
import { mlDemoKMeans } from up.ml

func main() {
    out = mlDemoKMeans(3, 4, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoKMeansCustom(ptsFlat: List<float>, k: int, maxIter: int, qx: float, qy: float) -> List<float>`

Fit up.ml KMeans clustering on custom user-supplied 2D points and classify a live query point.

Parameters:

- `ptsFlat` (`List<float>`): Flat interleaved [x0, y0, x1, y1, ...] point coordinates.
- `k` (`int`): Number of clusters (clamped to [2, 4]).
- `maxIter` (`int`): Maximum Lloyd iterations.
- `qx` (`float`): Query x coordinate.
- `qy` (`float`): Query y coordinate.

Returns: List containing [queryCluster, k, ...2*k centroid coords, ...n sample labels].

```up
import { mlDemoKMeansCustom } from up.ml

func main() {
    out = mlDemoKMeansCustom([0.1, 0.2, 0.3, 0.4], 3, 4, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoPca(q0: float, q1: float, q2: float, q3: float) -> List<float>`

Fit up.ml PCA to reduce 4D feature vectors to 2D and project a live query vector.

Parameters:

- `q0` (`float`): Query feature 0.
- `q1` (`float`): Query feature 1.
- `q2` (`float`): Query feature 2.
- `q3` (`float`): Query feature 3.

Returns: List containing [projQ0, projQ1, ...16 projected 2D coordinates for 8 samples].

```up
import { mlDemoPca } from up.ml

func main() {
    out = mlDemoPca(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoKnn(k: int, qx: float, qy: float) -> List<float>`

Fit up.ml KnnClassifier on a 3-class 2D dataset and classify a live query point.

Parameters:

- `k` (`int`): Number of nearest neighbors (clamped to [1, 7]).
- `qx` (`float`): Query x coordinate.
- `qy` (`float`): Query y coordinate.

Returns: List containing [predClass, k, dClass0, dClass1, dClass2].

```up
import { mlDemoKnn } from up.ml

func main() {
    out = mlDemoKnn(3, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoKnnDetailed(k: int, qx: float, qy: float) -> List<float>`

Run up.ml KnnClassifier and return per-sample distances for interactive k-NN neighborhood visualization.

Parameters:

- `k` (`int`): Number of nearest neighbors (clamped to [1, 7]).
- `qx` (`float`): Query x coordinate.
- `qy` (`float`): Query y coordinate.

Returns: List containing [predClass, k, dClass0, dClass1, dClass2, ...9 distances to each training sample].

```up
import { mlDemoKnnDetailed } from up.ml

func main() {
    out = mlDemoKnnDetailed(3, 0.5, 0.5)
    print(out)
}
```

## Web Demos: Neural Network Kernels {#web-demos-nn}

Source: `src/web_demos_nn.up`. Browser & native isomorphic MLP, Sequential, SimpleCnn, and RNN/LSTM/GRU live demo kernels.

```up
import { mlDemoMlpXor, mlDemoSimpleCnn, mlDemoCnnPreset } from up.ml

func main() {
    xorRes = mlDemoMlpXor(30, 0.08, -0.8, 0.8)
    cnnRes = mlDemoSimpleCnn(mlDemoCnnPreset(2))
    print("XOR prob:", xorRes[0], "CNN class:", cnnRes[0])
}
```

### `func mlDemoMlpXor(epochs: int, lr: float, qx0: float, qx1: float) -> List<float>`

Train a real up.ml AutogradEngine 2-layer MLP on XOR and run separated eng.inference on a query point and 6x6 grid.

Parameters:

- `epochs` (`int`): Number of AdamW training epochs (clamped to [5, 120]).
- `lr` (`float`): Learning rate.
- `qx0` (`float`): Query x0 coordinate in [-1, 1].
- `qx1` (`float`): Query x1 coordinate in [-1, 1].

Returns: List containing [queryProb, finalLoss, accuracy, corner00, corner01, corner10, corner11, ...36 grid probs, ...lossCurve(10)].

```up
import { mlDemoMlpXor } from up.ml

func main() {
    out = mlDemoMlpXor(10, 0.001, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoMlpSine(epochs: int, lr: float, qx: float) -> List<float>`

Train a real up.ml AutogradEngine MLP on y = sin(pi * x) and evaluate in separated inference mode.

Parameters:

- `epochs` (`int`): Number of AdamW training epochs (clamped to [5, 120]).
- `lr` (`float`): Learning rate.
- `qx` (`float`): Query x in [-1, 1].

Returns: List containing [queryPred, trueSin, finalLoss, ...17 predicted curve values, ...10 loss curve samples].

```up
import { mlDemoMlpSine } from up.ml

func main() {
    out = mlDemoMlpSine(10, 0.001, 0.5)
    print(out)
}
```

### `func mlDemoSequentialInfer(x0: float, x1: float, x2: float, x3: float) -> List<float>`

Run separated Module.infer() vs train() on a Sequential(Linear + BatchNorm1d + Dropout + Linear) model.

Parameters:

- `x0` (`float`): Input feature 0.
- `x1` (`float`): Input feature 1.
- `x2` (`float`): Input feature 2.
- `x3` (`float`): Input feature 3.

Returns: List containing [infer0, infer1, infer2, train0, train1, train2, maxDiffEvalVsInfer].

```up
import { mlDemoSequentialInfer } from up.ml

func main() {
    out = mlDemoSequentialInfer(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoSequentialInferLive(x0: float, x1: float, x2: float, x3: float, dropoutRate: float, seed: int) -> List<float>`

Run Sequential(Linear + BatchNorm1d + Dropout + Linear) with interactive dropout rate and RNG seed to contrast stochastic train() vs deterministic infer().

Parameters:

- `x0` (`float`): Input feature 0.
- `x1` (`float`): Input feature 1.
- `x2` (`float`): Input feature 2.
- `x3` (`float`): Input feature 3.
- `dropoutRate` (`float`): Dropout probability in [0.0, 0.75].
- `seed` (`int`): Dropout RNG seed.

Returns: List containing [infer0..2, train0..2, maxDiffEvalVsInfer].

```up
import { mlDemoSequentialInferLive } from up.ml

func main() {
    out = mlDemoSequentialInferLive(0.5, 0.5, 0.5, 0.5, 0.1, 42)
    print(out)
}
```

### `func mlDemoCnnPreset(patternIdx: int) -> List<float>`

Generate a canonical 8x8 binary pixel pattern for the SimpleCnn vision demo (0=Horizontal, 1=Vertical, 2=Cross, 3=Ring).

Parameters:

- `patternIdx` (`int`): Pattern index in [0, 3].

Returns: Flat 64-element float list representing the 8x8 image.

```up
import { mlDemoCnnPreset } from up.ml

func main() {
    out = mlDemoCnnPreset(4)
    print(out)
}
```

### `func mlDemoSimpleCnn(pixels: List<float>) -> List<float>`

Train a real up.ml SimpleCnn (Conv2d + ReLU + MaxPool2d + Linear) on 4 geometric 8x8 patterns and classify an arbitrary 8x8 image.

Parameters:

- `pixels` (`List<float>`): Flat 64-element 8x8 grayscale image in [0, 1].

Returns: List containing [predClass, prob0, prob1, prob2, prob3, logit0, logit1, logit2, logit3].

```up
import { mlDemoSimpleCnn } from up.ml

func main() {
    out = mlDemoSimpleCnn([0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func mlDemoSequenceModels(s0: float, s1: float, s2: float, s3: float) -> List<float>`

Run live sequence inference across up.ml RnnLayer, LstmLayer, and GruLayer on a 4-step input waveform.

Parameters:

- `s0` (`float`): Step 0 scalar input.
- `s1` (`float`): Step 1 scalar input.
- `s2` (`float`): Step 2 scalar input.
- `s3` (`float`): Step 3 scalar input.

Returns: List containing [rnnMean, rnnH0, rnnH1, lstmMean, lstmH0, lstmH1, gruMean, gruH0, gruH1].

```up
import { mlDemoSequenceModels } from up.ml

func main() {
    out = mlDemoSequenceModels(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoSequenceModelsTraj(s0: float, s1: float, s2: float, s3: float) -> List<float>`

Run RnnLayer, LstmLayer, and GruLayer across prefix steps t=1..4 and return per-step mean hidden trajectories plus final hidden units.

Parameters:

- `s0` (`float`): Step 0 scalar input.
- `s1` (`float`): Step 1 scalar input.
- `s2` (`float`): Step 2 scalar input.
- `s3` (`float`): Step 3 scalar input.

Returns: List containing [rnnMean0..3, lstmMean0..3, gruMean0..3, rnnH0, rnnH1, lstmH0, lstmH1, gruH0, gruH1].

```up
import { mlDemoSequenceModelsTraj } from up.ml

func main() {
    out = mlDemoSequenceModelsTraj(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

## Web Demos: LLM, PEFT, RL & Graph Kernels {#web-demos-llm}

Source: `src/web_demos_llm.up`. Browser & native isomorphic Transformer, Llama/Qwen/Gemma, PEFT, RL, Quant Serving, and .upgraph live demo kernels.

```up
import { mlDemoLlmGenerate, mlDemoPeftAdaptersLive } from up.ml

func main() {
    llm = mlDemoLlmGenerate(0, [1, 4, 9], 4, 0.7, 8, 0.9, 42)
    peft = mlDemoPeftAdaptersLive(4, 8.0, 10, 1.0, 0.5)
    print("LLM outputs:", len(llm), "PEFT metrics:", len(peft))
}
```

### `func mlDemoTransformerAttention(seqLen: int, causalInt: int, inputScale: float) -> List<float>`

Run live MultiheadAttention (Flash Attention), RoPE, SwiGLU, and TransformerBlock inference with attention weight heatmap.

Parameters:

- `seqLen` (`int`): Sequence length (clamped to [2, 6]).
- `causalInt` (`int`): Non-zero to enable causal masking.
- `inputScale` (`float`): Input signal scale.

Returns: List containing [seqLen, mhaL2, tbL2, swigluL2, flashVsManualDiff, ...seqLen*seqLen head-0 attention weights].

```up
import { mlDemoTransformerAttention } from up.ml

func main() {
    out = mlDemoTransformerAttention(4, 8, 1.0)
    print(out)
}
```

### `func mlDemoLlmGenerate(familyIdx: int, promptTokens: List<int>, maxNew: int, temperature: float, topK: int, topP: float, seed: int) -> List<float>`

Run real up.ml LlmModel KV-cache inference & token sampling for Llama 3 (0), Qwen 3 (1), or Gemma 3 (2).

Parameters:

- `familyIdx` (`int`): Architecture index: 0=Llama 3, 1=Qwen 3 (QK-Norm), 2=Gemma 3 (GeGLU + Post-Norms).
- `promptTokens` (`List<int>`): Input token IDs in [0, 31].
- `maxNew` (`int`): Number of new tokens to decode (clamped to [1, 10]).
- `temperature` (`float`): Sampling temperature.
- `topK` (`int`): Top-K cutoff.
- `topP` (`float`): Nucleus Top-P cutoff.
- `seed` (`int`): Deterministic RNG seed.

Returns: List containing [numGenerated, ...generatedTokens, ...top8 (tokenId, prob, logit) triples].

```up
import { mlDemoLlmGenerate } from up.ml

func main() {
    out = mlDemoLlmGenerate(4, [0, 1], 4, 0.8, 3, 0.5, 42)
    print(out)
}
```

### `func mlDemoPeftAdapters(rank: int, alpha: float, x0: float, x1: float, x2: float, x3: float) -> List<float>`

Run live PEFT adapter inference comparing Base Linear, LoRALinear, DoRALinear, QLoRALinear, RewardModelHead, and DPO loss.

Parameters:

- `rank` (`int`): Adapter rank (clamped to [1, 8]).
- `alpha` (`float`): LoRA scaling alpha.
- `x0` (`float`): Input feature 0.
- `x1` (`float`): Input feature 1.
- `x2` (`float`): Input feature 2.
- `x3` (`float`): Input feature 3.

Returns: List containing [baseOut0, loraOut0, doraOut0, qloraOut0, rewardScore, dpoLoss, trainablePct].

```up
import { mlDemoPeftAdapters } from up.ml

func main() {
    out = mlDemoPeftAdapters(4, 1.0, 0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoPeftAdaptersLive(rank: int, alpha: float, steps: int, targetVal: float, x0: float) -> List<float>`

Train LoRALinear, DoRALinear, and QLoRALinear live for a user-selected number of AdamW steps toward targetVal and compare convergence.

Parameters:

- `rank` (`int`): Adapter bottleneck rank (clamped to [1, 8]).
- `alpha` (`float`): LoRA scaling alpha.
- `steps` (`int`): Number of AdamW fine-tuning steps (clamped to [0, 20]).
- `targetVal` (`float`): Target output scalar for adaptation.
- `x0` (`float`): Input feature 0.

Returns: List containing [baseOut0, loraOut0, doraOut0, qloraOut0, loraLoss, doraLoss, qloraLoss, rewardScore, dpoLoss, trainablePct, qloraCompression].

```up
import { mlDemoPeftAdaptersLive } from up.ml

func main() {
    out = mlDemoPeftAdaptersLive(4, 1.0, 4, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoRlGridWorld(algoIdx: int, episodes: int) -> List<float>`

Train QLearningAgent (0) or SarsaAgent (1) on GridWorldEnv(4x4) and return learned policy, value map, and greedy rollout.

Parameters:

- `algoIdx` (`int`): 0 for Q-Learning, 1 for SARSA.
- `episodes` (`int`): Number of training episodes (clamped to [10, 200]).

Returns: List containing [algoIdx, rolloutSteps, reachedGoal, ...16 greedy actions, ...16 max-Q values].

```up
import { mlDemoRlGridWorld } from up.ml

func main() {
    out = mlDemoRlGridWorld(4, 4)
    print(out)
}
```

### `func mlDemoRlControl(envIdx: int, steps: int) -> List<float>`

Run live RL rollout across CartPoleEnv + DQN/PPO (0), ContinuousPendulumEnv + SAC (1), or BanditEnv (2).

Parameters:

- `envIdx` (`int`): Environment selector: 0=CartPole(DQN+PPO), 1=Pendulum(SAC), 2=Multi-Armed Bandit.
- `steps` (`int`): Rollout steps (clamped to [5, 30]).

Returns: List containing [envIdx, totalReward, nSteps, ...step trajectory metric values].

```up
import { mlDemoRlControl } from up.ml

func main() {
    out = mlDemoRlControl(4, 4)
    print(out)
}
```

### `func mlDemoQuantServing(x0: float, x1: float, x2: float, x3: float) -> List<float>`

Compare FP64 dense matvec vs up.ml QuantizedLinearInt8 and QuantizedLinearInt4 on live inputs with EdgeServingEngine.

Parameters:

- `x0` (`float`): Input element 0.
- `x1` (`float`): Input element 1.
- `x2` (`float`): Input element 2.
- `x3` (`float`): Input element 3.

Returns: List containing [fp64_0, int8_0, int4_0, int8Mse, int4Mse, int8Ratio, int4Ratio, int8MaxErr, int4MaxErr].

```up
import { mlDemoQuantServing } from up.ml

func main() {
    out = mlDemoQuantServing(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoQuantServingLive(groupSize: int, x0: float, x1: float, x2: float, x3: float) -> List<float>`

Compare FP64 dense matvec vs QuantizedLinearInt8 and QuantizedLinearInt4 with configurable INT4 groupSize and per-channel samples.

Parameters:

- `groupSize` (`int`): INT4 quantization group size (clamped to [4, 64]).
- `x0` (`float`): Input element 0.
- `x1` (`float`): Input element 1.
- `x2` (`float`): Input element 2.
- `x3` (`float`): Input element 3.

Returns: List containing [fp0, y8_0, y4_0, mse8, mse4, ratio8, ratio4, err8, err4, ...8*(fp, y8, y4) channel samples].

```up
import { mlDemoQuantServingLive } from up.ml

func main() {
    out = mlDemoQuantServingLive(32, 0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func mlDemoEdgeCompletionJson(modelName: str, content: str, promptTokens: int, compTokens: int) -> str`

Format a live OpenAI-compatible chat completion JSON payload via up.ml EdgeServingEngine.

Parameters:

- `modelName` (`str`): Serving model identifier.
- `content` (`str`): Assistant response content.
- `promptTokens` (`int`): Prompt token count.
- `compTokens` (`int`): Completion token count.

Returns: Serialized JSON string.

```up
import { mlDemoEdgeCompletionJson } from up.ml

func main() {
    out = mlDemoEdgeCompletionJson("demo", "sample", 3, 3)
    print(out)
}
```

### `func mlDemoUpGraphHex(actIdx: int) -> str`

Encode the fused .upgraph binary for the selected activation and return the first 24 bytes in uppercase hex.

Parameters:

- `actIdx` (`int`): Activation index: 0=Gelu, 1=Relu, 2=Silu.

Returns: Space-separated uppercase hex string of the .upgraph binary header.

```up
import { mlDemoUpGraphHex } from up.ml

func main() {
    out = mlDemoUpGraphHex(4)
    print(out)
}
```

### `func mlDemoUpGraphRuntime(x0: float, x1: float, x2: float, x3: float, actIdx: int) -> List<float>`

Build, fuse (optimizeGraph), serialize (.upgraph & ONNX), decode, and run GraphInferenceSession + LazyTensor fusion live.

Parameters:

- `x0` (`float`): Input feature 0.
- `x1` (`float`): Input feature 1.
- `x2` (`float`): Input feature 2.
- `x3` (`float`): Input feature 3.
- `actIdx` (`int`): Activation index: 0=Gelu, 1=Relu, 2=Silu.

Returns: List containing [out0, out1, origNodes, optNodes, upgraphBytes, onnxBytes, eagerVsLazyDiff].

```up
import { mlDemoUpGraphRuntime } from up.ml

func main() {
    out = mlDemoUpGraphRuntime(0.5, 0.5, 0.5, 0.5, 4)
    print(out)
}
```

### `func mlDemoRlPpoLive(eng: AutogradEngine, nEp: int, nS: int) -> List<float>`

Run CartPole PPO live multi-episode training and evaluation rollout.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine instance.
- `nEp` (`int`): Training episodes.
- `nS` (`int`): Evaluation rollout steps.

Returns: List containing [1.0, evalReward, nSteps, firstTrainReward, lastTrainReward, ...rolloutTrajectory].

```up
import { mlDemoRlPpoLive, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    out = mlDemoRlPpoLive(eng, 4, 4)
    print(out)
}
```

### `func mlDemoRlSacLive(eng: AutogradEngine, nEp: int, nS: int) -> List<float>`

Run ContinuousPendulum SAC live twin-critic training and evaluation rollout.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine instance.
- `nEp` (`int`): Training episodes.
- `nS` (`int`): Evaluation rollout steps.

Returns: List containing [2.0, evalReward, nSteps, firstTrainReward, lastTrainReward, ...rolloutTrajectory].

```up
import { mlDemoRlSacLive, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    out = mlDemoRlSacLive(eng, 4, 4)
    print(out)
}
```

### `func mlDemoRlBanditLive(nEp: int, nS: int) -> List<float>`

Run Multi-Armed Bandit epsilon-greedy live training and evaluation rollout.

Parameters:

- `nEp` (`int`): Warmup episodes.
- `nS` (`int`): Evaluation rollout steps.

Returns: List containing [3.0, evalReward, nSteps, firstTrainReward, lastTrainReward, ...rolloutTrajectory].

```up
import { mlDemoRlBanditLive } from up.ml

func main() {
    out = mlDemoRlBanditLive(4, 4)
    print(out)
}
```

### `func mlDemoRlDqnLive(eng: AutogradEngine, nEp: int, nS: int) -> List<float>`

Run CartPole DQN live TD training and evaluation rollout.

Parameters:

- `eng` (`AutogradEngine`): AutogradEngine instance.
- `nEp` (`int`): Training episodes.
- `nS` (`int`): Evaluation rollout steps.

Returns: List containing [0.0, evalReward, nSteps, firstTrainReward, lastTrainReward, ...rolloutTrajectory].

```up
import { mlDemoRlDqnLive, AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    out = mlDemoRlDqnLive(eng, 4, 4)
    print(out)
}
```

### `func mlDemoRlControlLive(algoIdx: int, trainEpisodes: int, rolloutSteps: int) -> List<float>`

Train and evaluate RL control agents live: 0=CartPole DQN, 1=CartPole PPO, 2=Pendulum SAC, 3=Multi-Armed Bandit.

Parameters:

- `algoIdx` (`int`): Algorithm selector (0=DQN, 1=PPO, 2=SAC, 3=Bandit).
- `trainEpisodes` (`int`): Number of live training episodes before evaluation (clamped to [0, 12]).
- `rolloutSteps` (`int`): Evaluation rollout length (clamped to [6, 30]).

Returns: List containing [algoIdx, evalReward, nSteps, firstTrainReward, lastTrainReward, ...rolloutTrajectory].

```up
import { mlDemoRlControlLive } from up.ml

func main() {
    out = mlDemoRlControlLive(4, 8, 8)
    print(out)
}
```

## Isomorphic Web Inference Demos {#web-demos}

Source: `src/web_demos.up`. Unified live inference demo facade compiling natively via up (LLVM) and to ES2022 browser bundles via uptrans with verified cross-runtime numerical parity.

```up
import { webDemoCatalog, webDemoCnnPreset, WebCnnSession } from up.ml

func main() {
    print("Web demos:", len(webDemoCatalog()))
    sess = WebCnnSession(101)
    _ = sess.train(8)
    pred = sess.predict(webDemoCnnPreset(0))
    print("Predicted class:", pred[0])
}
```

### `func webDemoCatalog() -> List<str>`

Return the list of all model family identifiers available in the isomorphic up.ml Web Inference Suite.

Returns: List of model family identifier strings.

```up
import { webDemoCatalog } from up.ml

func main() {
    out = webDemoCatalog()
    print(out)
}
```

### `class WebCnnSession`

Stateful browser-ready SimpleCnn session separating one-time training from sub-millisecond eng.inference predictions.

Parameters:

- `seed` (`int`): Deterministic RNG seed.

```up
import { WebCnnSession } from up.ml

func main() {
    obj = WebCnnSession(101)
    res = obj.train(10)
    print(res)
}
```

#### `WebCnnSession.init(seed: int = 101)`

Initialize a fresh SimpleCnn (Conv2d + ReLU + MaxPool2d + Linear) and AdamW optimizer.

Parameters:

- `seed` (`int`): Deterministic RNG seed.

#### `WebCnnSession.train(epochs: int) -> List<float>`

Train the CNN on the 4 canonical 8x8 geometric classes for additional epochs.

Parameters:

- `epochs` (`int`): Number of training epochs to execute (clamped to [1, 30]).

Returns: List containing [lastLoss, trainAccuracy, totalTrainedEpochs].

#### `WebCnnSession.predict(pixels: List<float>) -> List<float>`

Classify an arbitrary 8x8 grayscale image in zero-tape separated inference mode.

Parameters:

- `pixels` (`List<float>`): Flat 64-element image buffer in [0, 1].

Returns: List containing [predClass, prob0..prob3, logit0..logit3].

### `func webDemoLinearRegression(queryX: float, l2Reg: float, epochs: int) -> List<float>`

Train a real LinearRegression model with configurable L2 penalty and epochs, returning fitted slope, intercept, R2, query prediction, and 6 curve points.

Parameters:

- `queryX` (`float`): Input x value to predict with the trained model.
- `l2Reg` (`float`): Non-negative L2 ridge regularization penalty.
- `epochs` (`int`): Number of gradient descent epochs (clamped to [10, 600]).

Returns: List containing [predQuery, slope, intercept, r2, y(0), y(2), y(4), y(6), y(8), y(10)].

```up
import { webDemoLinearRegression } from up.ml

func main() {
    out = webDemoLinearRegression(0.5, 0.5, 10)
    print(out)
}
```

### `func webDemoLinearRegressionCustom(xsFlat: List<float>, ys: List<float>, queryX: float, l2Reg: float, epochs: int) -> List<float>`

Fit a LinearRegression model on caller-supplied (x, y) points so interactive chart clicks retrain live.

Parameters:

- `xsFlat` (`List<float>`): 1D list of training x values.
- `ys` (`List<float>`): 1D list of training y values matching xsFlat.
- `queryX` (`float`): Input x value to predict with the fitted model.
- `l2Reg` (`float`): Non-negative L2 ridge regularization penalty.
- `epochs` (`int`): Number of gradient descent epochs (clamped to [10, 600]).

Returns: List containing [predQuery, slope, intercept, r2, y(0), y(2), y(4), y(6), y(8), y(10)].

```up
import { webDemoLinearRegressionCustom } from up.ml

func main() {
    out = webDemoLinearRegressionCustom([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], 0.5, 0.5, 10)
    print(out)
}
```

### `func webDemoLogisticRegression(qx: float, qy: float, epochs: int) -> List<float>`

Train a real LogisticRegression binary classifier on two 2D clusters and evaluate a query point (qx, qy) plus a 5x5 probability grid.

Parameters:

- `qx` (`float`): Query x-coordinate in [-3, 3].
- `qy` (`float`): Query y-coordinate in [-3, 3].
- `epochs` (`int`): Training epochs (clamped to [20, 400]).

Returns: List containing [queryProb, w0, w1, bias, trainAcc, ...25 probability grid values].

```up
import { webDemoLogisticRegression } from up.ml

func main() {
    out = webDemoLogisticRegression(0.5, 0.5, 10)
    print(out)
}
```

### `func webDemoLogisticRegressionCustom(xsFlat: List<float>, ys: List<int>, qx: float, qy: float, epochs: int) -> List<float>`

Fit LogisticRegression on caller-supplied 2D labeled points so interactive point placement shifts the live decision boundary.

Parameters:

- `xsFlat` (`List<float>`): Flattened [x0, y0, x1, y1, ...] 2D coordinates.
- `ys` (`List<int>`): Binary labels (0 or 1) for each point.
- `qx` (`float`): Query x-coordinate.
- `qy` (`float`): Query y-coordinate.
- `epochs` (`int`): Training epochs (clamped to [20, 400]).

Returns: List containing [queryProb, w0, w1, bias, trainAcc, ...25 probability grid values].

```up
import { webDemoLogisticRegressionCustom } from up.ml

func main() {
    out = webDemoLogisticRegressionCustom([0.1, 0.2, 0.3, 0.4], [1, 2, 3, 4], 0.5, 0.5, 10)
    print(out)
}
```

### `func webDemoKMeans(k: int, maxIter: int, qx: float, qy: float) -> List<float>`

Fit a real KMeans clustering model on a 16-point 2D dataset and classify a query point (qx, qy).

Parameters:

- `k` (`int`): Number of clusters (clamped to [2, 4]).
- `maxIter` (`int`): Maximum Lloyd iterations (clamped to [1, 50]).
- `qx` (`float`): Query x-coordinate.
- `qy` (`float`): Query y-coordinate.

Returns: List containing [assignedCluster, k, c0x, c0y, ..., c(k-1)x, c(k-1)y, ...16 point cluster labels].

```up
import { webDemoKMeans } from up.ml

func main() {
    out = webDemoKMeans(3, 4, 0.5, 0.5)
    print(out)
}
```

### `func webDemoKMeansCustom(ptsFlat: List<float>, k: int, maxIter: int, qx: float, qy: float) -> List<float>`

Fit KMeans on caller-supplied 2D points so users can click to add data points and watch centroids move live.

Parameters:

- `ptsFlat` (`List<float>`): Flattened [x0, y0, x1, y1, ...] 2D coordinates.
- `k` (`int`): Number of clusters (clamped to [2, 4]).
- `maxIter` (`int`): Maximum Lloyd iterations (clamped to [1, 50]).
- `qx` (`float`): Query x-coordinate.
- `qy` (`float`): Query y-coordinate.

Returns: List containing [assignedCluster, k, c0x, c0y, ..., c(k-1)x, c(k-1)y, ...N point labels].

```up
import { webDemoKMeansCustom } from up.ml

func main() {
    out = webDemoKMeansCustom([0.1, 0.2, 0.3, 0.4], 3, 4, 0.5, 0.5)
    print(out)
}
```

### `func webDemoPca(q0: float, q1: float, q2: float, q3: float) -> List<float>`

Fit a real 2-component PCA model on 4D structured vectors and project a custom 4D query vector into 2D principal space.

Parameters:

- `q0` (`float`): Feature 0 of query vector.
- `q1` (`float`): Feature 1 of query vector.
- `q2` (`float`): Feature 2 of query vector.
- `q3` (`float`): Feature 3 of query vector.

Returns: List containing [projX, projY, ...16 projected 2D coordinates of the 8 training samples].

```up
import { webDemoPca } from up.ml

func main() {
    out = webDemoPca(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func webDemoKnn(k: int, qx: float, qy: float) -> List<float>`

Fit a real KnnClassifier on a 3-class 2D dataset and classify a query point (qx, qy) with k neighbors.

Parameters:

- `k` (`int`): Number of nearest neighbors (clamped to [1, 7]).
- `qx` (`float`): Query x-coordinate.
- `qy` (`float`): Query y-coordinate.

Returns: List containing [predictedClass, vote0, vote1, vote2, nearestDist].

```up
import { webDemoKnn } from up.ml

func main() {
    out = webDemoKnn(3, 0.5, 0.5)
    print(out)
}
```

### `func webDemoKnnDetailed(k: int, qx: float, qy: float) -> List<float>`

Run KnnClassifier and also return the indices and coordinates of the k nearest neighbors for interactive 2D visualization.

Parameters:

- `k` (`int`): Number of nearest neighbors (clamped to [1, 7]).
- `qx` (`float`): Query x-coordinate.
- `qy` (`float`): Query y-coordinate.

Returns: List containing [predictedClass, vote0, vote1, vote2, nearestDist, kActual, ...k*(idx, x, y, cls, dist)].

```up
import { webDemoKnnDetailed } from up.ml

func main() {
    out = webDemoKnnDetailed(3, 0.5, 0.5)
    print(out)
}
```

### `func webDemoMlpXor(epochs: int, lr: float, qx0: float, qx1: float) -> List<float>`

Train a real 2-layer Autograd MLP with AdamW on the non-linear XOR problem and evaluate a query point (qx0, qx1).

Parameters:

- `epochs` (`int`): Training epochs (clamped to [5, 160]).
- `lr` (`float`): AdamW learning rate (clamped to [0.005, 0.2]).
- `qx0` (`float`): Query feature 0 in [-1, 1].
- `qx1` (`float`): Query feature 1 in [-1, 1].

Returns: List containing [initialLoss, finalLoss, queryPred, p(-1,-1), p(-1,1), p(1,-1), p(1,1), ...10 loss curve samples].

```up
import { webDemoMlpXor } from up.ml

func main() {
    out = webDemoMlpXor(10, 0.001, 0.5, 0.5)
    print(out)
}
```

### `func webDemoMlpSine(epochs: int, lr: float, qx: float) -> List<float>`

Train a real Autograd MLP with AdamW to approximate sin(x) across [-pi, pi] and evaluate a query x plus 11 curve points.

Parameters:

- `epochs` (`int`): Training epochs (clamped to [5, 160]).
- `lr` (`float`): AdamW learning rate (clamped to [0.005, 0.15]).
- `qx` (`float`): Query x in [-3.14, 3.14].

Returns: List containing [initialLoss, finalLoss, predQuery, trueQuery, ...11 predicted curve points across [-3, 3]].

```up
import { webDemoMlpSine } from up.ml

func main() {
    out = webDemoMlpSine(10, 0.001, 0.5)
    print(out)
}
```

### `func webDemoSequentialInfer(x0: float, x1: float, x2: float, x3: float) -> List<float>`

Run a real Sequential(Linear -> BatchNorm1d -> Dropout -> Linear) pipeline comparing train() vs deterministic folded infer() with O(1) inferenceScope.

Parameters:

- `x0` (`float`): Input feature 0.
- `x1` (`float`): Input feature 1.
- `x2` (`float`): Input feature 2.
- `x3` (`float`): Input feature 3.

Returns: List containing [trainOut0, trainOut1, inferOut0, inferOut1, inferRepeatDiff, trainingFlagAfterInfer].

```up
import { webDemoSequentialInfer } from up.ml

func main() {
    out = webDemoSequentialInfer(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func webDemoSequentialInferLive(x0: float, x1: float, x2: float, x3: float, dropoutRate: float, seed: int) -> List<float>`

Run Sequential(Linear -> BatchNorm1d -> Dropout -> Linear) with configurable dropout rate and resample seed so train() stochasticity vs deterministic infer() is observable live.

Parameters:

- `x0` (`float`): Input feature 0.
- `x1` (`float`): Input feature 1.
- `x2` (`float`): Input feature 2.
- `x3` (`float`): Input feature 3.
- `dropoutRate` (`float`): Dropout probability in [0.0, 0.8].
- `seed` (`int`): Random seed for stochastic training dropout mask.

Returns: List containing [trainOut0, trainOut1, inferOut0, inferOut1, inferRepeatDiff, trainingFlagAfterInfer].

```up
import { webDemoSequentialInferLive } from up.ml

func main() {
    out = webDemoSequentialInferLive(0.5, 0.5, 0.5, 0.5, 0.1, 42)
    print(out)
}
```

### `func webDemoCnnPreset(patternIdx: int) -> List<float>`

Build one of four 8x8 synthetic grayscale pattern presets (0=Horizontal, 1=Vertical, 2=Cross, 3=Box) for SimpleCnn.

Parameters:

- `patternIdx` (`int`): Pattern index in [0, 3].

Returns: Flat 64-element pixel list in [0.0, 1.0].

```up
import { webDemoCnnPreset } from up.ml

func main() {
    out = webDemoCnnPreset(4)
    print(out)
}
```

### `func webDemoSimpleCnn(pixels: List<float>) -> List<float>`

Train a real SimpleCnn (Conv2d -> ReLU -> MaxPool2d -> Linear) on 8x8 synthetic shapes and classify caller-provided 64 pixels.

Parameters:

- `pixels` (`List<float>`): 64-element flattened 8x8 grayscale drawing in [0, 1].

Returns: List containing [predictedClass, prob0, prob1, prob2, prob3, initialLoss, finalLoss].

```up
import { webDemoSimpleCnn } from up.ml

func main() {
    out = webDemoSimpleCnn([0.1, 0.2, 0.3, 0.4])
    print(out)
}
```

### `func webDemoSequenceModels(s0: float, s1: float, s2: float, s3: float) -> List<float>`

Run real RnnLayer, LstmLayer, and GruLayer forward passes on a 4-step sequence and return final hidden state summaries.

Parameters:

- `s0` (`float`): Sequence step 0 scalar value.
- `s1` (`float`): Sequence step 1 scalar value.
- `s2` (`float`): Sequence step 2 scalar value.
- `s3` (`float`): Sequence step 3 scalar value.

Returns: List containing [rnnH0, rnnH1, rnnNorm, lstmH0, lstmH1, lstmNorm, gruH0, gruH1, gruNorm].

```up
import { webDemoSequenceModels } from up.ml

func main() {
    out = webDemoSequenceModels(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func webDemoSequenceModelsTraj(s0: float, s1: float, s2: float, s3: float) -> List<float>`

Run RnnLayer, LstmLayer, and GruLayer across all 4 timesteps returning per-step hidden norms plus final hidden summaries.

Parameters:

- `s0` (`float`): Sequence step 0 scalar value.
- `s1` (`float`): Sequence step 1 scalar value.
- `s2` (`float`): Sequence step 2 scalar value.
- `s3` (`float`): Sequence step 3 scalar value.

Returns: List containing 9 final summary floats followed by 4 RNN norms, 4 LSTM norms, and 4 GRU norms (21 floats total).

```up
import { webDemoSequenceModelsTraj } from up.ml

func main() {
    out = webDemoSequenceModelsTraj(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func webDemoTransformerAttention(seqLen: int, causalInt: int, inputScale: float) -> List<float>`

Run real MultiheadAttention, RoPE, SwiGLU, TransformerBlock, and FlashAttention-style tiled attention and return attention weights plus exactness parity diff.

Parameters:

- `seqLen` (`int`): Sequence length (clamped to [2, 6]).
- `causalInt` (`int`): 1 to apply causal lower-triangular mask, 0 for bidirectional.
- `inputScale` (`float`): Input signal amplitude multiplier.

Returns: List containing [seqLen, flashMaxDiff, mhaNorm, ropeNorm, swigluNorm, blockNorm, ...seqLen*seqLen attention weights].

```up
import { webDemoTransformerAttention } from up.ml

func main() {
    out = webDemoTransformerAttention(4, 8, 1.0)
    print(out)
}
```

### `func webDemoLlmGenerate(familyIdx: int, promptTokens: List<int>, maxNew: int, temperature: float, topK: int, topP: float, seed: int) -> List<float>`

Run real autoregressive LLM generation with KV-Cache across Llama 3 (0), Qwen 3 (1), and Gemma 3 (2) architectures.

Parameters:

- `familyIdx` (`int`): Model family selector (0=Llama, 1=Qwen3, 2=Gemma3).
- `promptTokens` (`List<int>`): Prompt token IDs in [0, 31].
- `maxNew` (`int`): Maximum number of new tokens to decode (clamped to [1, 12]).
- `temperature` (`float`): Sampling temperature (>0).
- `topK` (`int`): Top-K shortlist size.
- `topP` (`float`): Nucleus cumulative probability cutoff.
- `seed` (`int`): Deterministic PRNG seed.

Returns: List containing [familyIdx, vocabSize, kvLen, generatedCount, ...generatedTokenIds, ...8 top logit scores].

```up
import { webDemoLlmGenerate } from up.ml

func main() {
    out = webDemoLlmGenerate(4, [0, 1], 4, 0.8, 3, 0.5, 42)
    print(out)
}
```

### `func webDemoPeftAdapters(rank: int, alpha: float, x0: float, x1: float, x2: float, x3: float) -> List<float>`

Compare real LoRALinear, DoRALinear, and QLoRALinear forward/adaptation outputs plus RewardModelHead and DPO preference loss.

Parameters:

- `rank` (`int`): Adapter rank r (clamped to [1, 4]).
- `alpha` (`float`): LoRA scaling alpha.
- `x0` (`float`): Input feature 0.
- `x1` (`float`): Input feature 1.
- `x2` (`float`): Input feature 2.
- `x3` (`float`): Input feature 3.

Returns: List containing [loraInitLoss, loraFinalLoss, loraOut0, doraOut0, qloraOut0, rewardDiff, dpoLoss].

```up
import { webDemoPeftAdapters } from up.ml

func main() {
    out = webDemoPeftAdapters(4, 1.0, 0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func webDemoPeftAdaptersLive(rank: int, alpha: float, steps: int, targetVal: float, x0: float) -> List<float>`

Run real multi-step AdamW adaptation on LoRA, DoRA, and QLoRA adapters toward targetVal and return per-adapter loss convergence.

Parameters:

- `rank` (`int`): Adapter rank r (clamped to [1, 4]).
- `alpha` (`float`): LoRA scaling alpha.
- `steps` (`int`): Adaptation optimizer steps (clamped to [1, 20]).
- `targetVal` (`float`): Target output value for channel 0.
- `x0` (`float`): Input feature 0.

Returns: List containing [loraInit, loraFinal, doraInit, doraFinal, qloraInit, qloraFinal, loraOut0, doraOut0, qloraOut0, rewardDiff, dpoLoss].

```up
import { webDemoPeftAdaptersLive } from up.ml

func main() {
    out = webDemoPeftAdaptersLive(4, 1.0, 4, 0.5, 0.5)
    print(out)
}
```

### `func webDemoRlGridWorld(algoIdx: int, episodes: int) -> List<float>`

Train a real Q-Learning (0) or SARSA (1) tabular agent on a 4x4 GridWorldEnv and return the learned 16-cell value map and greedy path.

Parameters:

- `algoIdx` (`int`): 0 for QLearningAgent, 1 for SarsaAgent.
- `episodes` (`int`): Number of training episodes (clamped to [10, 200]).

Returns: List containing [algoIdx, episodes, reachedGoal, pathSteps, ...16 state max-Q values, ...up to 16 visited cell indices].

```up
import { webDemoRlGridWorld } from up.ml

func main() {
    out = webDemoRlGridWorld(4, 4)
    print(out)
}
```

### `func webDemoRlControl(envIdx: int, steps: int) -> List<float>`

Run live RL environment rollouts across CartPole DQN (0), ContinuousPendulum SAC (1), and Multi-Armed Bandit (2).

Parameters:

- `envIdx` (`int`): Environment selector (0=CartPole DQN, 1=Pendulum SAC, 2=Bandit).
- `steps` (`int`): Rollout length (clamped to [5, 25]).

Returns: List containing [envIdx, totalReward, nSteps, ...rollout trajectory values].

```up
import { webDemoRlControl } from up.ml

func main() {
    out = webDemoRlControl(4, 4)
    print(out)
}
```

### `func webDemoRlControlLive(algoIdx: int, trainEpisodes: int, rolloutSteps: int) -> List<float>`

Train and evaluate RL control agents live: 0=CartPole DQN, 1=CartPole PPO, 2=Pendulum SAC, 3=Multi-Armed Bandit.

Parameters:

- `algoIdx` (`int`): Algorithm selector (0=DQN, 1=PPO, 2=SAC, 3=Bandit).
- `trainEpisodes` (`int`): Number of live training episodes before evaluation (clamped to [0, 12]).
- `rolloutSteps` (`int`): Evaluation rollout length (clamped to [6, 30]).

Returns: List containing [algoIdx, evalReward, nSteps, firstTrainReward, lastTrainReward, ...rolloutTrajectory].

```up
import { webDemoRlControlLive } from up.ml

func main() {
    out = webDemoRlControlLive(4, 8, 8)
    print(out)
}
```

### `func webDemoQuantServing(x0: float, x1: float, x2: float, x3: float) -> List<float>`

Compare real FP64 dense matvec vs QuantizedLinearInt8 and QuantizedLinearInt4 on a 32x32 weight matrix plus EdgeServingEngine JSON formatting.

Parameters:

- `x0` (`float`): Input element 0.
- `x1` (`float`): Input element 1.
- `x2` (`float`): Input element 2.
- `x3` (`float`): Input element 3.

Returns: List containing [fp0, y8_0, y4_0, mse8, mse4, ratio8, ratio4, err8, err4, jsonLen].

```up
import { webDemoQuantServing } from up.ml

func main() {
    out = webDemoQuantServing(0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func webDemoQuantServingLive(groupSize: int, x0: float, x1: float, x2: float, x3: float) -> List<float>`

Compare FP64 dense matvec vs QuantizedLinearInt8 and QuantizedLinearInt4 with configurable INT4 groupSize and per-channel samples.

Parameters:

- `groupSize` (`int`): INT4 quantization group size (clamped to [4, 64]).
- `x0` (`float`): Input element 0.
- `x1` (`float`): Input element 1.
- `x2` (`float`): Input element 2.
- `x3` (`float`): Input element 3.

Returns: List containing [fp0, y8_0, y4_0, mse8, mse4, ratio8, ratio4, err8, err4, ...8*(fp, y8, y4) channel samples].

```up
import { webDemoQuantServingLive } from up.ml

func main() {
    out = webDemoQuantServingLive(32, 0.5, 0.5, 0.5, 0.5)
    print(out)
}
```

### `func webDemoEdgeCompletionJson(modelName: str, content: str, promptTokens: int, compTokens: int) -> str`

Format a live OpenAI-compatible chat.completion JSON payload via EdgeServingEngine for browser inspection.

Parameters:

- `modelName` (`str`): Model identifier string.
- `content` (`str`): Generated completion text.
- `promptTokens` (`int`): Prompt token count.
- `compTokens` (`int`): Completion token count.

Returns: Live serialized OpenAI JSON string.

```up
import { webDemoEdgeCompletionJson } from up.ml

func main() {
    out = webDemoEdgeCompletionJson("demo", "sample", 3, 3)
    print(out)
}
```

### `func webDemoUpGraphHex(actIdx: int) -> str`

Encode an optimized .upgraph binary archive and return its first 24 bytes formatted as uppercase hex for live inspection.

Parameters:

- `actIdx` (`int`): Activation selector (0=Relu, 1=Gelu, 2=Silu).

Returns: Space-separated uppercase hex string starting with the UPGR magic header ("55 50 47 52 ...").

```up
import { webDemoUpGraphHex } from up.ml

func main() {
    out = webDemoUpGraphHex(4)
    print(out)
}
```

### `func webDemoUpGraphRuntime(x0: float, x1: float, x2: float, x3: float, actIdx: int) -> List<float>`

Build a real ModelGraph, optimize and fuse it, encode/decode .upgraph binary bytes, export ONNX Protobuf bytes, and verify LazyTensor plus GraphInferenceSession numerical parity.

Parameters:

- `x0` (`float`): Input feature 0.
- `x1` (`float`): Input feature 1.
- `x2` (`float`): Input feature 2.
- `x3` (`float`): Input feature 3.
- `actIdx` (`int`): Activation selector (0=Relu, 1=Gelu, 2=Silu).

Returns: List containing [origNodes, optNodes, upgraphBytes, onnxBytes, compressionRatio, sessionOut0, sessionOut1, lazyOut0, lazyOut1, parityDiff].

```up
import { webDemoUpGraphRuntime } from up.ml

func main() {
    out = webDemoUpGraphRuntime(0.5, 0.5, 0.5, 0.5, 4)
    print(out)
}
```
