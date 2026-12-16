# up.ml API Reference

Complete API reference across all 19 modules in `up.ml`.

## Modules

- [Entry Point (`src/mod.up`)](#mod): Unified module re-exports and package version query.
- [Devices & Backends (`src/device.up`)](#device): Hardware backend probing (CPU, CUDA, MPS, TPU, ROCm, Vulkan, XPU) and lexical device scopes.
- [Autograd & Tensors (`src/tensor.up`)](#tensor): N-dimensional Tensor, reverse-mode tape AutogradEngine, activations, norms, convolutions, and losses.
- [Scoped Runtime & NdArray Interop (`src/context.up`)](#context): MlRuntime scoped noGradBlock/enableGrad/autocast contexts and up.num-compatible NdArrayView.
- [Neural Networks (`src/nn.up`)](#nn): Linear, LayerNorm, RMSNorm, Embedding, Conv1d/2d, CNN, RNN, LSTM, GRU, MultiHeadAttention, SwiGLU, and TransformerBlock.
- [Optimizers & Schedules (`src/optim.up`)](#optim): SGD, RMSprop, AdamW, gradient norm/value clipping, OneCycleLR, CosineAnnealing, ReduceLrOnPlateau, StepLR, and ExponentialLR.
- [Training Utilities, Init & Checkpointing (`src/training.up`)](#training): Xavier/Kaiming nn.init, finite-difference gradcheck, safetensors StateDict, EarlyStopping, ModelEma, AMP GradScaler, TensorDataset, WeightedRandomSampler, and StepProfiler.
- [LLM Inference (`src/llm.up`)](#llm): Llama, Qwen2/2.5/3, and Gemma2/3 decoder architectures with RoPE, GQA, SwiGLU/GeGLU, KV-Cache, and BF16 runner.
- [Weights & Tokenizers (`src/weights.up`)](#weights): HuggingFace safetensors (F32/F16/BF16), GGUF v2/v3 headers, and linear-time tokenizer.json BPE/SentencePiece engine.
- [Model Hub (`src/hub/mod.up`)](#hub): Unified external model hub entry point supporting HuggingFace Hub and Kaggle Models.
- [HuggingFace Hub (`src/hub/huggingface.up`)](#hub-huggingface): External HuggingFace Hub URL resolution, local snapshot caching, HF_TOKEN auth, and open-weight LLM loaders.
- [Kaggle Models Hub (`src/hub/kaggle.up`)](#hub-kaggle): External Kaggle Models handle parser, kaggle.json/env credential loader, archive extractor, and LLM loaders.
- [Fine-Tuning & LLM Alignment (`src/finetune.up`)](#finetune): LoRA, DoRA, QLoRA, SFT masking, Reward Models, RLHF/PPO KL control, DPO/cDPO, IPO, KTO, ORPO, SimPO, CPO, DAPO, and Best-of-N.
- [Classical ML (`src/regression.up`)](#regression): StandardScaler, PCA, KNN, Ridge/Lasso LinearRegression, LogisticRegression, KMeans, DataLoader, and metrics.
- [Reinforcement Learning (`src/rl.up`)](#rl): Bandit, CartPole, GridWorld, Pendulum, PER/Replay, Q-Learning, SARSA, REINFORCE, A2C, DQN, Double DQN, PPO, TD3, SAC, and GRPO.
- [Distributed & Parallel Training (`src/distributed.up`)](#distributed): ProcessGroup collectives (AllReduce, ReduceScatter, AllGather, AllToAll, P2P), DDP, ZeRO-1/2/3 FSDP, Megatron TP, GPipe/1F1B PP, Ring CP, MoE EP, and 3D DeviceMesh.
- [Hyperparameter Optimization (HPO) (`src/hpo.up`)](#hpo): SearchSpace, Grid, Random, TPE Bayesian, GP-UCB/EI, MedianPruner, Successive Halving/ASHA, Hyperband, and PBT.
- [Visualization & Live Progress (`src/viz.up`)](#viz): In-place animated for-loop ProgressBar, Unicode sparklines, terminal ASCII line charts, confusion matrices, SVG/CSV exporters, and up.num interop.
- [Edge Serving & Quantization (`src/serving.up`)](#serving): INT8/INT4 post-training linear quantization, dynamic batching, latency telemetry, and OpenAI JSON/SSE serving.

## Entry Point {#mod}

Source: `src/mod.up`. Unified module re-exports and package version query.

### `func upMlVersion() -> str`

Return the semantic version string of the up.ml package.

Returns: Package version string (for example, "0.1.0").

```up
import up.ml
func main() {
    print(upMlVersion())
}
```

## Devices & Backends {#device}

Source: `src/device.up`. Hardware backend probing (CPU, CUDA, MPS, TPU, ROCm, Vulkan, XPU) and lexical device scopes.

### `enum BackendKind`

Hardware backend kind identifier for device placement and probing.

Variants: `Cpu`, `Cuda`, `Mps`, `Tpu`, `Rocm`, `Vulkan`, `Xpu`

### `class Device`

Compute device descriptor holding backend kind, index, capability flags, and availability.

#### `Device.init(kind: int, index: int, name: str, available: bool, fp16: bool, bf16: bool, int8: bool)`

Construct a Device descriptor with backend metadata and precision flags.

Parameters:

- `kind`: BackendKind enum value.
- `index`: Zero-based device ordinal.
- `name`: Human-readable backend name.
- `available`: Whether the backend is currently available on this host.
- `fp16`: Whether FP16 arithmetic is supported.
- `bf16`: Whether BF16 arithmetic is supported.
- `int8`: Whether INT8 quantized inference is supported.

#### `Device.toStr() -> str`

Format the device as a canonical string identifier such as "cpu" or "cuda:0".

Returns: Canonical device string.

#### `Device.isAccelerator() -> bool`

Return true when this device is a hardware accelerator rather than CPU.

Returns: True for GPU, TPU, or NPU backends; false for CPU.

### `func probeCudaAvailable() -> bool`

Probe whether NVIDIA CUDA runtime libraries or device nodes are present on the host.

Returns: True if CUDA is available or forced via UP_ML_FORCE_CUDA=1.

### `func probeMpsAvailable() -> bool`

Probe whether Apple Metal / MPS frameworks are present on macOS.

Returns: True if MPS is available or forced via UP_ML_FORCE_MPS=1.

### `func probeTpuAvailable() -> bool`

Probe whether Google Cloud TPU / PJRT runtime is present on the host.

Returns: True if TPU is available or forced via UP_ML_FORCE_TPU=1.

### `func probeRocmAvailable() -> bool`

Probe whether AMD ROCm / hipBLAS libraries or KFD device nodes are present on Linux.

Returns: True if ROCm is available or forced via UP_ML_FORCE_ROCM=1.

### `func probeVulkanAvailable() -> bool`

Probe whether Vulkan Compute shared libraries are present on Linux or Windows.

Returns: True if Vulkan is available or forced via UP_ML_FORCE_VULKAN=1.

### `func probeXpuAvailable() -> bool`

Probe whether Intel XPU / LevelZero loader is present on Linux.

Returns: True if Intel XPU is available or forced via UP_ML_FORCE_XPU=1.

### `func deviceCpu() -> Device`

Create a CPU device descriptor backed by LLVM O3 native execution.

Returns: CPU Device instance.

### `func deviceCuda(index: int) -> Device`

Create an NVIDIA CUDA device descriptor for the given ordinal.

Parameters:

- `index`: Zero-based CUDA device index.

Returns: CUDA Device instance.

### `func deviceMps() -> Device`

Create an Apple Silicon MPS / Metal device descriptor.

Returns: MPS Device instance.

### `func deviceTpu(index: int) -> Device`

Create a Google Cloud TPU / PJRT-XLA device descriptor for the given ordinal.

Parameters:

- `index`: Zero-based TPU device index.

Returns: TPU Device instance.

### `func deviceRocm(index: int) -> Device`

Create an AMD ROCm / hipBLAS device descriptor for the given ordinal.

Parameters:

- `index`: Zero-based ROCm device index.

Returns: ROCm Device instance.

### `func deviceVulkan(index: int) -> Device`

Create a Vulkan Compute device descriptor for the given ordinal.

Parameters:

- `index`: Zero-based Vulkan device index.

Returns: Vulkan Device instance.

### `func deviceXpu(index: int) -> Device`

Create an Intel XPU / LevelZero device descriptor for the given ordinal.

Parameters:

- `index`: Zero-based XPU device index.

Returns: XPU Device instance.

### `func deviceAuto() -> Device`

Select the highest-priority available compute device on this host, falling back to CPU.

Returns: Selected Device instance.

```up
import up.ml
func main() {
    dev = deviceAuto()
    print(dev.toStr())
}
```

### `func listAvailableDevices() -> List<Device>`

Enumerate all compute devices currently available on the host, always including CPU.

Returns: List of available Device descriptors.

### `class DeviceContext`

Mutable stack tracking the active compute device for scoped placement.

#### `DeviceContext.init()`

Initialize a DeviceContext defaulting to CPU.

#### `DeviceContext.push(dev: Device) -> nil`

Push the current device onto the stack and activate a new device.

Parameters:

- `dev`: Device to activate.

#### `DeviceContext.pop() -> nil`

Restore the previously active device from the stack.

### `class DeviceScope`

Lexical scope guard that activates a device on entry and restores the prior device on close.

#### `DeviceScope.init(ctx: DeviceContext, dev: Device)`

Enter a device scope by pushing dev onto ctx.

Parameters:

- `ctx`: Target DeviceContext.
- `dev`: Device to activate inside the scope.

#### `DeviceScope.close() -> nil`

Exit the scope and restore the previous active device on ctx.

### `func mlClamp(x: float, lo: float, hi: float) -> float`

Clamp a floating-point value to the inclusive interval [lo, hi].

Parameters:

- `x`: Input scalar value.
- `lo`: Lower bound.
- `hi`: Upper bound.

Returns: Value clamped to [lo, hi].

### `func withDevice(ctx: DeviceContext, dev: Device) -> DeviceScope`

Create a lexical DeviceScope for use with scoped device placement.

Parameters:

- `ctx`: Target DeviceContext.
- `dev`: Device to activate while the scope is open.

Returns: DeviceScope guard whose close method restores the previous device.

```up
import up.ml
func main() {
    ctx = DeviceContext()
    scope = withDevice(ctx, deviceAuto())
    print(ctx.current.toStr())
    scope.close()
}
```

## Autograd & Tensors {#tensor}

Source: `src/tensor.up`. N-dimensional Tensor, reverse-mode tape AutogradEngine, activations, norms, convolutions, and losses.

### `enum OpKind`

Operation tag recorded on the reverse-mode autograd tape.

Variants: `Add`, `Sub`, `Mul`, `Scale`, `Matmul`, `AddBias`, `Linear`, `Relu`, `Gelu`, `Silu`, `Sigmoid`, `Tanh`, `Sum`, `Mean`, `Reshape`, `Transpose2D`, `Softmax`, `LayerNorm`, `RmsNorm`, `Embedding`, `Conv2d`, `MaxPool2d`, `MseLoss`, `HuberLoss`, `CrossEntropy`, `LeakyRelu`, `LogSoftmax`, `ConcatRows`, `L1Loss`, `BceWithLogits`, `KlDiv`

### `func mlComputeSize(shape: List<int>) -> int`

Compute the total number of scalar elements for a given tensor shape.

Parameters:

- `shape`: Dimension sizes along each axis.

Returns: Product of all dimension sizes.

### `func mlComputeStrides(shape: List<int>) -> List<int>`

Compute contiguous row-major strides for a given tensor shape.

Parameters:

- `shape`: Dimension sizes along each axis.

Returns: Stride list matching the rank of shape.

### `class Tensor`

N-dimensional floating-point tensor carrying shape, strides, data, gradient buffer, dynamic autograd DAG links, dtype, and device placement.

#### `Tensor.init(id: int, shape: List<int>, data: List<float>, requiresGrad: bool, dev: Device)`

Construct a Tensor with an explicit tape ID, shape, backing buffer, and device.

Parameters:

- `id`: AutogradEngine tensor identifier (-1 for standalone dynamic-graph tensors).
- `shape`: Tensor dimensions.
- `data`: Flat row-major element values.
- `requiresGrad`: Whether gradients should be accumulated during backward.
- `dev`: Compute device descriptor.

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

#### `Tensor.to(dev: Device) -> Tensor`

Clone the tensor and its gradient buffer onto a target compute device.

Parameters:

- `dev`: Destination Device descriptor.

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

#### `TapeNode.init(op: int, a: int, b: int, outId: int, sc: float, ints: List<int>, floats: List<float>)`

Construct a TapeNode capturing input IDs, output ID, and auxiliary backward metadata.

Parameters:

- `op`: OpKind enum value.
- `a`: First input tensor ID.
- `b`: Second input tensor ID (or -1 if unary).
- `outId`: Output tensor ID.
- `sc`: Auxiliary scalar constant.
- `ints`: Auxiliary integer metadata (shapes, indices).
- `floats`: Auxiliary float metadata (cached activations or stats).

### `class AutogradEngine`

Tape-based reverse-mode automatic differentiation engine and tensor factory.

#### `AutogradEngine.init(dev: Device, seed: int)`

Initialize an AutogradEngine bound to a device and deterministic PRNG seed.

Parameters:

- `dev`: Target Device descriptor.
- `seed`: Non-zero PRNG seed (0 defaults to 42).

#### `AutogradEngine.randFloat() -> float`

Draw a uniform pseudo-random float in [0.0, 1.0).

Returns: Uniform random float.

#### `AutogradEngine.randn() -> float`

Draw a standard normal pseudo-random float using the Box-Muller transform.

Returns: Standard normal float.

#### `AutogradEngine.clearTape() -> nil`

Clear all recorded forward operations from the autograd tape.

#### `AutogradEngine.makeTensor(shape: List<int>, data: List<float>, requiresGrad: bool) -> Tensor`

Register a new Tensor backed by data on the engine.

Parameters:

- `shape`: Tensor dimensions.
- `data`: Flat element buffer.
- `requiresGrad`: Whether to track gradients.

Returns: Newly registered Tensor.

#### `AutogradEngine.zeros(shape: List<int>, requiresGrad: bool) -> Tensor`

Allocate a zero-initialized Tensor with the specified shape.

Parameters:

- `shape`: Tensor dimensions.
- `requiresGrad`: Whether to track gradients.

Returns: Zero-filled Tensor.

#### `AutogradEngine.ones(shape: List<int>, requiresGrad: bool) -> Tensor`

Allocate a one-initialized Tensor with the specified shape.

Parameters:

- `shape`: Tensor dimensions.
- `requiresGrad`: Whether to track gradients.

Returns: One-filled Tensor.

#### `AutogradEngine.randnTensor(shape: List<int>, scale: float, requiresGrad: bool) -> Tensor`

Allocate a Gaussian-initialized Tensor scaled by scale.

Parameters:

- `shape`: Tensor dimensions.
- `scale`: Standard deviation multiplier.
- `requiresGrad`: Whether to track gradients.

Returns: Randomly initialized Tensor.

#### `AutogradEngine.record(op: int, a: int, b: int, out: Tensor, sc: float, ints: List<int>, floats: List<float>) -> nil`

Append a TapeNode when gradient tracking is enabled and out requires gradients.

Parameters:

- `op`: OpKind enum value.
- `a`: First input tensor ID.
- `b`: Second input tensor ID.
- `out`: Output Tensor.
- `sc`: Auxiliary scalar value.
- `ints`: Auxiliary integer metadata.
- `floats`: Auxiliary float metadata.

#### `AutogradEngine.add(a: Tensor, b: Tensor) -> Tensor`

Compute element-wise tensor addition a + b.

Parameters:

- `a`: Left operand tensor.
- `b`: Right operand tensor of matching size.

Returns: Sum tensor.

#### `AutogradEngine.sub(a: Tensor, b: Tensor) -> Tensor`

Compute element-wise tensor subtraction a - b.

Parameters:

- `a`: Left operand tensor.
- `b`: Right operand tensor of matching size.

Returns: Difference tensor.

#### `AutogradEngine.mul(a: Tensor, b: Tensor) -> Tensor`

Compute element-wise Hadamard product a * b.

Parameters:

- `a`: Left operand tensor.
- `b`: Right operand tensor of matching size.

Returns: Product tensor.

#### `AutogradEngine.scale(a: Tensor, s: float) -> Tensor`

Multiply every element of tensor a by scalar s.

Parameters:

- `a`: Input tensor.
- `s`: Scalar multiplier.

Returns: Scaled tensor.

#### `AutogradEngine.addBias(x: Tensor, bias: Tensor) -> Tensor`

Add a 1D bias vector [D] to every row of a 2D tensor [B, D].

Parameters:

- `x`: Input 2D tensor of shape [B, D].
- `bias`: 1D bias tensor of shape [D].

Returns: Bias-shifted tensor of shape [B, D].

#### `AutogradEngine.matmul(a: Tensor, b: Tensor) -> Tensor`

Compute 2D matrix multiplication a [M, K] * b [K, N] using 4x4 register-blocked loops.

Parameters:

- `a`: Left matrix tensor of shape [M, K].
- `b`: Right matrix tensor of shape [K, N].

Returns: Product matrix tensor of shape [M, N].

#### `AutogradEngine.linear(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor`

Compute fused affine projection x [M, K] * weight [K, N] + bias [N] in a single register-blocked pass.

Parameters:

- `x`: Input matrix tensor of shape [M, K].
- `weight`: Weight matrix tensor of shape [K, N].
- `bias`: Bias vector tensor of shape [N].

Returns: Output matrix tensor of shape [M, N].

#### `AutogradEngine.transpose2D(a: Tensor) -> Tensor`

Transpose a 2D matrix tensor from shape [M, N] to [N, M].

Parameters:

- `a`: Input 2D tensor.

Returns: Transposed tensor.

#### `AutogradEngine.reshape(a: Tensor, newShape: List<int>) -> Tensor`

Return a tensor with the same flat elements reshaped to newShape.

Parameters:

- `a`: Input tensor.
- `newShape`: Target shape with identical total element count.

Returns: Reshaped tensor.

#### `AutogradEngine.relu(a: Tensor) -> Tensor`

Apply the element-wise Rectified Linear Unit activation max(0, x).

Parameters:

- `a`: Input tensor.

Returns: Activated tensor.

#### `AutogradEngine.gelu(a: Tensor) -> Tensor`

Apply the element-wise tanh-approximated Gaussian Error Linear Unit activation.

Parameters:

- `a`: Input tensor.

Returns: Activated tensor.

#### `AutogradEngine.silu(a: Tensor) -> Tensor`

Apply the element-wise Sigmoid Linear Unit (Swish) activation x * sigmoid(x).

Parameters:

- `a`: Input tensor.

Returns: Activated tensor.

#### `AutogradEngine.sigmoid(a: Tensor) -> Tensor`

Apply the element-wise logistic sigmoid activation 1 / (1 + exp(-x)).

Parameters:

- `a`: Input tensor.

Returns: Activated tensor.

#### `AutogradEngine.tanhAct(a: Tensor) -> Tensor`

Apply the element-wise hyperbolic tangent activation.

Parameters:

- `a`: Input tensor.

Returns: Activated tensor.

#### `AutogradEngine.sum(a: Tensor) -> Tensor`

Reduce all elements of tensor a to a scalar [1] sum tensor.

Parameters:

- `a`: Input tensor.

Returns: Scalar sum tensor.

#### `AutogradEngine.mean(a: Tensor) -> Tensor`

Reduce all elements of tensor a to a scalar [1] arithmetic mean tensor.

Parameters:

- `a`: Input tensor.

Returns: Scalar mean tensor.

#### `AutogradEngine.softmaxRows(a: Tensor) -> Tensor`

Apply numerically stable row-wise softmax to a 2D tensor [rows, cols].

Parameters:

- `a`: Input 2D logit tensor.

Returns: Row-normalized probability tensor.

#### `AutogradEngine.rmsNorm(x: Tensor, weight: Tensor, eps: float) -> Tensor`

Apply row-wise Root Mean Square normalization scaled by weight.

Parameters:

- `x`: Input 2D tensor of shape [rows, cols].
- `weight`: Scale vector tensor of shape [cols].
- `eps`: Numerical stability epsilon.

Returns: Normalized tensor.

#### `AutogradEngine.layerNorm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float) -> Tensor`

Apply row-wise Layer Normalization with scale gamma and shift beta.

Parameters:

- `x`: Input 2D tensor of shape [rows, cols].
- `gamma`: Scale vector tensor of shape [cols].
- `beta`: Shift vector tensor of shape [cols].
- `eps`: Numerical stability epsilon.

Returns: Normalized tensor.

#### `AutogradEngine.embeddingLookup(table: Tensor, indices: List<int>) -> Tensor`

Gather rows from a 2D embedding table for the specified integer indices.

Parameters:

- `table`: Embedding matrix of shape [vocabSize, dim].
- `indices`: Row indices to gather.

Returns: Gathered tensor of shape [len(indices), dim].

#### `AutogradEngine.conv2d(x: Tensor, w: Tensor, stride: int, pad: int) -> Tensor`

Compute 2D spatial convolution over a [C_in, H, W] input and [C_out, C_in, KH, KW] kernel.

Parameters:

- `x`: Input feature map of shape [C_in, H, W].
- `w`: Kernel tensor of shape [C_out, C_in, KH, KW].
- `stride`: Convolution stride.
- `pad`: Symmetric zero-padding.

Returns: Output feature map of shape [C_out, outH, outW].

#### `AutogradEngine.maxPool2d(x: Tensor, kSize: int, stride: int) -> Tensor`

Apply 2D spatial max pooling over a [C, H, W] feature map.

Parameters:

- `x`: Input feature map of shape [C, H, W].
- `kSize`: Pooling window size.
- `stride`: Pooling stride.

Returns: Downsampled feature map.

#### `AutogradEngine.mseLoss(pred: Tensor, target: Tensor) -> Tensor`

Compute Mean Squared Error loss between pred and target.

Parameters:

- `pred`: Predicted tensor.
- `target`: Ground-truth tensor of matching size.

Returns: Scalar [1] MSE loss tensor.

#### `AutogradEngine.huberLoss(pred: Tensor, target: Tensor, delta: float) -> Tensor`

Compute Huber (smooth L1) loss between pred and target with transition threshold delta.

Parameters:

- `pred`: Predicted tensor.
- `target`: Ground-truth tensor of matching size.
- `delta`: Threshold separating quadratic and linear error regimes.

Returns: Scalar [1] Huber loss tensor.

#### `AutogradEngine.crossEntropyLoss(logits: Tensor, targets: List<int>) -> Tensor`

Compute mean cross-entropy loss from unnormalized 2D logits and integer class targets.

Parameters:

- `logits`: Unnormalized logit tensor of shape [batch, classes].
- `targets`: Ground-truth class indices of length batch.

Returns: Scalar [1] cross-entropy loss tensor.

#### `AutogradEngine.leakyRelu(a: Tensor, negativeSlope: float = 0.01) -> Tensor`

Apply elementwise LeakyReLU activation with configurable negative slope.

Parameters:

- `a`: Input tensor.
- `negativeSlope`: Slope applied to negative inputs (default 0.01).

Returns: Activated tensor with the same shape as a.

#### `AutogradEngine.logSoftmaxRows(a: Tensor) -> Tensor`

Compute numerically stable row-wise log-softmax using the LogSumExp shift trick.

Parameters:

- `a`: Input 2D tensor of shape [rows, cols].

Returns: Log-probability tensor of shape [rows, cols].

#### `AutogradEngine.concatRows(a: Tensor, b: Tensor) -> Tensor`

Concatenate two 2D tensors vertically along axis 0 (PyTorch torch.cat([a, b], dim=0)).

Parameters:

- `a`: Top 2D tensor of shape [rowsA, cols].
- `b`: Bottom 2D tensor of shape [rowsB, cols].

Returns: Concatenated tensor of shape [rowsA + rowsB, cols].

#### `AutogradEngine.l1Loss(pred: Tensor, target: Tensor) -> Tensor`

Compute mean absolute error (L1) loss between prediction and target tensors.

Parameters:

- `pred`: Predicted tensor.
- `target`: Ground-truth target tensor of matching size.

Returns: Scalar [1] mean L1 loss tensor.

#### `AutogradEngine.bceWithLogitsLoss(logits: Tensor, targets: Tensor) -> Tensor`

Compute numerically stable binary cross-entropy with logits loss (PyTorch BCEWithLogitsLoss).

Parameters:

- `logits`: Unnormalized logit predictions.
- `targets`: Binary target probabilities in [0, 1] of matching size.

Returns: Scalar [1] mean BCE loss tensor.

#### `AutogradEngine.klDivLoss(logProbs: Tensor, targetProbs: Tensor) -> Tensor`

Compute batch-mean Kullback-Leibler divergence KL(targetProbs || exp(logProbs)).

Parameters:

- `logProbs`: Predicted log-probabilities (for example from logSoftmaxRows) of shape [batch, classes].
- `targetProbs`: Target probability distribution of matching shape.

Returns: Scalar [1] batch-mean KL divergence tensor.

#### `AutogradEngine.backward(loss: Tensor) -> nil`

Run reverse-mode automatic differentiation from loss across the recorded tape.

Parameters:

- `loss`: Scalar loss tensor whose gradient is seeded to 1.0.

### `class NoGradGuard`

Scoped guard that temporarily disables autograd tape recording on an AutogradEngine.

#### `NoGradGuard.init(eng: AutogradEngine)`

Disable gradient recording on eng while saving the previous state.

Parameters:

- `eng`: Target AutogradEngine.

#### `NoGradGuard.close() -> nil`

Restore the previous gradEnabled flag on the guarded AutogradEngine.

### `func noGrad(eng: AutogradEngine) -> NoGradGuard`

Create a NoGradGuard to disable gradient tracking during inference or evaluation.

Parameters:

- `eng`: Target AutogradEngine.

Returns: NoGradGuard whose close method restores gradient tracking.

## Scoped Runtime & NdArray Interop {#context}

Source: `src/context.up`. MlRuntime scoped noGradBlock/enableGrad/autocast contexts and up.num-compatible NdArrayView.

### `func quantizeAutocast(x: float, dtype: str = "fp32") -> float`

Quantize a scalar float to simulate reduced-precision autocast dtypes ("bf16", "fp16", or "fp32").

Parameters:

- `x`: Input float value.
- `dtype`: Target precision string ("fp32", "bf16", or "fp16").

Returns: Precision-rounded scalar value.

### `class MlRuntime`

Scoped ML execution context managing gradient tracking, active device, and autocast precision.

#### `MlRuntime.init(dev: Device = deviceCpu(), gradEnabled: bool = true, dtype: str = "fp32")`

Initialize an MlRuntime with gradients enabled, CPU device, and FP32 precision.

Parameters:

- `dev`: Initial compute device (defaults to CPU).
- `gradEnabled`: Whether autograd graph construction is active.
- `dtype`: Initial autocast dtype ("fp32", "bf16", or "fp16").

#### `MlRuntime.tensor(data: List<float>, shape: List<int>, requiresGrad: bool = false) -> Tensor`

Create a new Tensor respecting the runtime's active device, gradEnabled flag, and autocast dtype.

Parameters:

- `data`: Flat row-major element buffer.
- `shape`: Target tensor shape.
- `requiresGrad`: Requested gradient tracking flag (overridden to false when gradEnabled is false).

Returns: Newly constructed Tensor.

#### `MlRuntime.cast(x: Tensor) -> Tensor`

Cast an existing Tensor into the runtime's active autocast dtype and device.

Parameters:

- `x`: Input tensor.

Returns: Casted tensor on the runtime device.

### `func noGradBlock(rt: MlRuntime, body: func(MlRuntime) -> nil) -> nil`

Execute a trailing block with gradient tracking temporarily disabled on the given MlRuntime.

Parameters:

- `rt`: Active MlRuntime instance.
- `body`: Trailing block invoked with gradient tracking disabled.

```up
import up.ml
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

### `func withDeviceBlock(rt: MlRuntime, dev: Device, body: func(MlRuntime) -> nil) -> nil`

Execute a trailing block with a temporary active compute Device on the given MlRuntime.

Parameters:

- `rt`: Active MlRuntime instance.
- `dev`: Device to activate inside the block.
- `body`: Trailing block invoked while dev is active.

### `func autocast(rt: MlRuntime, dtype: str = "bf16", body: func(MlRuntime) -> nil) -> nil`

Execute a trailing block with mixed-precision autocast enabled ("bf16" or "fp16").

Parameters:

- `rt`: Active MlRuntime instance.
- `dtype`: Precision mode ("bf16", "fp16", or "fp32").
- `body`: Trailing block invoked while autocast is active.

### `class NdArrayView`

Lightweight up.num NdArray-compatible strided buffer descriptor for zero-copy Tensor interop.

#### `NdArrayView.init(data: List<float>, shape: List<int>, offset: int = 0)`

Construct an NdArrayView wrapping a flat data buffer with explicit shape and optional strides.

Parameters:

- `data`: Backing floating-point buffer.
- `shape`: Dimension sizes.
- `offset`: Starting offset into data.

#### `NdArrayView.isContiguous() -> bool`

Return true when this view starts at offset 0 and spans a contiguous C-order buffer.

Returns: Contiguity flag.

#### `NdArrayView.toFlatList() -> List<float>`

Materialize a contiguous flat copy of the view elements.

Returns: Contiguous List<float>.

## Neural Networks {#nn}

Source: `src/nn.up`. Linear, LayerNorm, RMSNorm, Embedding, Conv1d/2d, CNN, RNN, LSTM, GRU, MultiHeadAttention, SwiGLU, and TransformerBlock.

### `class LinearLayer`

Dense affine projection layer computing x * W + b with Xavier initialization.

#### `LinearLayer.init(eng: AutogradEngine, inDim: int, outDim: int)`

Initialize a LinearLayer with Xavier-scaled weights and zero bias.

Parameters:

- `eng`: AutogradEngine used to allocate parameter tensors.
- `inDim`: Input feature width.
- `outDim`: Output feature width.

#### `LinearLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Apply the affine transformation x * weight + bias.

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Input tensor of shape [batch, inDim].

Returns: Output tensor of shape [batch, outDim].

#### `LinearLayer.params() -> List<Tensor>`

Return the trainable parameters [weight, bias].

Returns: List of parameter tensors.

### `class LayerNormLayer`

Layer normalization module with learnable scale (gamma) and shift (beta).

#### `LayerNormLayer.init(eng: AutogradEngine, dim: int, eps: float)`

Initialize a LayerNormLayer with ones gamma and zeros beta.

Parameters:

- `eng`: AutogradEngine used to allocate parameter tensors.
- `dim`: Feature dimension normalized per row.
- `eps`: Numerical stability epsilon added to variance.

#### `LayerNormLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Normalize each row of x to zero mean and unit variance, then apply gamma and beta.

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Input tensor of shape [rows, dim].

Returns: Normalized tensor of shape [rows, dim].

#### `LayerNormLayer.params() -> List<Tensor>`

Return the trainable parameters [gamma, beta].

Returns: List of parameter tensors.

### `class RmsNormLayer`

Root Mean Square normalization module with a learnable scale vector.

#### `RmsNormLayer.init(eng: AutogradEngine, dim: int, eps: float)`

Initialize an RmsNormLayer with ones scale weights.

Parameters:

- `eng`: AutogradEngine used to allocate the scale tensor.
- `dim`: Feature dimension normalized per row.
- `eps`: Numerical stability epsilon added inside the square root.

#### `RmsNormLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Normalize each row of x by its root mean square and scale by weight.

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Input tensor of shape [rows, dim].

Returns: Normalized tensor of shape [rows, dim].

#### `RmsNormLayer.params() -> List<Tensor>`

Return the trainable parameter [weight].

Returns: List containing weight.

### `class EmbeddingLayer`

Trainable token embedding lookup table of shape [vocabSize, dim].

#### `EmbeddingLayer.init(eng: AutogradEngine, vocabSize: int, dim: int)`

Initialize an EmbeddingLayer with Gaussian entries scaled by 0.05.

Parameters:

- `eng`: AutogradEngine used to allocate the embedding table.
- `vocabSize`: Number of distinct vocabulary entries.
- `dim`: Embedding vector dimension.

#### `EmbeddingLayer.forward(eng: AutogradEngine, indices: List<int>) -> Tensor`

Gather embedding vectors for a list of integer token indices.

Parameters:

- `eng`: AutogradEngine recording operations.
- `indices`: Token IDs in [0, vocabSize).

Returns: Tensor of shape [len(indices), dim].

#### `EmbeddingLayer.params() -> List<Tensor>`

Return the trainable embedding table tensor.

Returns: List containing table.

### `class Conv2dLayer`

2D spatial convolution layer with He-initialized kernels.

#### `Conv2dLayer.init(eng: AutogradEngine, inCh: int, outCh: int, kSize: int, stride: int, pad: int)`

Initialize a Conv2dLayer with square kernel size kSize.

Parameters:

- `eng`: AutogradEngine used to allocate kernel weights.
- `inCh`: Number of input channels.
- `outCh`: Number of output channels.
- `kSize`: Spatial kernel width and height.
- `stride`: Convolution stride.
- `pad`: Zero-padding applied to each spatial side.

#### `Conv2dLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Convolve a 3D [C_in, H, W] activation map with the learned kernel.

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Input tensor of shape [inCh, H, W].

Returns: Output feature map of shape [outCh, outH, outW].

#### `Conv2dLayer.params() -> List<Tensor>`

Return the trainable kernel tensor [weight].

Returns: List containing weight.

### `class SimpleCnn`

Minimal convolutional classifier combining Conv2d, ReLU, 2x2 MaxPool2d, and a linear head.

#### `SimpleCnn.init(eng: AutogradEngine, inCh: int, h: int, w: int, numClasses: int)`

Initialize a SimpleCnn for inputs of shape [inCh, h, w].

Parameters:

- `eng`: AutogradEngine used to allocate parameters.
- `inCh`: Number of input image channels.
- `h`: Input height in pixels.
- `w`: Input width in pixels.
- `numClasses`: Number of output classification logits.

#### `SimpleCnn.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Run Conv2d, ReLU, MaxPool2d, flatten, and linear classification on x.

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Input tensor of shape [inCh, h, w].

Returns: Logit tensor of shape [1, numClasses].

#### `SimpleCnn.params() -> List<Tensor>`

Return all trainable parameters of the convolution and linear head.

Returns: List of parameter tensors.

### `class RnnLayer`

Elman recurrent neural network layer with tanh hidden state transitions.

#### `RnnLayer.init(eng: AutogradEngine, inDim: int, hidDim: int)`

Initialize an RnnLayer with input-to-hidden, hidden-to-hidden, and bias parameters.

Parameters:

- `eng`: AutogradEngine used to allocate parameters.
- `inDim`: Input feature width at each step.
- `hidDim`: Recurrent hidden state width.

#### `RnnLayer.forwardSeq(eng: AutogradEngine, steps: List<Tensor>) -> Tensor`

Unroll the RNN across a sequence of [1, inDim] step tensors and return the final hidden state.

Parameters:

- `eng`: AutogradEngine recording operations.
- `steps`: Sequence of input tensors.

Returns: Final hidden state tensor of shape [1, hidDim].

#### `RnnLayer.params() -> List<Tensor>`

Return trainable parameters [wIh, wHh, bH].

Returns: List of parameter tensors.

### `class LstmLayer`

Long Short-Term Memory recurrent layer with input, forget, cell, and output gates.

#### `LstmLayer.init(eng: AutogradEngine, inDim: int, hidDim: int)`

Initialize an LstmLayer with unit-initialized forget gate biases.

Parameters:

- `eng`: AutogradEngine used to allocate parameters.
- `inDim`: Input feature width at each step.
- `hidDim`: Hidden and cell state width.

#### `LstmLayer.forwardSeq(eng: AutogradEngine, steps: List<Tensor>) -> Tensor`

Unroll the LSTM across a sequence of [1, inDim] step tensors and return the final hidden state.

Parameters:

- `eng`: AutogradEngine recording operations.
- `steps`: Sequence of input tensors.

Returns: Final hidden state tensor of shape [1, hidDim].

#### `LstmLayer.params() -> List<Tensor>`

Return all 12 trainable gate weight and bias tensors.

Returns: List of parameter tensors.

### `class GruLayer`

Gated Recurrent Unit layer with update, reset, and candidate hidden gates.

#### `GruLayer.init(eng: AutogradEngine, inDim: int, hidDim: int)`

Initialize a GruLayer with update, reset, and candidate gate weights.

Parameters:

- `eng`: AutogradEngine used to allocate parameters.
- `inDim`: Input feature width at each step.
- `hidDim`: Hidden state width.

#### `GruLayer.forwardSeq(eng: AutogradEngine, steps: List<Tensor>) -> Tensor`

Unroll the GRU across a sequence of [1, inDim] step tensors and return the final hidden state.

Parameters:

- `eng`: AutogradEngine recording operations.
- `steps`: Sequence of input tensors.

Returns: Final hidden state tensor of shape [1, hidDim].

#### `GruLayer.params() -> List<Tensor>`

Return all 9 trainable GRU gate weight and bias tensors.

Returns: List of parameter tensors.

### `class SelfAttentionLayer`

Scaled dot-product self-attention layer with Q, K, V, and output projections.

#### `SelfAttentionLayer.init(eng: AutogradEngine, dim: int)`

Initialize a SelfAttentionLayer with square projection matrices of width dim.

Parameters:

- `eng`: AutogradEngine used to allocate projection parameters.
- `dim`: Model embedding dimension.

#### `SelfAttentionLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Compute scaled dot-product self-attention over a [seqLen, dim] input tensor.

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Sequence activation tensor of shape [seqLen, dim].

Returns: Contextualized output tensor of shape [seqLen, dim].

#### `SelfAttentionLayer.params() -> List<Tensor>`

Return all trainable parameters across Q, K, V, and output projections.

Returns: List of parameter tensors.

### `class TransformerBlock`

Pre-norm Transformer encoder block with self-attention, GELU feed-forward MLP, and residual connections.

#### `TransformerBlock.init(eng: AutogradEngine, dim: int, ffDim: int)`

Initialize a TransformerBlock with hidden dimension dim and feed-forward width ffDim.

Parameters:

- `eng`: AutogradEngine used to allocate block parameters.
- `dim`: Model hidden dimension.
- `ffDim`: Intermediate feed-forward dimension.

#### `TransformerBlock.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Run pre-norm self-attention and GELU feed-forward sublayers with residual additions.

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Sequence tensor of shape [seqLen, dim].

Returns: Transformed sequence tensor of shape [seqLen, dim].

#### `TransformerBlock.params() -> List<Tensor>`

Return all trainable parameters of the block's normalizations, attention, and MLP.

Returns: List of parameter tensors.

### `class BatchNorm1dLayer`

One-dimensional batch normalization layer tracking running mean and variance across batches.

#### `BatchNorm1dLayer.init(eng: AutogradEngine, numFeatures: int, eps: float, momentum: float)`

Initialize a BatchNorm1dLayer for feature width numFeatures.

Parameters:

- `eng`: AutogradEngine used to allocate affine scale and shift tensors.
- `numFeatures`: Number of feature channels per sample.
- `eps`: Numerical stability constant added to variance.
- `momentum`: Exponential moving average weight for running statistics.

#### `BatchNorm1dLayer.setTraining(isTraining: bool) -> nil`

Switch the layer between training mode (batch stats) and evaluation mode (running stats).

Parameters:

- `isTraining`: True for training mode, false for evaluation mode.

#### `BatchNorm1dLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Normalize a 2D [batch, numFeatures] tensor and apply learned affine scale and shift.

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Input tensor of shape [batch, numFeatures].

Returns: Normalized tensor of shape [batch, numFeatures].

#### `BatchNorm1dLayer.params() -> List<Tensor>`

Return affine scale and shift parameters of the BatchNorm1dLayer.

Returns: List containing gamma and beta tensors.

### `class DropoutLayer`

Inverted dropout regularization layer with train and evaluation modes.

#### `DropoutLayer.init(prob: float)`

Initialize a DropoutLayer with drop probability prob in [0, 1).

Parameters:

- `prob`: Fraction of activations zeroed during training.

#### `DropoutLayer.setTraining(isTraining: bool) -> nil`

Toggle training mode (active dropout) versus evaluation mode (identity pass-through).

Parameters:

- `isTraining`: True to drop activations, false for deterministic inference.

#### `DropoutLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Apply inverted dropout mask to x during training or return x unchanged in eval mode.

Parameters:

- `eng`: AutogradEngine providing PRNG and element-wise multiplication.
- `x`: Input tensor.

Returns: Regularized tensor of matching shape.

### `class Conv1dLayer`

One-dimensional sequence convolution layer backed by autograd Conv2d with height 1.

#### `Conv1dLayer.init(eng: AutogradEngine, inCh: int, outCh: int, kernelSize: int, stride: int, pad: int)`

Initialize a Conv1dLayer with Xavier-scaled 1D kernel weights.

Parameters:

- `eng`: AutogradEngine used to allocate kernel weights.
- `inCh`: Number of input channels.
- `outCh`: Number of output channels.
- `kernelSize`: Width of the 1D convolution kernel.
- `stride`: Step size along the sequence dimension.
- `pad`: Zero padding applied to both sides of the sequence.

#### `Conv1dLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Apply 1D convolution to an input tensor of shape [inCh, seqLen].

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Input tensor of shape [inCh, seqLen].

Returns: Output tensor of shape [outCh, outLen].

#### `Conv1dLayer.params() -> List<Tensor>`

Return the trainable kernel weight tensor of the Conv1dLayer.

Returns: List containing the kernel weight tensor.

### `class MultiHeadAttentionLayer`

Multi-head scaled dot-product attention layer with optional causal masking.

#### `MultiHeadAttentionLayer.init(eng: AutogradEngine, dim: int, numHeads: int)`

Initialize a MultiHeadAttentionLayer with model width dim split across numHeads heads.

Parameters:

- `eng`: AutogradEngine used to allocate projection parameters.
- `dim`: Total embedding dimension (must be divisible by numHeads).
- `numHeads`: Number of parallel attention heads.

#### `MultiHeadAttentionLayer.forward(eng: AutogradEngine, x: Tensor, causal: bool) -> Tensor`

Run multi-head attention over a [seqLen, dim] sequence tensor with optional causal mask.

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Input sequence tensor of shape [seqLen, dim].
- `causal`: When true, masks future positions so token t only attends to <= t.

Returns: Output tensor of shape [seqLen, dim].

#### `MultiHeadAttentionLayer.params() -> List<Tensor>`

Return all trainable projection parameters across Q, K, V, and output layers.

Returns: List of parameter tensors.

### `class SwiGluLayer`

Gated SwiGLU feed-forward block computing down(silu(gate(x)) * up(x)).

#### `SwiGluLayer.init(eng: AutogradEngine, dim: int, hiddenDim: int)`

Initialize a SwiGluLayer with model width dim and intermediate width hiddenDim.

Parameters:

- `eng`: AutogradEngine used to allocate projection parameters.
- `dim`: Input and output feature dimension.
- `hiddenDim`: Intermediate gated projection width.

#### `SwiGluLayer.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Apply gated SwiGLU transformation to input tensor x of shape [batch, dim].

Parameters:

- `eng`: AutogradEngine recording operations.
- `x`: Input tensor of shape [batch, dim].

Returns: Output tensor of shape [batch, dim].

#### `SwiGluLayer.params() -> List<Tensor>`

Return all trainable parameters across gate, up, and down projections.

Returns: List of parameter tensors.

## Optimizers & Schedules {#optim}

Source: `src/optim.up`. SGD, RMSprop, AdamW, gradient norm/value clipping, OneCycleLR, CosineAnnealing, ReduceLrOnPlateau, StepLR, and ExponentialLR.

### `func clipGradNorm(params: List<Tensor>, maxNorm: float) -> float`

Clip the global L2 norm of parameter gradients in place when it exceeds maxNorm.

Parameters:

- `params`: List of trainable Tensor parameters.
- `maxNorm`: Maximum allowed L2 gradient norm.

Returns: Unclipped global L2 gradient norm before scaling.

```up
import up.ml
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

#### `SgdOptimizer.init(params: List<Tensor>, lr: float, momentum: float, weightDecay: float)`

Initialize an SgdOptimizer with velocity buffers matching each parameter tensor.

Parameters:

- `params`: Trainable parameter tensors.
- `lr`: Learning rate.
- `momentum`: Momentum factor in [0, 1).
- `weightDecay`: L2 weight decay coefficient.

#### `SgdOptimizer.zeroGrad() -> nil`

Reset gradient buffers of all managed parameters to zero.

#### `SgdOptimizer.step() -> nil`

Apply one SGD update step using accumulated gradients and momentum buffers.

### `class AdamWOptimizer`

AdamW optimizer with bias-corrected first and second moment estimates and decoupled weight decay.

#### `AdamWOptimizer.init(params: List<Tensor>, lr: float, beta1: float, beta2: float, eps: float, weightDecay: float)`

Initialize an AdamWOptimizer with zero-filled moment buffers for every parameter tensor.

Parameters:

- `params`: Trainable parameter tensors.
- `lr`: Learning rate.
- `beta1`: Exponential decay rate for the first moment estimate.
- `beta2`: Exponential decay rate for the second moment estimate.
- `eps`: Numerical stability constant added to the denominator.
- `weightDecay`: Decoupled weight decay coefficient.

#### `AdamWOptimizer.zeroGrad() -> nil`

Reset gradient buffers of all managed parameters to zero.

#### `AdamWOptimizer.step() -> nil`

Apply one bias-corrected AdamW parameter update step.

### `func cosineWarmupLr(step: int, warmupSteps: int, totalSteps: int, maxLr: float, minLr: float) -> float`

Compute the learning rate at a given step under linear warmup followed by cosine decay.

Parameters:

- `step`: Current zero-based optimization step.
- `warmupSteps`: Number of linear warmup steps.
- `totalSteps`: Total scheduled training steps.
- `maxLr`: Peak learning rate reached at the end of warmup.
- `minLr`: Floor learning rate reached at totalSteps.

Returns: Scheduled learning rate for step.

```up
import up.ml
func main() {
    lr = cosineWarmupLr(100, 50, 1000, 3e-4, 1e-5)
    print("lr=" + formatFloat(lr, 6))
}
```

### `class CosineAnnealingScheduler`

Stateful cosine annealing learning rate scheduler with optional linear warmup.

#### `CosineAnnealingScheduler.init(warmupSteps: int, totalSteps: int, maxLr: float, minLr: float)`

Initialize a CosineAnnealingScheduler starting at step 0.

Parameters:

- `warmupSteps`: Linear warmup duration in steps.
- `totalSteps`: Total optimization steps until minLr is reached.
- `maxLr`: Peak learning rate after warmup.
- `minLr`: Minimum floor learning rate.

#### `CosineAnnealingScheduler.step() -> float`

Advance the scheduler by one step and return the updated learning rate.

Returns: Learning rate for the current step.

#### `CosineAnnealingScheduler.stepAdamW(opt: AdamWOptimizer) -> float`

Apply the next scheduled learning rate directly to an AdamWOptimizer.

Parameters:

- `opt`: Target AdamWOptimizer instance.

Returns: Updated learning rate applied to opt.

### `class StepLrScheduler`

Step-decay learning rate scheduler that multiplies the base rate by gamma every stepSize epochs.

#### `StepLrScheduler.init(baseLr: float, stepSize: int, gamma: float)`

Initialize a StepLrScheduler with multiplicative decay factor gamma.

Parameters:

- `baseLr`: Initial learning rate at epoch 0.
- `stepSize`: Number of epochs between decay events.
- `gamma`: Multiplicative decay factor in (0, 1].

#### `StepLrScheduler.step() -> float`

Return the learning rate for the current epoch and increment the epoch counter.

Returns: Decayed learning rate.

### `func clipGradValue(params: List<Tensor>, clipValue: float) -> int`

Clamp every element of parameter gradients into [-clipValue, +clipValue] in place (PyTorch clip_grad_value_).

Parameters:

- `params`: List of trainable Tensor parameters.
- `clipValue`: Positive upper bound on each scalar gradient magnitude.

Returns: Total number of gradient elements clamped.

### `class RmsPropOptimizer`

RMSprop optimizer with exponential moving average of squared gradients, optional momentum, and weight decay.

#### `RmsPropOptimizer.init(params: List<Tensor>, lr: float, alpha: float = 0.99, eps: float = 1e-8, momentum: float = 0.0, weightDecay: float = 0.0)`

Initialize an RmsPropOptimizer with zeroed squared-gradient and momentum buffers.

Parameters:

- `params`: Trainable parameter tensors.
- `lr`: Learning rate.
- `alpha`: Smoothing constant in [0, 1) (typically 0.99).
- `eps`: Stability constant added to the denominator.
- `momentum`: Momentum factor in [0, 1).
- `weightDecay`: L2 weight decay coefficient.

#### `RmsPropOptimizer.zeroGrad() -> nil`

Reset gradient buffers of all managed parameters to zero.

#### `RmsPropOptimizer.step() -> nil`

Apply one RMSprop update step across all managed parameters.

### `class OneCycleLrScheduler`

OneCycleLR scheduler implementing super-convergence warmup from initialLr to maxLr followed by cosine annealing to minLr.

#### `OneCycleLrScheduler.init(maxLr: float, totalSteps: int, pctStart: float = 0.3, divFactor: float = 25.0, finalDivFactor: float = 1000.0)`

Initialize a OneCycleLrScheduler (PyTorch OneCycleLR parity).

Parameters:

- `maxLr`: Peak learning rate reached at pctStart * totalSteps.
- `totalSteps`: Total training steps in the cycle.
- `pctStart`: Fraction of totalSteps spent ramping up (typically 0.3).
- `divFactor`: Initial LR divisor (initialLr = maxLr / divFactor).
- `finalDivFactor`: Final LR divisor (minLr = initialLr / finalDivFactor).

#### `OneCycleLrScheduler.step() -> float`

Advance one step and return the scheduled OneCycle learning rate.

Returns: Current step learning rate.

#### `OneCycleLrScheduler.stepAdamW(opt: AdamWOptimizer) -> float`

Apply the next OneCycle learning rate to an AdamWOptimizer.

Parameters:

- `opt`: Target AdamWOptimizer instance.

Returns: Applied learning rate.

### `class ReduceLrOnPlateau`

Validation-driven learning rate scheduler that multiplies LR by factor when a monitored metric plateaus.

#### `ReduceLrOnPlateau.init(initialLr: float, factor: float = 0.5, patience: int = 3, minLr: float = 1e-6, minimize: bool = true)`

Initialize a ReduceLrOnPlateau scheduler (PyTorch ReduceLROnPlateau parity).

Parameters:

- `initialLr`: Starting learning rate.
- `factor`: Multiplicative LR reduction factor in (0, 1).
- `patience`: Number of non-improving epochs before reducing LR.
- `minLr`: Lower bound floor for the learning rate.
- `minimize`: True when lower metric values are better (for example validation loss).

#### `ReduceLrOnPlateau.observe(metric: float) -> float`

Observe the latest validation metric and decay the learning rate if no improvement occurs for patience epochs.

Parameters:

- `metric`: Latest monitored validation metric.

Returns: Current (possibly reduced) learning rate.

### `class ExponentialLrScheduler`

Exponential decay learning rate scheduler multiplying lr by gamma every step.

#### `ExponentialLrScheduler.init(baseLr: float, gamma: float)`

Initialize an ExponentialLrScheduler (PyTorch ExponentialLR parity).

Parameters:

- `baseLr`: Starting learning rate at step 0.
- `gamma`: Multiplicative decay factor applied per step.

#### `ExponentialLrScheduler.step() -> float`

Advance by one step and return baseLr * gamma^step.

Returns: Decayed learning rate.

## Training Utilities, Init & Checkpointing {#training}

Source: `src/training.up`. Xavier/Kaiming nn.init, finite-difference gradcheck, safetensors StateDict, EarlyStopping, ModelEma, AMP GradScaler, TensorDataset, WeightedRandomSampler, and StepProfiler.

### `func calculateFanInAndFanOut(t: Tensor) -> List<int>`

Compute (fanIn, fanOut) for a weight tensor following PyTorch torch.nn.init._calculate_fan_in_and_fan_out.

Parameters:

- `t`: Target parameter tensor of rank >= 1.

Returns: Two-element list [fanIn, fanOut].

### `func initXavierUniform(eng: AutogradEngine, t: Tensor, gain: float = 1.0) -> nil`

Fill tensor in place with Xavier (Glorot) uniform values U(-a, a), where a = gain * sqrt(6 / (fanIn + fanOut)).

Parameters:

- `eng`: AutogradEngine providing deterministic PRNG state.
- `t`: Target tensor to initialize in place.
- `gain`: Activation gain factor (1.0 for linear/sigmoid, sqrt(2) for ReLU, 5/3 for tanh).

### `func initXavierNormal(eng: AutogradEngine, t: Tensor, gain: float = 1.0) -> nil`

Fill tensor in place with Xavier (Glorot) normal values N(0, std^2), where std = gain * sqrt(2 / (fanIn + fanOut)).

Parameters:

- `eng`: AutogradEngine providing deterministic PRNG state.
- `t`: Target tensor to initialize in place.
- `gain`: Activation gain factor.

### `func initKaimingUniform(eng: AutogradEngine, t: Tensor, negativeSlope: float = 0.0) -> nil`

Fill tensor in place with Kaiming (He) uniform values U(-b, b), where b = sqrt(6 / ((1 + a^2) * fanIn)).

Parameters:

- `eng`: AutogradEngine providing deterministic PRNG state.
- `t`: Target tensor to initialize in place.
- `negativeSlope`: Negative slope a of the following LeakyReLU (0.0 for standard ReLU).

### `func initKaimingNormal(eng: AutogradEngine, t: Tensor, negativeSlope: float = 0.0) -> nil`

Fill tensor in place with Kaiming (He) normal values N(0, std^2), where std = sqrt(2 / ((1 + a^2) * fanIn)).

Parameters:

- `eng`: AutogradEngine providing deterministic PRNG state.
- `t`: Target tensor to initialize in place.
- `negativeSlope`: Negative slope a of the following LeakyReLU (0.0 for standard ReLU).

### `func initConstant(t: Tensor, value: float) -> nil`

Fill every element of tensor t in place with a constant scalar value.

Parameters:

- `t`: Target tensor to initialize in place.
- `value`: Scalar fill value.

### `class GradCheckReport`

Result summary returned by numericalGradCheck comparing analytical autograd against central finite differences.

#### `GradCheckReport.init(passed: bool, maxAbsError: float, maxRelError: float, checkedElements: int)`

Initialize a GradCheckReport.

Parameters:

- `passed`: True when every element satisfies the absolute/relative tolerance.
- `maxAbsError`: Maximum absolute difference |grad_analytic - grad_numeric|.
- `maxRelError`: Maximum relative difference across all checked elements.
- `checkedElements`: Number of scalar input elements verified.

### `func numericalGradCheck(`

Verify analytical autograd gradients against central finite differences (f(x+eps) - f(x-eps)) / (2*eps), matching PyTorch torch.autograd.gradcheck.

Parameters:

- `eng`: AutogradEngine used for forward and backward passes.
- `input`: Leaf input tensor with requiresGrad=true.
- `lossFn`: Scalar loss closure accepting (eng, input) and returning a [1] scalar loss Tensor.
- `eps`: Finite-difference perturbation step (default 1e-4).
- `tol`: Maximum allowed error tolerance (default 1e-3).

Returns: GradCheckReport containing pass status and maximum absolute/relative errors.

### `class StateDict`

Named parameter registry providing PyTorch state_dict save/load semantics backed by standard safetensors files.

#### `StateDict.init()`

Initialize an empty StateDict registry.

#### `StateDict.set(name: str, t: Tensor) -> nil`

Register or overwrite a named parameter tensor in this StateDict.

Parameters:

- `name`: Canonical parameter key (for example "fc1.weight").
- `t`: Parameter tensor reference.

#### `StateDict.has(name: str) -> bool`

Return true when key exists in this StateDict.

Parameters:

- `name`: Parameter key name.

Returns: True if registered.

#### `StateDict.keys() -> List<str>`

Return a copy of all registered parameter key names.

Returns: List of parameter names in insertion order.

#### `StateDict.saveSafetensors(path: str) -> int`

Save all registered tensors to a standard F32 .safetensors file.

Parameters:

- `path`: Destination .safetensors file path.

Returns: Number of bytes written to disk.

#### `StateDict.loadSafetensors(path: str) -> int`

Load matching tensor data from a .safetensors checkpoint in place into registered tensors.

Parameters:

- `path`: Source .safetensors file path.

Returns: Number of tensors restored.

### `class EarlyStopping`

Early stopping monitor that halts training after patience consecutive epochs without validation improvement.

#### `EarlyStopping.init(patience: int = 5, minDelta: float = 0.0, minimize: bool = true)`

Initialize an EarlyStopping monitor.

Parameters:

- `patience`: Number of non-improving epochs allowed before stopping.
- `minDelta`: Minimum improvement required to reset the patience counter.
- `minimize`: True when smaller metric values are better (for example validation loss).

#### `EarlyStopping.observe(score: float) -> bool`

Observe the latest validation score and return true if training should stop.

Parameters:

- `score`: Current epoch validation metric.

Returns: True when patience has been exhausted.

### `class ModelEma`

Exponential Moving Average (EMA) shadow weights tracker for smoother evaluation and distillation.

#### `ModelEma.init(params: List<Tensor>, decay: float = 0.995)`

Initialize ModelEma shadow buffers by cloning the current parameter values.

Parameters:

- `params`: List of trainable model parameter tensors.
- `decay`: Exponential decay factor in (0, 1) (typically 0.99 to 0.9999).

#### `ModelEma.update(params: List<Tensor>) -> nil`

Update EMA shadow weights: shadow = decay * shadow + (1 - decay) * param.

Parameters:

- `params`: Trainable model parameter tensors matching init order.

#### `ModelEma.applyTo(params: List<Tensor>) -> nil`

Swap EMA shadow weights into params for evaluation while saving originals in backup.

Parameters:

- `params`: Target model parameter tensors.

#### `ModelEma.restore(params: List<Tensor>) -> nil`

Restore original training weights previously saved by applyTo.

Parameters:

- `params`: Target model parameter tensors.

### `class GradScaler`

Dynamic loss scaler for Automatic Mixed Precision (AMP) training (PyTorch torch.amp.GradScaler parity).

#### `GradScaler.init(initScale: float = 65536.0, growthFactor: float = 2.0, backoffFactor: float = 0.5, growthInterval: int = 2000)`

Initialize a GradScaler with dynamic overflow backoff and periodic scale growth.

Parameters:

- `initScale`: Initial multiplicative loss scale (for example 65536.0).
- `growthFactor`: Multiplier applied after growthInterval overflow-free steps.
- `backoffFactor`: Multiplier applied when non-finite or overflowing gradients occur.
- `growthInterval`: Consecutive clean steps required before growing scale.

#### `GradScaler.scaleLoss(eng: AutogradEngine, loss: Tensor) -> Tensor`

Multiply a scalar loss tensor by the current dynamic scale factor on the autograd tape.

Parameters:

- `eng`: AutogradEngine instance.
- `loss`: Unscaled scalar loss tensor.

Returns: Scaled scalar loss tensor ready for eng.backward.

#### `GradScaler.unscaleAndCheck(params: List<Tensor>) -> bool`

Unscale parameter gradients by 1/scale and check for NaN/Inf overflow.

Parameters:

- `params`: Trainable parameter tensors after backward.

Returns: True when gradients are finite and safe for opt.step(); false if step should be skipped.

#### `GradScaler.update(stepValid: bool) -> nil`

Update the dynamic loss scale factor based on whether the step was finite.

Parameters:

- `stepValid`: True if unscaleAndCheck reported finite gradients; false on overflow.

### `class TensorDataset`

Paired feature/target tensor dataset supporting indexed mini-batch slicing (PyTorch TensorDataset parity).

#### `TensorDataset.init(features: List<List<float>>, targets: List<List<float>>)`

Initialize a TensorDataset from row-aligned feature and target sample lists.

Parameters:

- `features`: Feature rows of shape [numSamples, featureDim].
- `targets`: Target rows of shape [numSamples, targetDim].

#### `TensorDataset.size() -> int`

Return total number of samples in the dataset.

Returns: Sample count.

#### `TensorDataset.batchFeatures(eng: AutogradEngine, indices: List<int>) -> Tensor`

Materialize a mini-batch of feature rows into a 2D Tensor.

Parameters:

- `eng`: AutogradEngine used to allocate the tensor.
- `indices`: Sample indices to collate.

Returns: 2D feature Tensor of shape [len(indices), featureDim].

#### `TensorDataset.batchTargets(eng: AutogradEngine, indices: List<int>) -> Tensor`

Materialize a mini-batch of target rows into a 2D Tensor.

Parameters:

- `eng`: AutogradEngine used to allocate the tensor.
- `indices`: Sample indices to collate.

Returns: 2D target Tensor of shape [len(indices), targetDim].

### `class WeightedRandomSampler`

Multinomial sampler drawing dataset indices proportional to per-sample weights (PyTorch WeightedRandomSampler parity).

#### `WeightedRandomSampler.init(weights: List<float>, seed: int = 42)`

Initialize a WeightedRandomSampler from non-negative per-sample weights.

Parameters:

- `weights`: Positive sampling weights for each sample.
- `seed`: Deterministic PRNG seed.

#### `WeightedRandomSampler.sample(numSamples: int) -> List<int>`

Draw numSamples indices with replacement according to the normalized weight CDF.

Parameters:

- `numSamples`: Number of indices to draw.

Returns: Sampled dataset indices.

### `class StepProfiler`

Lightweight per-phase training profiler recording cumulative milliseconds and call counts (PyTorch torch.profiler style).

#### `StepProfiler.init()`

Initialize an empty StepProfiler.

#### `StepProfiler.slotOf(name: str) -> int`

Find or create the index slot for a named profiling phase.

Parameters:

- `name`: Phase label (for example "forward", "backward", "optim").

Returns: Internal slot index.

#### `StepProfiler.begin(name: str) -> nil`

Mark the start timestamp of a named phase.

Parameters:

- `name`: Phase label.

#### `StepProfiler.end(name: str) -> int`

Mark the end timestamp of a named phase and accumulate elapsed milliseconds.

Parameters:

- `name`: Phase label previously passed to begin.

Returns: Elapsed milliseconds for this call.

#### `StepProfiler.totalMs(name: str) -> int`

Return total accumulated milliseconds for a named phase.

Parameters:

- `name`: Phase label.

Returns: Total milliseconds recorded.

#### `StepProfiler.report() -> str`

Render a compact tabular timing summary across all recorded phases.

Returns: Multi-line profiling summary string.

## LLM Inference {#llm}

Source: `src/llm.up`. Llama, Qwen2/2.5/3, and Gemma2/3 decoder architectures with RoPE, GQA, SwiGLU/GeGLU, KV-Cache, and BF16 runner.

### `class LlmConfig`

Hyperparameter configuration for Llama, Qwen2/2.5/3, and Gemma2/3 transformer models.

#### `LlmConfig.init(arch: str, vocabSize: int, hiddenSize: int, intermediateSize: int, numLayers: int, numHeads: int, numKvHeads: int)`

Construct an LlmConfig with core transformer dimensions and architecture defaults.

Parameters:

- `arch`: Architecture family name ("llama", "qwen2", "qwen3", or "gemma3").
- `vocabSize`: Vocabulary size.
- `hiddenSize`: Transformer residual stream dimension.
- `intermediateSize`: MLP gate/up intermediate dimension.
- `numLayers`: Number of transformer decoder layers.
- `numHeads`: Number of query attention heads.
- `numKvHeads`: Number of key/value heads for Grouped-Query Attention.

### `func llamaConfig(vocab: int, hidden: int, inter: int, layers: int, heads: int, kvHeads: int) -> LlmConfig`

Build a Llama 3 style LlmConfig with RoPE theta 500000 and SwiGLU MLP.

Parameters:

- `vocab`: Vocabulary size.
- `hidden`: Hidden dimension.
- `inter`: MLP intermediate dimension.
- `layers`: Number of decoder layers.
- `heads`: Number of query heads.
- `kvHeads`: Number of key/value heads.

Returns: Configured Llama LlmConfig.

### `func qwenConfig(vocab: int, hidden: int, inter: int, layers: int, heads: int, kvHeads: int, isQwen3: bool) -> LlmConfig`

Build a Qwen2/2.5 or Qwen3 LlmConfig with QKV bias (Qwen2) or QK-Norm (Qwen3).

Parameters:

- `vocab`: Vocabulary size.
- `hidden`: Hidden dimension.
- `inter`: MLP intermediate dimension.
- `layers`: Number of decoder layers.
- `heads`: Number of query heads.
- `kvHeads`: Number of key/value heads.
- `isQwen3`: True for Qwen3 (QK-Norm, no QKV bias); false for Qwen2/2.5.

Returns: Configured Qwen LlmConfig.

### `func gemmaConfig(vocab: int, hidden: int, inter: int, layers: int, heads: int, kvHeads: int) -> LlmConfig`

Build a Gemma 3 LlmConfig with GeGLU MLP, +1 RMSNorm, embedding scaling, and post-norms.

Parameters:

- `vocab`: Vocabulary size.
- `hidden`: Hidden dimension.
- `inter`: MLP intermediate dimension.
- `layers`: Number of decoder layers.
- `heads`: Number of query heads.
- `kvHeads`: Number of key/value heads.

Returns: Configured Gemma LlmConfig.

### `func loadLlmConfig(path: str) -> LlmConfig`

Parse a HuggingFace config.json file into an architecture-aware LlmConfig.

Parameters:

- `path`: Filesystem path to config.json.

Returns: Parsed LlmConfig.

### `func rmsNormVec(x: List<float>, w: List<float>, eps: float, plusOne: bool) -> List<float>`

Apply RMSNorm to a single hidden vector x with optional Gemma (1 + w) scaling.

Parameters:

- `x`: Input activation vector.
- `w`: Normalization scale weights.
- `eps`: Numerical stability epsilon.
- `plusOne`: When true, multiply by (1 + w) as in Gemma models.

Returns: Normalized vector.

### `func linearVec(w: List<float>, x: List<float>, outDim: int, inDim: int, bias: List<float>) -> List<float>`

Compute a 4 way unrolled FP32 matrix-vector product W * x + bias.

Parameters:

- `w`: Row-major weight matrix of size outDim * inDim.
- `x`: Input vector of length inDim.
- `outDim`: Output vector length.
- `inDim`: Input vector length.
- `bias`: Optional bias vector of length outDim (empty for no bias).

Returns: Output vector of length outDim.

### `func applyRopeInPlace(vec: List<float>, numHeads: int, headDim: int, pos: int, theta: float) -> nil`

Apply Rotary Positional Embeddings (RoPE) in place across all attention heads.

Parameters:

- `vec`: Flat query or key vector of length numHeads * headDim.
- `numHeads`: Number of heads packed in vec.
- `headDim`: Per-head dimension.
- `pos`: Sequence position index.
- `theta`: RoPE frequency base.

### `class LlmLayer`

Single FP32 decoder transformer layer holding attention, MLP, and normalization weights.

#### `LlmLayer.init(cfg: LlmConfig, seed: int)`

Initialize an LlmLayer with deterministic weights matching cfg.

Parameters:

- `cfg`: Model LlmConfig.
- `seed`: Deterministic weight initialization seed.

### `func llmInitWeights(n: int, seed: int) -> List<float>`

Generate n deterministic small-magnitude floating-point weights from seed.

Parameters:

- `n`: Number of weights to generate.
- `seed`: PRNG seed.

Returns: Initialized weight buffer.

### `class KvCache`

Per-layer key and value cache storing past attention states for autoregressive decoding.

#### `KvCache.init(numLayers: int)`

Allocate empty key and value caches for numLayers transformer layers.

Parameters:

- `numLayers`: Number of decoder layers.

#### `KvCache.seqLen() -> int`

Return the number of cached token positions currently stored in layer 0.

Returns: Cached sequence length.

### `class LlmModel`

Full FP32 autoregressive decoder model supporting Llama, Qwen, and Gemma architectures.

#### `LlmModel.init(cfg: LlmConfig, dev: Device, seed: int)`

Construct an LlmModel with deterministic initialized weights on dev.

Parameters:

- `cfg`: Architecture configuration.
- `dev`: Target Device descriptor.
- `seed`: Deterministic initialization seed.

#### `LlmModel.forwardToken(tokenId: int, pos: int, cache: KvCache) -> List<float>`

Run one autoregressive forward step for tokenId at position pos and return vocabulary logits.

Parameters:

- `tokenId`: Input token ID.
- `pos`: Zero-based sequence position.
- `cache`: Mutable KvCache updated in place.

Returns: Output logits of length vocabSize.

### `func loadLlmFromSafetensors(modelDir: str, dev: Device) -> LlmModel`

Load a full FP32 LlmModel from a HuggingFace directory containing config.json and model.safetensors.

Parameters:

- `modelDir`: Directory containing model files.
- `dev`: Target Device descriptor.

Returns: Loaded LlmModel.

### `func sampleGreedy(logits: List<float>) -> int`

Select the token ID with the highest logit value (argmax).

Parameters:

- `logits`: Vocabulary logit vector.

Returns: Argmax token ID.

### `func llmGenerateGreedy(model: LlmModel, promptIds: List<int>, maxNewTokens: int) -> List<int>`

Prefill promptIds and autoregressively decode up to maxNewTokens using greedy sampling.

Parameters:

- `model`: Target LlmModel.
- `promptIds`: Prompt token IDs.
- `maxNewTokens`: Maximum number of new tokens to generate.

Returns: Generated token IDs.

### `func sampleTopKTopP(logits: List<float>, temperature: float, topK: int, topP: float, seed: int) -> int`

Sample a token ID using temperature scaling, top-k truncation, and top-p nucleus filtering.

Parameters:

- `logits`: Unnormalized vocabulary logits.
- `temperature`: Sampling temperature (values <= 1e-4 fall back to greedy argmax).
- `topK`: Maximum number of highest-probability tokens retained (<= 0 disables top-k).
- `topP`: Cumulative probability threshold in (0, 1] for nucleus filtering.
- `seed`: Deterministic PRNG seed for reproducible sampling.

Returns: Selected vocabulary token ID.

### `func llmGenerateSampled(model: LlmModel, promptIds: List<int>, maxNewTokens: int, temperature: float, topK: int, topP: float, seed: int) -> List<int>`

Prefill promptIds and generate up to maxNewTokens using temperature, top-k, and top-p sampling.

Parameters:

- `model`: Target LlmModel.
- `promptIds`: Prompt token IDs.
- `maxNewTokens`: Maximum number of tokens to generate.
- `temperature`: Sampling temperature.
- `topK`: Maximum candidate tokens retained per step.
- `topP`: Cumulative nucleus probability threshold.
- `seed`: Base PRNG seed incremented per decode step.

Returns: Generated token IDs.

### `func buildBf16Lut() -> List<float>`

Precompute a 65536 entry BF16-to-float lookup table for fast packed matvec execution.

Returns: Lookup table mapping 16 bit BF16 integers to float values.

### `func rawMatvec(wBytes: Bytes, isBf16: bool, lut: List<float>, x: List<float>, outDim: int, inDim: int, bias: List<float>) -> List<float>`

Compute a matrix-vector product directly over raw BF16 or F32 weight bytes.

Parameters:

- `wBytes`: Packed weight byte buffer.
- `isBf16`: True if wBytes stores BF16 values; false for F32.
- `lut`: Precomputed BF16 lookup table from buildBf16Lut.
- `x`: Input activation vector.
- `outDim`: Output dimension.
- `inDim`: Input dimension.
- `bias`: Optional bias vector.

Returns: Output vector of length outDim.

### `class CompactLlmLayer`

Memory-compact transformer layer keeping projection weights in raw BF16 or F32 Bytes.

#### `CompactLlmLayer.init(inNorm: List<float>, postAttnNorm: List<float>, preFfnNorm: List<float>, postFfnNorm: List<float>, wq: Bytes, bq: List<float>, wk: Bytes, bk: List<float>, wv: Bytes, bv: List<float>, wo: Bytes, qNorm: List<float>, kNorm: List<float>, wGate: Bytes, wUp: Bytes, wDown: Bytes)`

Construct a CompactLlmLayer from preloaded norm vectors and packed projection Bytes.

Parameters:

- `inNorm`: Input RMSNorm weights.
- `postAttnNorm`: Post-attention RMSNorm weights (Gemma).
- `preFfnNorm`: Pre-FFN RMSNorm weights.
- `postFfnNorm`: Post-FFN RMSNorm weights (Gemma).
- `wq`: Packed query projection weights.
- `bq`: Optional query bias.
- `wk`: Packed key projection weights.
- `bk`: Optional key bias.
- `wv`: Packed value projection weights.
- `bv`: Optional value bias.
- `wo`: Packed output projection weights.
- `qNorm`: Optional per-head query RMSNorm weights.
- `kNorm`: Optional per-head key RMSNorm weights.
- `wGate`: Packed MLP gate projection weights.
- `wUp`: Packed MLP up projection weights.
- `wDown`: Packed MLP down projection weights.

### `class CompactLlmModel`

Production BF16/F32 packed LLM runner minimizing RAM footprint on large HuggingFace checkpoints.

#### `CompactLlmModel.init(cfg: LlmConfig, dev: Device, isBf16: bool, embedBytes: Bytes, finalNorm: List<float>, lmHeadBytes: Bytes, hasLmHead: bool, layers: List<CompactLlmLayer>)`

Construct a CompactLlmModel from packed embedding, head, and layer buffers.

Parameters:

- `cfg`: Architecture configuration.
- `dev`: Target Device descriptor.
- `isBf16`: True when packed buffers use BF16 encoding.
- `embedBytes`: Packed token embedding matrix bytes.
- `finalNorm`: Final RMSNorm weight vector.
- `lmHeadBytes`: Packed LM head bytes when embeddings are untied.
- `hasLmHead`: True when lmHeadBytes is populated.
- `layers`: Decoder layer list.

#### `CompactLlmModel.forwardToken(tokenId: int, pos: int, cache: KvCache) -> List<float>`

Run one autoregressive forward step for tokenId at position pos and return vocabulary logits.

Parameters:

- `tokenId`: Input token ID.
- `pos`: Zero-based sequence position.
- `cache`: Mutable KvCache updated in place.

Returns: Output logits of length vocabSize.

### `func loadCompactLlm(modelDir: str, dev: Device) -> CompactLlmModel`

Load a memory-compact BF16/F32 model from a HuggingFace directory.

Parameters:

- `modelDir`: Directory containing config.json and model.safetensors.
- `dev`: Target Device descriptor.

Returns: Loaded CompactLlmModel.

### `func compactGenerateGreedy(model: CompactLlmModel, promptIds: List<int>, maxNewTokens: int) -> List<int>`

Prefill promptIds and autoregressively generate up to maxNewTokens on a CompactLlmModel.

Parameters:

- `model`: Target CompactLlmModel.
- `promptIds`: Prompt token IDs.
- `maxNewTokens`: Maximum number of tokens to generate.

Returns: Generated token IDs.

## Weights & Tokenizers {#weights}

Source: `src/weights.up`. HuggingFace safetensors (F32/F16/BF16), GGUF v2/v3 headers, and linear-time tokenizer.json BPE/SentencePiece engine.

### `func bf16BitsToFloat(bits: int) -> float`

Convert an unsigned 16 bit bfloat16 bit pattern into an IEEE 754 float value.

Parameters:

- `bits`: Raw 16 bit BF16 integer representation.

Returns: Decoded floating-point value.

### `func f16BitsToFloat(bits: int) -> float`

Convert an unsigned 16 bit IEEE 754 float16 bit pattern into a float value.

Parameters:

- `bits`: Raw 16 bit FP16 integer representation.

Returns: Decoded floating-point value.

### `class SafetensorEntry`

Metadata entry for a single tensor stored inside a safetensors archive.

#### `SafetensorEntry.init(name: str, dtype: str, shape: List<int>, startOff: int, endOff: int)`

Construct a SafetensorEntry describing a tensor's dtype, shape, and byte range.

Parameters:

- `name`: Tensor key name.
- `dtype`: Element dtype string such as "F32", "BF16", "F16", or "F64".
- `shape`: Tensor dimensions.
- `startOff`: Byte offset relative to the payload section start.
- `endOff`: Exclusive end byte offset relative to the payload section start.

### `class SafetensorsFile`

Random-access reader for HuggingFace safetensors archives supporting F32, F64, F16, and BF16.

#### `SafetensorsFile.init(path: str)`

Open a safetensors file and parse its JSON tensor index without loading weight payloads.

Parameters:

- `path`: Filesystem path to the .safetensors archive.

#### `SafetensorsFile.has(name: str) -> bool`

Check whether a tensor key exists in the archive header.

Parameters:

- `name`: Tensor key name.

Returns: True if present.

#### `SafetensorsFile.dtypeOf(name: str) -> str`

Return the dtype string of a tensor key, or an empty string if absent.

Parameters:

- `name`: Tensor key name.

Returns: Dtype string such as "BF16" or "F32".

#### `SafetensorsFile.loadTensorBytes(name: str) -> Bytes`

Read the raw uninterpreted byte slice for a tensor directly from disk.

Parameters:

- `name`: Tensor key name.

Returns: Raw tensor payload bytes.

#### `SafetensorsFile.loadTensorData(name: str) -> List<float>`

Load and decode a tensor payload into a flat List<float>.

Parameters:

- `name`: Tensor key name.

Returns: Decoded floating-point tensor elements.

#### `SafetensorsFile.loadTensorRow(name: str, rowIdx: int, rowWidth: int) -> List<float>`

Stream and decode a single row from a 2D tensor without loading the entire table into RAM.

Parameters:

- `name`: Tensor key name (for example, an embedding matrix).
- `rowIdx`: Zero-based row index to read.
- `rowWidth`: Number of elements per row.

Returns: Decoded row values as List<float>.

### `func saveSafetensorsF32(path: str, names: List<str>, shapes: List<List<int>>, datas: List<List<float>>) -> int`

Serialize a collection of F32 tensors into a standard HuggingFace safetensors file.

Parameters:

- `path`: Destination file path.
- `names`: Tensor key names.
- `shapes`: Shape lists matching names.
- `datas`: Flat float buffers matching names.

Returns: Number of bytes written to disk.

### `class GgufHeader`

Parsed binary header of a GGUF v2 or v3 model file.

#### `GgufHeader.init(v: int, tc: int, kv: int)`

Construct a GgufHeader with format version, tensor count, and metadata KV count.

Parameters:

- `v`: GGUF format version number.
- `tc`: Number of tensors in the archive.
- `kv`: Number of metadata key-value entries.

### `func parseGgufHeader(data: Bytes) -> GgufHeader`

Parse and validate the 24 byte header prefix of a GGUF binary buffer.

Parameters:

- `data`: Raw bytes starting at byte 0 of a GGUF file.

Returns: Parsed GgufHeader instance.

### `func buildGgufHeaderBytes(version: int, tensorCount: int, kvCount: int) -> Bytes`

Build a valid 24 byte GGUF binary header buffer.

Parameters:

- `version`: GGUF format version (for example, 3).
- `tensorCount`: Number of tensors declared in the file.
- `kvCount`: Number of metadata KV pairs declared in the file.

Returns: 24 byte GGUF header buffer.

### `class HfTokenizer`

Subword tokenizer compatible with HuggingFace BPE and SentencePiece vocabularies.

#### `HfTokenizer.init()`

Initialize an empty HfTokenizer with default BOS/EOS IDs and GPT-2 space marker.

#### `HfTokenizer.addToken(tok: str, id: int) -> nil`

Register a token string and its integer ID in both forward and reverse lookup maps.

Parameters:

- `tok`: Subword token string.
- `id`: Non-negative integer token ID.

#### `HfTokenizer.encode(text: str) -> List<int>`

Encode UTF-8 text into a sequence of integer token IDs via greedy longest-match.

Parameters:

- `text`: Input text string.

Returns: List of integer token IDs.

#### `HfTokenizer.decode(ids: List<int>) -> str`

Decode a list of integer token IDs back into readable UTF-8 text.

Parameters:

- `ids`: Sequence of token IDs.

Returns: Reconstructed text string.

### `func jsonUnescapeSimple(raw: str) -> str`

Unescape basic JSON string escape sequences including \uXXXX UTF-8 code points.

Parameters:

- `raw`: Raw JSON string contents without surrounding quotes.

Returns: Unescaped UTF-8 string.

### `func loadHfTokenizer(path: str) -> HfTokenizer`

Stream-parse a HuggingFace tokenizer.json file into an HfTokenizer instance.

Parameters:

- `path`: Filesystem path to tokenizer.json.

Returns: Populated HfTokenizer with auto-detected BPE or SentencePiece space prefix.

## Model Hub {#hub}

Source: `src/hub/mod.up`. Unified external model hub entry point supporting HuggingFace Hub and Kaggle Models.

### `func supportedHubProviders() -> List<str>`

Return the list of supported external model hub provider identifiers.

Returns: Provider names supported by up.ml.hub ("huggingface" and "kaggle").

## HuggingFace Hub {#hub-huggingface}

Source: `src/hub/huggingface.up`. External HuggingFace Hub URL resolution, local snapshot caching, HF_TOKEN auth, and open-weight LLM loaders.

### `func hfShellQuote(s: str) -> str`

Shell-quote a string safely for POSIX or Windows curl invocations.

Parameters:

- `s`: Raw string argument.

Returns: Escaped shell-quoted argument.

### `func hfDefaultCacheDir() -> str`

Resolve the default local cache root for HuggingFace Hub snapshots.

Returns: Absolute or user-relative directory path for cached HF models.

### `func hfDefaultEndpoint() -> str`

Resolve the HuggingFace Hub endpoint URL, honoring the HF_ENDPOINT environment variable.

Returns: Base endpoint URL without trailing slash.

### `func hfSanitizeRepoId(repoId: str) -> str`

Sanitize a HuggingFace repository ID into a filesystem-safe directory segment.

Parameters:

- `repoId`: Repository identifier such as "Qwen/Qwen2.5-0.5B-Instruct".

Returns: Directory-safe slug such as "Qwen--Qwen2.5-0.5B-Instruct".

### `func hfResolveUrl(repoId: str, filename: str, revision: str = "main", endpoint: str = "") -> str`

Build the direct HuggingFace Hub file download URL for a repository file.

Parameters:

- `repoId`: Repository identifier (for example, "HuggingFaceTB/SmolLM2-135M-Instruct").
- `filename`: Relative file path inside the repository (for example, "model.safetensors").
- `revision`: Git branch, tag, or commit SHA (defaults to "main").
- `endpoint`: Hub base URL (defaults to hfDefaultEndpoint()).

Returns: Direct HTTPS resolve URL.

```up
import up.ml.hub.huggingface
func main() {
    url = hfResolveUrl("Qwen/Qwen2.5-0.5B-Instruct", "config.json")
    print(url)
}
```

### `class HfRepoSpec`

Configuration descriptor for fetching and caching a HuggingFace Hub repository.

#### `HfRepoSpec.init(repoId: str, revision: str = "main", cacheDir: str = "", token: str = "", endpoint: str = "")`

Construct an HfRepoSpec with optional revision, cache root, endpoint, and auth token.

Parameters:

- `repoId`: HuggingFace model repository ID (owner/model).
- `revision`: Git revision such as "main" or a commit SHA.
- `cacheDir`: Local cache root directory (empty uses hfDefaultCacheDir()).
- `token`: Optional Bearer token (empty reads HF_TOKEN environment variable).
- `endpoint`: Optional Hub endpoint URL (empty uses hfDefaultEndpoint()).

#### `HfRepoSpec.snapshotDir() -> str`

Return the local snapshot directory for this repository and revision.

Returns: Local directory path where downloaded files are stored.

#### `HfRepoSpec.localFilePath(filename: str) -> str`

Return the local cached path for a single file inside this repository.

Parameters:

- `filename`: File path relative to the repository root.

Returns: Local filesystem path.

#### `HfRepoSpec.fileUrl(filename: str) -> str`

Build the direct download URL for a file in this repository.

Parameters:

- `filename`: File path relative to the repository root.

Returns: HTTPS URL.

### `class HfModelPreset`

Curated open-weight LLM preset descriptor pointing to an external HuggingFace repository.

#### `HfModelPreset.init(family: str, repoId: str, paramsLabel: str, notes: str)`

Construct a curated HuggingFace open-weight model preset.

Parameters:

- `family`: Architecture family ("llama", "qwen", or "gemma").
- `repoId`: HuggingFace repository ID.
- `paramsLabel`: Parameter scale label (for example, "135M", "0.5B", "270M").
- `notes`: Architectural notes.

### `func hfOpenWeightPresets() -> List<HfModelPreset>`

Return curated open-weight Llama, Qwen, and Gemma presets hosted on HuggingFace Hub.

Returns: List of HfModelPreset descriptors ready for external download.

### `func hfDownloadFile(spec: HfRepoSpec, filename: str, forceDownload: bool = false) -> str`

Download a single file from HuggingFace Hub into the local cache (or reuse cached copy if present).

Parameters:

- `spec`: Configured HfRepoSpec.
- `filename`: Relative file name in the repository.
- `forceDownload`: When true, re-downloads even if the cached file already exists.

Returns: Local cached file path.

### `func hfSnapshotDownload(spec: HfRepoSpec, filenames: List<str>, forceDownload: bool = false) -> str`

Download a snapshot of repository files into the local cache directory and return the directory path.

Parameters:

- `spec`: Configured HfRepoSpec.
- `filenames`: List of relative repository files to ensure exist locally.
- `forceDownload`: When true, re-downloads even if cached files already exist.

Returns: Local snapshot directory containing all requested files.

### `func hfDownloadLlm(repoId: str, revision: str = "main", cacheDir: str = "", token: str = "") -> str`

Download config.json, tokenizer.json, and model.safetensors for a HuggingFace LLM repository.

Parameters:

- `repoId`: HuggingFace model repository ID.
- `revision`: Git revision (defaults to "main").
- `cacheDir`: Optional local cache directory override.
- `token`: Optional HuggingFace access token.

Returns: Local directory path ready for loadCompactLlm and loadHfTokenizer.

### `func hfLoadCompactLlm(repoId: str, dev: Device, revision: str = "main", cacheDir: str = "", token: str = "") -> CompactLlmModel`

Download (or reuse cache for) a HuggingFace LLM and load it directly as a CompactLlmModel.

Parameters:

- `repoId`: HuggingFace model repository ID.
- `dev`: Target compute device.
- `revision`: Git revision (defaults to "main").
- `cacheDir`: Optional local cache directory override.
- `token`: Optional HuggingFace access token.

Returns: Loaded CompactLlmModel ready for compactGenerateGreedy.

### `func hfLoadTokenizer(repoId: str, revision: str = "main", cacheDir: str = "", token: str = "") -> HfTokenizer`

Download (or reuse cache for) a HuggingFace tokenizer.json and parse it into an HfTokenizer.

Parameters:

- `repoId`: HuggingFace model repository ID.
- `revision`: Git revision (defaults to "main").
- `cacheDir`: Optional local cache directory override.
- `token`: Optional HuggingFace access token.

Returns: Loaded HfTokenizer.

## Kaggle Models Hub {#hub-kaggle}

Source: `src/hub/kaggle.up`. External Kaggle Models handle parser, kaggle.json/env credential loader, archive extractor, and LLM loaders.

### `func kaggleDefaultCacheDir() -> str`

Resolve the default local cache directory for Kaggle Models downloads.

Returns: Directory path for cached Kaggle model variations.

### `class KaggleModelSpec`

Descriptor for a Kaggle Models handle (owner/modelSlug/framework/variation[/version]).

#### `KaggleModelSpec.init(owner: str, modelSlug: str, framework: str, variation: str, version: int = 1, cacheDir: str = "", username: str = "", apiKey: str = "")`

Construct a KaggleModelSpec with optional version, cache directory, and credentials.

Parameters:

- `owner`: Kaggle organization or username (for example, "google").
- `modelSlug`: Model slug (for example, "gemma-3").
- `framework`: Framework slug (for example, "transformers").
- `variation`: Variation slug (for example, "gemma-3-1b-it").
- `version`: Positive integer variation version (defaults to 1).
- `cacheDir`: Local cache root directory (empty uses kaggleDefaultCacheDir()).
- `username`: Optional Kaggle username (empty loads from KAGGLE_USERNAME or ~/.kaggle/kaggle.json).
- `apiKey`: Optional Kaggle API key (empty loads from KAGGLE_KEY or ~/.kaggle/kaggle.json).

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

- `handle`: Handle of the form "owner/model/framework/variation" or "owner/model/framework/variation/version".
- `cacheDir`: Optional local cache root override.

Returns: Parsed KaggleModelSpec.

```up
import up.ml.hub.kaggle
func main() {
    spec = parseKaggleHandle("google/gemma-3/transformers/gemma-3-1b-it")
    print(spec.downloadUrl())
}
```

### `func kaggleResolveCredentials(spec: KaggleModelSpec, credentialsPath: str = "") -> bool`

Populate missing username and apiKey on a KaggleModelSpec from env vars or a kaggle.json file.

Parameters:

- `spec`: Target KaggleModelSpec to populate in place.
- `credentialsPath`: Optional path to kaggle.json (defaults to ~/.kaggle/kaggle.json).

Returns: True when both username and apiKey are available.

### `class KaggleModelPreset`

Curated Kaggle Models open-weight LLM handle descriptor.

#### `KaggleModelPreset.init(family: str, handle: str, paramsLabel: str, notes: str)`

Construct a KaggleModelPreset.

Parameters:

- `family`: Architecture family ("gemma", "qwen", or "llama").
- `handle`: Kaggle Models handle.
- `paramsLabel`: Parameter scale label.
- `notes`: Usage notes.

### `func kaggleOpenWeightPresets() -> List<KaggleModelPreset>`

Return curated open-weight Gemma, Qwen, and Llama model handles hosted on Kaggle Models.

Returns: List of KaggleModelPreset entries.

### `func kaggleDownloadModel(spec: KaggleModelSpec, forceDownload: bool = false) -> str`

Download and extract a Kaggle model archive into the local cache directory (reusing cached files if present).

Parameters:

- `spec`: Configured KaggleModelSpec.
- `forceDownload`: When true, re-downloads even when config.json already exists locally.

Returns: Local directory path containing the extracted model files.

### `func kaggleLoadCompactLlm(handle: str, dev: Device, cacheDir: str = "") -> CompactLlmModel`

Download (or reuse cache for) a Kaggle LLM handle and load it directly as a CompactLlmModel.

Parameters:

- `handle`: Kaggle Models handle ("owner/model/framework/variation[/version]").
- `dev`: Target compute device.
- `cacheDir`: Optional local cache root override.

Returns: Loaded CompactLlmModel.

### `func kaggleLoadTokenizer(handle: str, cacheDir: str = "") -> HfTokenizer`

Download (or reuse cache for) a Kaggle LLM handle and load its HuggingFace tokenizer.json.

Parameters:

- `handle`: Kaggle Models handle.
- `cacheDir`: Optional local cache root override.

Returns: Loaded HfTokenizer.

## Fine-Tuning & LLM Alignment {#finetune}

Source: `src/finetune.up`. LoRA, DoRA, QLoRA, SFT masking, Reward Models, RLHF/PPO KL control, DPO/cDPO, IPO, KTO, ORPO, SimPO, CPO, DAPO, and Best-of-N.

### `class LoRALinear`

Low-Rank Adaptation wrapper around a frozen base weight matrix for parameter-efficient fine-tuning.

#### `LoRALinear.init(eng: AutogradEngine, baseWeight: Tensor, rank: int, alpha: float)`

Wrap a frozen base weight tensor with trainable low-rank matrices A and B.

Parameters:

- `eng`: AutogradEngine used to allocate adapter tensors.
- `baseWeight`: Frozen 2D base weight tensor of shape [inDim, outDim].
- `rank`: Low-rank bottleneck dimension r.
- `alpha`: Scaling numerator applied as alpha / rank.

#### `LoRALinear.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Compute x * W + (alpha / rank) * (x * A * B) while keeping the base weight frozen.

Parameters:

- `eng`: AutogradEngine recording the forward graph.
- `x`: Input activation tensor of shape [batch, inDim].

Returns: Output tensor of shape [batch, outDim].

#### `LoRALinear.trainableParams() -> List<Tensor>`

Return only the trainable LoRA adapter parameters [loraA, loraB].

Returns: List containing loraA and loraB.

#### `LoRALinear.mergeIntoBase() -> Tensor`

Fold the scaled low-rank delta into the base weight matrix for zero-overhead inference.

Returns: Merged weight tensor with requiresGrad set to false.

### `class DoRALinear`

Weight-Decomposed Low-Rank Adaptation (DoRA) decoupling column magnitude vector m from low-rank directional updates.

#### `DoRALinear.init(eng: AutogradEngine, baseWeight: Tensor, rank: int, alpha: float)`

Construct a DoRALinear wrapper initialized from the column norms of baseWeight.

Parameters:

- `eng`: AutogradEngine.
- `baseWeight`: Frozen 2D base weight tensor [inDim, outDim].
- `rank`: Low-rank dimension r.
- `alpha`: Scaling numerator.

#### `DoRALinear.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Forward pass applying DoRA directional column normalization followed by learned per-channel magnitude scaling.

Parameters:

- `eng`: AutogradEngine.
- `x`: Input activation tensor [batch, inDim].

Returns: Output tensor [batch, outDim].

#### `DoRALinear.trainableParams() -> List<Tensor>`

Return trainable DoRA parameters [loraA, loraB, magnitude].

Returns: List of trainable adapter tensors.

### `class QLoRALinear`

QLoRA linear layer keeping frozen base weights packed in 4-bit quantized storage with FP32 trainable LoRA adapters.

#### `QLoRALinear.init(eng: AutogradEngine, baseWeight: List<float>, inDim: int, outDim: int, rank: int, alpha: float, groupSize: int = 32)`

Quantize baseWeight to group-packed INT4 and attach trainable low-rank adapters A and B.

Parameters:

- `eng`: AutogradEngine.
- `baseWeight`: Row-major float weights of length outDim * inDim.
- `inDim`: Input feature dimension.
- `outDim`: Output feature dimension.
- `rank`: Low-rank dimension r.
- `alpha`: Adapter scaling factor.
- `groupSize`: INT4 quantization group size (defaults to 32).

#### `QLoRALinear.forward(eng: AutogradEngine, x: Tensor) -> Tensor`

Run frozen INT4 base matvec plus differentiable low-rank LoRA branch on x [batch, inDim].

Parameters:

- `eng`: AutogradEngine.
- `x`: Input activation tensor [batch, inDim].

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

- `eng`: AutogradEngine.
- `logits`: Model logits tensor of shape [seqLen, vocabSize].
- `targetIds`: Target token IDs of length seqLen (positions equal to ignoreIndex are masked out).
- `ignoreIndex`: Sentinel label ID excluded from loss (defaults to -100).

Returns: Scalar mean cross-entropy loss over unmasked assistant response tokens.

### `func alignSoftplus(x: float) -> float`

Numerically stable softplus log(1 + exp(x)).

Parameters:

- `x`: Scalar input.

Returns: Softplus value.

### `func alignSigmoid(x: float) -> float`

Numerically stable logistic sigmoid 1 / (1 + exp(-x)).

Parameters:

- `x`: Scalar input.

Returns: Sigmoid value in (0, 1).

### `func bradleyTerryRewardLoss(rChosen: float, rRejected: float, margin: float = 0.0) -> float`

Pairwise Bradley-Terry preference loss for RLHF Reward Model training: -log(sigmoid(rChosen - rRejected - margin)).

Parameters:

- `rChosen`: Predicted scalar reward for the preferred completion.
- `rRejected`: Predicted scalar reward for the dispreferred completion.
- `margin`: Optional additive preference margin (defaults to 0.0).

Returns: Non-negative scalar Bradley-Terry loss.

### `class RewardModelHead`

Scalar Reward Model projection head mapping final transformer hidden states to a preference reward score.

#### `RewardModelHead.init(eng: AutogradEngine, hiddenDim: int)`

Construct a RewardModelHead projecting hiddenDim features to a scalar reward.

Parameters:

- `eng`: AutogradEngine.
- `hiddenDim`: Backbone hidden dimension.

#### `RewardModelHead.score(eng: AutogradEngine, hidden: Tensor) -> Tensor`

Score a batch of pooled hidden representations [batch, hiddenDim] into rewards [batch, 1].

Parameters:

- `eng`: AutogradEngine.
- `hidden`: Pooled hidden state tensor [batch, hiddenDim].

Returns: Scalar reward tensor [batch, 1].

#### `RewardModelHead.params() -> List<Tensor>`

Return trainable reward head parameters [weight, bias].

Returns: List containing weight and bias tensors.

### `func dpoLossScalar(piChosenLogp: float, piRejectedLogp: float, refChosenLogp: float, refRejectedLogp: float, beta: float) -> float`

Compute the scalar Direct Preference Optimization (DPO) loss for a chosen/rejected log-probability pair.

Parameters:

- `piChosenLogp`: Policy log-probability on the preferred response.
- `piRejectedLogp`: Policy log-probability on the rejected response.
- `refChosenLogp`: Reference model log-probability on the preferred response.
- `refRejectedLogp`: Reference model log-probability on the rejected response.
- `beta`: KL penalty temperature coefficient.

Returns: Non-negative scalar DPO loss value.

```up
import up.ml
func main() {
    loss = dpoLossScalar(-1.2, -3.4, -1.5, -3.0, 0.1)
    print("loss=" + formatFloat(loss, 4))
}
```

### `func dpoBatchLoss(piChosen: List<float>, piRejected: List<float>, refChosen: List<float>, refRejected: List<float>, beta: float, labelSmoothing: float = 0.0) -> float`

Compute batch DPO / conservative cDPO loss with optional label smoothing over multiple preference pairs.

Parameters:

- `piChosen`: Policy log-probabilities on chosen completions.
- `piRejected`: Policy log-probabilities on rejected completions.
- `refChosen`: Reference log-probabilities on chosen completions.
- `refRejected`: Reference log-probabilities on rejected completions.
- `beta`: KL penalty temperature coefficient.
- `labelSmoothing`: Label smoothing epsilon in [0, 0.5) (0.0 = standard DPO, >0 = conservative cDPO).

Returns: Mean batch DPO/cDPO loss.

### `func ipoLossScalar(piChosenLogp: float, piRejectedLogp: float, refChosenLogp: float, refRejectedLogp: float, beta: float) -> float`

Compute Identity Preference Optimization (IPO, Azar et al.) squared margin loss resistant to DPO overfitting.

Parameters:

- `piChosenLogp`: Policy log-probability on chosen response.
- `piRejectedLogp`: Policy log-probability on rejected response.
- `refChosenLogp`: Reference log-probability on chosen response.
- `refRejectedLogp`: Reference log-probability on rejected response.
- `beta`: Regularization temperature (target margin is 1 / (2 * beta)).

Returns: Non-negative scalar IPO loss.

### `func ktoLossScalar(piLogp: float, refLogp: float, klEstimate: float, isDesirable: bool, beta: float = 0.1, lambdaD: float = 1.0, lambdaU: float = 1.0) -> float`

Compute Kahneman-Tversky Optimization (KTO, Ethayarajh et al.) loss from unpaired binary thumbs-up/down feedback.

Parameters:

- `piLogp`: Policy log-probability on the completion.
- `refLogp`: Reference log-probability on the completion.
- `klEstimate`: Running estimate of KL(pi || ref) across the batch (non-negative).
- `isDesirable`: True for positive (thumbs-up) feedback, false for undesirable (thumbs-down) feedback.
- `beta`: Inverse temperature controlling risk aversion.
- `lambdaD`: Desirable loss weight (defaults to 1.0).
- `lambdaU`: Undesirable loss weight (defaults to 1.0).

Returns: Non-negative scalar KTO loss.

### `func orpoLossScalar(sftNll: float, chosenAvgLogp: float, rejectedAvgLogp: float, lambdaOr: float = 0.1) -> float`

Compute Odds Ratio Preference Optimization (ORPO, Hong et al.) monolithic reference-free SFT + preference loss.

Parameters:

- `sftNll`: Supervised negative log-likelihood on the chosen response.
- `chosenAvgLogp`: Length-normalized average log-probability of the chosen response (negative).
- `rejectedAvgLogp`: Length-normalized average log-probability of the rejected response (negative).
- `lambdaOr`: Weight on the log-odds-ratio preference term (defaults to 0.1).

Returns: Combined scalar ORPO loss.

### `func simpoLossScalar(chosenAvgLogp: float, rejectedAvgLogp: float, beta: float = 2.0, gamma: float = 0.5) -> float`

Compute Simple Preference Optimization (SimPO, Meng et al.) reference-free length-normalized preference loss.

Parameters:

- `chosenAvgLogp`: Length-normalized average log-prob of the chosen response.
- `rejectedAvgLogp`: Length-normalized average log-prob of the rejected response.
- `beta`: Reward scaling temperature (typically 2.0 to 2.5).
- `gamma`: Target reward margin (typically 0.5 to 1.5).

Returns: Non-negative scalar SimPO loss.

### `func cpoLossScalar(piChosenLogp: float, piRejectedLogp: float, sftNll: float, beta: float = 0.1, sftWeight: float = 1.0) -> float`

Compute Contrastive Preference Optimization (CPO) reference-free preference loss plus NLL regularizer.

Parameters:

- `piChosenLogp`: Policy log-probability of the chosen completion.
- `piRejectedLogp`: Policy log-probability of the rejected completion.
- `sftNll`: Negative log-likelihood on the chosen completion.
- `beta`: Preference temperature (defaults to 0.1).
- `sftWeight`: Weight on the NLL behavior cloning term (defaults to 1.0).

Returns: Combined scalar CPO loss.

### `func rlhfPpoReward(rawReward: float, piLogp: float, refLogp: float, klCoef: float) -> float`

Compute RLHF PPO KL-penalized reward: r_total = rawReward - klCoef * (piLogp - refLogp).

Parameters:

- `rawReward`: Scalar score from the reward model or verifier.
- `piLogp`: Policy log-probability of the completion.
- `refLogp`: Frozen reference policy log-probability.
- `klCoef`: KL divergence penalty weight.

Returns: KL-regularized scalar reward.

### `class AdaptiveKlController`

Adaptive KL penalty controller adjusting beta dynamically to track a target KL divergence during RLHF.

#### `AdaptiveKlController.init(initKlCoef: float = 0.05, targetKl: float = 0.05, horizon: float = 1000.0)`

Initialize an AdaptiveKlController.

Parameters:

- `initKlCoef`: Initial KL penalty coefficient beta.
- `targetKl`: Desired per-step KL divergence target (for example, 0.05).
- `horizon`: Adaptation horizon controlling adjustment damping (defaults to 1000.0).

#### `AdaptiveKlController.update(currentKl: float, nSteps: int = 1) -> float`

Update the KL coefficient given the observed batch KL divergence and batch step size.

Parameters:

- `currentKl`: Observed mean KL divergence.
- `nSteps`: Number of samples in the update step.

Returns: Updated KL coefficient.

### `func dapoClipHigherLoss(newLogps: List<float>, oldLogps: List<float>, advantages: List<float>, clipLow: float = 0.2, clipHigh: float = 0.28) -> float`

Compute DAPO (Decoupled Clip and Dynamic Sampling Policy Optimization) asymmetric clip-higher surrogate loss.

Parameters:

- `newLogps`: Current policy log-probabilities.
- `oldLogps`: Behavior policy log-probabilities.
- `advantages`: Group-normalized advantage estimates.
- `clipLow`: Lower ratio clipping margin epsilon_low (for example, 0.2).
- `clipHigh`: Higher ratio clipping margin epsilon_high (for example, 0.28 to preserve exploration entropy).

Returns: Mean DAPO clipped surrogate loss.

### `func bestOfNSelect(candidates: List<str>, rewards: List<float>) -> int`

Perform Best-of-N (rejection sampling) test-time alignment by selecting the candidate with highest reward score.

Parameters:

- `candidates`: Candidate response strings.
- `rewards`: Corresponding scalar reward model or verifier scores.

Returns: Index of the highest-scoring candidate (or -1 if empty).

## Classical ML {#regression}

Source: `src/regression.up`. StandardScaler, PCA, KNN, Ridge/Lasso LinearRegression, LogisticRegression, KMeans, DataLoader, and metrics.

### `func r2Score(yTrue: List<float>, yPred: List<float>) -> float`

Compute the coefficient of determination (R2) between ground-truth and predicted values.

Parameters:

- `yTrue`: Ground-truth target values.
- `yPred`: Predicted values.

Returns: R2 score (1.0 indicates a perfect fit).

### `func mseScore(yTrue: List<float>, yPred: List<float>) -> float`

Compute the Mean Squared Error (MSE) between ground-truth and predicted values.

Parameters:

- `yTrue`: Ground-truth target values.
- `yPred`: Predicted values.

Returns: Non-negative MSE scalar.

### `func rmseScore(yTrue: List<float>, yPred: List<float>) -> float`

Compute the Root Mean Squared Error (RMSE) between ground-truth and predicted values.

Parameters:

- `yTrue`: Ground-truth target values.
- `yPred`: Predicted values.

Returns: Non-negative RMSE scalar.

### `func maeScore(yTrue: List<float>, yPred: List<float>) -> float`

Compute the Mean Absolute Error (MAE) between ground-truth and predicted values.

Parameters:

- `yTrue`: Ground-truth target values.
- `yPred`: Predicted values.

Returns: Non-negative MAE scalar.

### `func accuracyScore(yTrue: List<int>, yPred: List<int>) -> float`

Compute classification accuracy as the fraction of matching integer labels.

Parameters:

- `yTrue`: Ground-truth integer class labels.
- `yPred`: Predicted integer class labels.

Returns: Accuracy in [0.0, 1.0].

### `func precisionScore(yTrue: List<int>, yPred: List<int>, positiveClass: int) -> float`

Compute precision TP / (TP + FP) for a specified positive class label.

Parameters:

- `yTrue`: Ground-truth integer class labels.
- `yPred`: Predicted integer class labels.
- `positiveClass`: Integer label treated as positive.

Returns: Precision in [0.0, 1.0].

### `func recallScore(yTrue: List<int>, yPred: List<int>, positiveClass: int) -> float`

Compute recall TP / (TP + FN) for a specified positive class label.

Parameters:

- `yTrue`: Ground-truth integer class labels.
- `yPred`: Predicted integer class labels.
- `positiveClass`: Integer label treated as positive.

Returns: Recall in [0.0, 1.0].

### `func f1Score(yTrue: List<int>, yPred: List<int>, positiveClass: int) -> float`

Compute the harmonic mean F1 score for a specified positive class label.

Parameters:

- `yTrue`: Ground-truth integer class labels.
- `yPred`: Predicted integer class labels.
- `positiveClass`: Integer label treated as positive.

Returns: F1 score in [0.0, 1.0].

### `func confusionMatrix(yTrue: List<int>, yPred: List<int>, numClasses: int) -> List<List<int>>`

Build a numClasses x numClasses confusion matrix where entry [true][pred] counts occurrences.

Parameters:

- `yTrue`: Ground-truth integer labels in [0, numClasses).
- `yPred`: Predicted integer labels in [0, numClasses).
- `numClasses`: Number of distinct classes.

Returns: 2D integer count matrix of shape [numClasses, numClasses].

### `func trainTestSplit(n: int, testRatio: float, seed: int) -> List<List<int>>`

Partition sample indices [0, n) into deterministically shuffled train and test index lists.

Parameters:

- `n`: Total number of dataset samples.
- `testRatio`: Fraction of samples reserved for testing in (0, 1).
- `seed`: Deterministic PRNG seed for Fisher-Yates shuffling.

Returns: Two-element list [trainIndices, testIndices].

### `class DataLoader`

Minibatch index iterator supporting deterministic epoch shuffling.

#### `DataLoader.init(numSamples: int, batchSize: int, shuffle: bool, seed: int)`

Initialize a DataLoader over numSamples items with a fixed batchSize.

Parameters:

- `numSamples`: Total number of dataset items.
- `batchSize`: Number of sample indices yielded per batch.
- `shuffle`: Whether to Fisher-Yates shuffle indices on each reset.
- `seed`: Deterministic PRNG seed.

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

#### `StandardScaler.init()`

Initialize an empty StandardScaler before fitting.

#### `StandardScaler.fit(xs: List<List<float>>) -> nil`

Compute per-feature means and standard deviations from a 2D dataset.

Parameters:

- `xs`: List of feature rows.

#### `StandardScaler.transform(xs: List<List<float>>) -> List<List<float>>`

Standardize every row in xs using the statistics learned by fit.

Parameters:

- `xs`: Input feature rows.

Returns: Standardized feature matrix.

### `class LinearRegression`

Gradient-descent linear regression model supporting L1 (Lasso) and L2 (Ridge) regularization.

#### `LinearRegression.init(l2Reg: float, l1Reg: float)`

Initialize a LinearRegression estimator with optional L2 and L1 penalties.

Parameters:

- `l2Reg`: L2 Ridge regularization strength.
- `l1Reg`: L1 Lasso regularization strength.

#### `LinearRegression.fit(xs: List<List<float>>, ys: List<float>, lr: float, epochs: int) -> nil`

Fit model weights and bias via batch gradient descent on MSE plus regularization.

Parameters:

- `xs`: Training feature rows.
- `ys`: Target regression values.
- `lr`: Learning rate.
- `epochs`: Number of gradient descent passes.

#### `LinearRegression.predict(xs: List<List<float>>) -> List<float>`

Predict continuous scalar targets for each feature row in xs.

Parameters:

- `xs`: Feature rows to score.

Returns: Predicted scalar values.

### `class LogisticRegression`

Binary logistic regression classifier trained with gradient descent and optional L2 decay.

#### `LogisticRegression.init(l2Reg: float)`

Initialize a LogisticRegression classifier with L2 regularization strength.

Parameters:

- `l2Reg`: L2 penalty weight.

#### `LogisticRegression.fit(xs: List<List<float>>, ys: List<int>, lr: float, epochs: int) -> nil`

Fit binary logistic regression weights via batch gradient descent on binary cross-entropy.

Parameters:

- `xs`: Training feature rows.
- `ys`: Binary integer class labels (0 or 1).
- `lr`: Learning rate.
- `epochs`: Number of optimization iterations.

#### `LogisticRegression.predictProba(xs: List<List<float>>) -> List<float>`

Predict positive-class probabilities in (0, 1) for each feature row.

Parameters:

- `xs`: Feature rows to score.

Returns: Positive-class probabilities.

#### `LogisticRegression.predict(xs: List<List<float>>) -> List<int>`

Predict binary class labels (0 or 1) using a 0.5 probability threshold.

Parameters:

- `xs`: Feature rows to classify.

Returns: Predicted integer class labels.

### `class KMeans`

Unsupervised K-Means clustering algorithm using Euclidean distance and Lloyd iterations.

#### `KMeans.init(k: int)`

Initialize a KMeans clusterer with the target number of clusters k.

Parameters:

- `k`: Number of clusters.

#### `KMeans.fit(xs: List<List<float>>, maxIter: int) -> List<int>`

Fit cluster centroids on xs and return the assigned cluster index for each sample.

Parameters:

- `xs`: Input feature rows.
- `maxIter`: Maximum number of Lloyd update iterations.

Returns: Cluster assignments in [0, k).

### `class Pca`

Principal Component Analysis using covariance power iteration and Hotelling deflation.

#### `Pca.init(numComponents: int)`

Initialize a Pca projector targeting numComponents orthogonal directions.

Parameters:

- `numComponents`: Number of principal components to retain.

#### `Pca.fit(xs: List<List<float>>, iters: int) -> nil`

Fit principal axes and explained variances on a 2D feature matrix xs.

Parameters:

- `xs`: Input feature rows of shape [n, d].
- `iters`: Number of power-iteration steps per component.

#### `Pca.transform(xs: List<List<float>>) -> List<List<float>>`

Project feature rows xs onto the learned principal components.

Parameters:

- `xs`: Input feature rows of shape [n, d].

Returns: Reduced feature matrix of shape [n, numComponents].

### `class KnnClassifier`

Non-parametric k-Nearest Neighbors classifier using Euclidean distance and majority voting.

#### `KnnClassifier.init(k: int)`

Initialize a KnnClassifier that votes across the k closest training samples.

Parameters:

- `k`: Number of nearest neighbors to consider.

#### `KnnClassifier.fit(xs: List<List<float>>, ys: List<int>) -> nil`

Store training feature vectors and integer class labels.

Parameters:

- `xs`: Training feature rows.
- `ys`: Training integer class labels.

#### `KnnClassifier.predict(xs: List<List<float>>) -> List<int>`

Predict integer class labels for each query row in xs.

Parameters:

- `xs`: Query feature rows.

Returns: Predicted integer class labels.

## Reinforcement Learning {#rl}

Source: `src/rl.up`. Bandit, CartPole, GridWorld, Pendulum, PER/Replay, Q-Learning, SARSA, REINFORCE, A2C, DQN, Double DQN, PPO, TD3, SAC, and GRPO.

### `class BanditEnv`

Stochastic multi-armed bandit environment with deterministic PRNG noise.

#### `BanditEnv.init(means: List<float>, seed: int)`

Initialize a multi-armed bandit with per-arm expected rewards and RNG seed.

Parameters:

- `means`: Expected reward for each arm.
- `seed`: Initial PRNG state.

#### `BanditEnv.step(action: int) -> float`

Pull the specified arm and return a noisy scalar reward.

Parameters:

- `action`: Zero-based arm index.

Returns: Observed scalar reward.

### `class CartPoleEnv`

Classic CartPole continuous-state control environment with 2 discrete actions.

#### `CartPoleEnv.init()`

Initialize CartPole in its default near-upright starting state.

#### `CartPoleEnv.reset() -> List<float>`

Reset the cart and pole state and return the initial 4 element observation vector.

Returns: Initial state [x, xDot, theta, thetaDot].

#### `CartPoleEnv.step(action: int) -> List<float>`

Advance physics by one 20ms step using action 0 (left) or 1 (right).

Parameters:

- `action`: Discrete control action (0 pushes left, 1 pushes right).

Returns: Six-element list [x, xDot, theta, thetaDot, reward, done].

### `class GridWorldEnv`

Deterministic 2D GridWorld navigation environment for tabular Q-Learning, SARSA, and policy gradient benchmarks.

#### `GridWorldEnv.init(width: int = 4, height: int = 4, maxSteps: int = 40)`

Construct a width x height GridWorld with start at (0, 0) and goal at (height-1, width-1).

Parameters:

- `width`: Number of grid columns.
- `height`: Number of grid rows.
- `maxSteps`: Maximum episode horizon before truncation.

#### `GridWorldEnv.reset() -> int`

Reset agent position to (0, 0) and return the flattened integer state index.

Returns: State index 0.

#### `GridWorldEnv.numStates() -> int`

Return total discrete state count (width * height).

Returns: Number of states.

#### `GridWorldEnv.step(action: int) -> List<float>`

Apply action (0=up, 1=right, 2=down, 3=left) and return [nextState, reward, done].

Parameters:

- `action`: Discrete directional action in {0, 1, 2, 3}.

Returns: Three-element float list [float(nextState), reward, done].

### `class ContinuousPendulumEnv`

Continuous-action inverted pendulum swing-up environment for DDPG, TD3, and SAC agents.

#### `ContinuousPendulumEnv.init(maxSteps: int = 100)`

Construct a ContinuousPendulumEnv with continuous torque in [-2.0, 2.0].

Parameters:

- `maxSteps`: Maximum steps per episode.

#### `ContinuousPendulumEnv.reset() -> List<float>`

Reset angle and angular velocity and return [cos(theta), sin(theta), thetaDot].

Returns: 3-element continuous observation vector.

#### `ContinuousPendulumEnv.step(torque: float) -> List<float>`

Apply continuous torque clamped to [-2.0, 2.0] and return [cosT, sinT, thetaDot, reward, done].

Parameters:

- `torque`: Continuous scalar control action.

Returns: Five-element float list [cos(theta), sin(theta), thetaDot, reward, done].

### `func computeDiscountedReturns(rewards: List<float>, dones: List<float>, gamma: float) -> List<float>`

Compute Monte Carlo discounted returns G_t = sum_{k>=0} gamma^k * r_{t+k} over a trajectory.

Parameters:

- `rewards`: Per-step rewards.
- `dones`: Per-step terminal flags (1.0 when terminal, 0.0 otherwise).
- `gamma`: Discount factor in (0, 1].

Returns: Per-step discounted return list.

### `func computeGae(rewards: List<float>, values: List<float>, dones: List<float>, gamma: float, lam: float) -> List<float>`

Compute Generalized Advantage Estimation (GAE) over a rollout trajectory.

Parameters:

- `rewards`: Per-step rewards.
- `values`: Per-step value function estimates.
- `dones`: Per-step terminal flags (1.0 when terminal, 0.0 otherwise).
- `gamma`: Discount factor in (0, 1].
- `lam`: GAE lambda smoothing factor in [0, 1].

Returns: Per-step advantage estimates.

### `func polyakUpdate(targetParams: List<Tensor>, onlineParams: List<Tensor>, tau: float) -> nil`

Soft-update target network parameters toward online parameters via Polyak averaging: target = (1 - tau) * target + tau * online.

Parameters:

- `targetParams`: Target network parameter tensors updated in place.
- `onlineParams`: Online network parameter tensors.
- `tau`: Interpolation weight in (0, 1].

### `func ppoClippedLoss(newLogps: List<float>, oldLogps: List<float>, advantages: List<float>, clipEps: float) -> float`

Compute the Proximal Policy Optimization clipped surrogate objective loss.

Parameters:

- `newLogps`: Log-probabilities under the updated policy.
- `oldLogps`: Log-probabilities under the behavior policy.
- `advantages`: Advantage estimates for each transition.
- `clipEps`: Symmetric ratio clipping epsilon (for example, 0.2).

Returns: Mean clipped PPO surrogate loss.

### `func grpoGroupAdvantages(groupRewards: List<float>) -> List<float>`

Normalize rewards within a sampled group to compute GRPO relative advantages.

Parameters:

- `groupRewards`: Scalar rewards for each completion in the group.

Returns: Zero-mean unit-variance relative advantages.

### `func grpoLoss(newLogps: List<float>, oldLogps: List<float>, refLogps: List<float>, groupRewards: List<float>, clipEps: float, klBeta: float) -> float`

Compute Group Relative Policy Optimization loss with PPO clipping and KL regularization.

Parameters:

- `newLogps`: Log-probabilities under the current policy.
- `oldLogps`: Log-probabilities under the sampling policy.
- `refLogps`: Log-probabilities under the frozen reference policy.
- `groupRewards`: Scalar rewards for each sample in the group.
- `clipEps`: PPO ratio clipping bound.
- `klBeta`: Weight on the reference KL divergence penalty.

Returns: Combined scalar GRPO loss.

### `class QLearningAgent`

Off-policy tabular Q-Learning agent for discrete MDPs such as GridWorldEnv.

#### `QLearningAgent.init(numStates: int, numActions: int, alpha: float = 0.2, gamma: float = 0.95, seed: int = 11)`

Initialize a QLearningAgent with zero-initialized Q-table.

Parameters:

- `numStates`: Discrete state space cardinality.
- `numActions`: Discrete action space cardinality.
- `alpha`: TD step size learning rate.
- `gamma`: Discount factor.
- `seed`: Deterministic exploration RNG seed.

#### `QLearningAgent.selectAction(state: int, eps: float) -> int`

Select an action using an epsilon-greedy policy over Q(state, a).

Parameters:

- `state`: Integer state index.
- `eps`: Exploration probability in [0, 1].

Returns: Chosen action index.

#### `QLearningAgent.update(state: int, action: int, reward: float, nextState: int, done: bool) -> float`

Apply an off-policy Bellman optimality TD update and return the TD error.

Parameters:

- `state`: Starting state index.
- `action`: Action taken.
- `reward`: Observed scalar reward.
- `nextState`: Resulting state index.
- `done`: True if transition terminated the episode.

Returns: Signed temporal-difference error.

### `class SarsaAgent`

On-policy tabular SARSA agent updating Q(s, a) toward the actually executed next action Q(s', a').

#### `SarsaAgent.init(numStates: int, numActions: int, alpha: float = 0.2, gamma: float = 0.95, seed: int = 19)`

Initialize a SarsaAgent with zero-initialized Q-table.

Parameters:

- `numStates`: Discrete state count.
- `numActions`: Discrete action count.
- `alpha`: Learning rate.
- `gamma`: Discount factor.
- `seed`: Deterministic exploration seed.

#### `SarsaAgent.selectAction(state: int, eps: float) -> int`

Select an epsilon-greedy action for the given discrete state.

Parameters:

- `state`: State index.
- `eps`: Exploration probability.

Returns: Action index.

#### `SarsaAgent.update(state: int, action: int, reward: float, nextState: int, nextAction: int, done: bool) -> float`

Apply an on-policy SARSA TD update using the chosen nextAction.

Parameters:

- `state`: Starting state.
- `action`: Action taken in state.
- `reward`: Observed scalar reward.
- `nextState`: Resulting state.
- `nextAction`: Next action chosen by the current policy.
- `done`: Terminal flag.

Returns: Signed TD error.

### `class DqnAgent`

Two-layer Deep Q-Network agent backed by AutogradEngine and AdamW.

#### `DqnAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, numActions: int, lr: float)`

Construct a DqnAgent with a single ReLU hidden layer and AdamW optimizer.

Parameters:

- `eng`: AutogradEngine used for forward and backward passes.
- `stateDim`: Observation vector length.
- `hidDim`: Hidden layer width.
- `numActions`: Number of discrete actions.
- `lr`: Optimizer learning rate.

#### `DqnAgent.qValues(state: List<float>) -> Tensor`

Evaluate predicted Q-values for all actions given an observation vector.

Parameters:

- `state`: Observation vector of length stateDim.

Returns: Tensor of shape [1, numActions] containing action-value estimates.

#### `DqnAgent.selectAction(state: List<float>, eps: float) -> int`

Choose an action using an epsilon-greedy policy over predicted Q-values.

Parameters:

- `state`: Current observation vector.
- `eps`: Exploration probability in [0, 1].

Returns: Selected discrete action index.

#### `DqnAgent.trainStep(state: List<float>, action: int, reward: float, nextState: List<float>, done: bool, gamma: float) -> float`

Perform one temporal-difference Q-learning update on a single transition.

Parameters:

- `state`: Starting observation.
- `action`: Action taken.
- `reward`: Observed scalar reward.
- `nextState`: Resulting observation.
- `done`: Whether the transition ended the episode.
- `gamma`: Discount factor.

Returns: Scalar MSE loss for the TD update.

### `class DoubleDqnAgent`

Double Deep Q-Network agent decoupling action selection (online net) from evaluation (Polyak target net).

#### `DoubleDqnAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, numActions: int, lr: float, tau: float = 0.05)`

Construct a DoubleDqnAgent with synchronized online and target networks.

Parameters:

- `eng`: AutogradEngine.
- `stateDim`: Observation dimension.
- `hidDim`: Hidden width.
- `numActions`: Discrete action count.
- `lr`: Learning rate.
- `tau`: Soft target Polyak update coefficient (defaults to 0.05).

#### `DoubleDqnAgent.onlineParams() -> List<Tensor>`

Return all trainable parameters of the online Q-network.

Returns: Online parameter list.

#### `DoubleDqnAgent.targetParams() -> List<Tensor>`

Return all parameters of the lagging target Q-network.

Returns: Target parameter list.

#### `DoubleDqnAgent.onlineQ(state: List<float>) -> Tensor`

Evaluate online Q-values for state.

Parameters:

- `state`: Observation vector.

Returns: Q-value tensor [1, numActions].

#### `DoubleDqnAgent.targetQ(state: List<float>) -> Tensor`

Evaluate target Q-values for state.

Parameters:

- `state`: Observation vector.

Returns: Target Q-value tensor [1, numActions].

#### `DoubleDqnAgent.trainStep(state: List<float>, action: int, reward: float, nextState: List<float>, done: bool, gamma: float) -> float`

Perform one Double DQN TD update and soft-update the target network via Polyak averaging.

Parameters:

- `state`: Current state.
- `action`: Action executed.
- `reward`: Observed scalar reward.
- `nextState`: Resulting state.
- `done`: Terminal flag.
- `gamma`: Discount factor.

Returns: Scalar MSE TD loss.

### `class ReinforceAgent`

Monte Carlo REINFORCE policy-gradient agent with baseline normalization.

#### `ReinforceAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, numActions: int, lr: float = 0.01)`

Construct a ReinforceAgent with a 2-layer stochastic categorical policy network.

Parameters:

- `eng`: AutogradEngine.
- `stateDim`: Observation dimension.
- `hidDim`: Hidden width.
- `numActions`: Discrete action count.
- `lr`: Policy optimizer learning rate.

#### `ReinforceAgent.actionProbs(state: List<float>) -> List<float>`

Compute softmax action probabilities for a single state.

Parameters:

- `state`: Observation vector.

Returns: Probability distribution over actions summing to 1.0.

#### `ReinforceAgent.sampleAction(state: List<float>) -> int`

Sample an action from the categorical policy distribution.

Parameters:

- `state`: Observation vector.

Returns: Sampled action index.

#### `ReinforceAgent.updateEpisode(states: List<List<float>>, actions: List<int>, rewards: List<float>, gamma: float = 0.99) -> float`

Run a full-episode REINFORCE update using baseline-normalized discounted returns.

Parameters:

- `states`: Trajectory state list.
- `actions`: Executed action list.
- `rewards`: Per-step rewards.
- `gamma`: Discount factor.

Returns: Scalar policy-gradient surrogate loss.

### `class A2cAgent`

Advantage Actor-Critic (A2C) agent with separate policy (actor) and state-value (critic) networks.

#### `A2cAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, numActions: int, actorLr: float = 0.005, criticLr: float = 0.01)`

Construct an A2cAgent with independent actor and critic optimizers.

Parameters:

- `eng`: AutogradEngine.
- `stateDim`: Observation vector length.
- `hidDim`: Hidden layer width.
- `numActions`: Discrete action count.
- `actorLr`: Actor learning rate.
- `criticLr`: Critic learning rate.

#### `A2cAgent.value(state: List<float>) -> float`

Predict scalar state value V(s) from the critic network.

Parameters:

- `state`: Observation vector.

Returns: Predicted state value.

#### `A2cAgent.logProb(state: List<float>, action: int) -> float`

Evaluate policy log-probability for a given (state, action) pair.

Parameters:

- `state`: Observation vector.
- `action`: Action index.

Returns: Log probability log pi(action | state).

#### `A2cAgent.updateTrajectory(states: List<List<float>>, actions: List<int>, rewards: List<float>, dones: List<float>, gamma: float = 0.99, lam: float = 0.95) -> List<float>`

Perform one A2C update over a trajectory using GAE advantages and value-function regression.

Parameters:

- `states`: Trajectory observations.
- `actions`: Executed actions.
- `rewards`: Per-step rewards.
- `dones`: Terminal flags (1.0 or 0.0).
- `gamma`: Discount factor.
- `lam`: GAE smoothing parameter.

Returns: Two-element list [policyLoss, valueLoss].

### `class PpoAgent`

Full Proximal Policy Optimization (PPO-Clip) agent combining GAE, clipped surrogate objective, and multi-epoch critic updates.

#### `PpoAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, numActions: int, lr: float = 0.005, clipEps: float = 0.2, epochs: int = 3)`

Construct a PpoAgent wrapping an actor-critic backbone with clipped updates.

Parameters:

- `eng`: AutogradEngine.
- `stateDim`: Observation dimension.
- `hidDim`: Hidden width.
- `numActions`: Discrete action count.
- `lr`: Learning rate.
- `clipEps`: PPO ratio clip bound (defaults to 0.2).
- `epochs`: Number of optimization epochs per rollout (defaults to 3).

#### `PpoAgent.updateRollout(states: List<List<float>>, actions: List<int>, rewards: List<float>, dones: List<float>, gamma: float = 0.99, lam: float = 0.95) -> float`

Run multi-epoch PPO updates over a collected rollout and return the final clipped surrogate loss.

Parameters:

- `states`: Rollout states.
- `actions`: Rollout actions.
- `rewards`: Per-step rewards.
- `dones`: Terminal flags.
- `gamma`: Discount factor.
- `lam`: GAE lambda.

Returns: Final clipped PPO surrogate objective value.

### `class Td3Agent`

Twin Delayed Deep Deterministic Policy Gradient (TD3) continuous-control agent with twin critics and delayed actor updates.

#### `Td3Agent.init(eng: AutogradEngine, stateDim: int, hidDim: int, actionScale: float = 2.0, lr: float = 0.005, policyDelay: int = 2)`

Construct a Td3Agent for 1D continuous action control in [-actionScale, actionScale].

Parameters:

- `eng`: AutogradEngine.
- `stateDim`: Continuous state dimension.
- `hidDim`: Hidden layer width.
- `actionScale`: Symmetric torque/action bound (for example, 2.0 for Pendulum).
- `lr`: Learning rate.
- `policyDelay`: Critic steps per delayed actor update (defaults to 2).

#### `Td3Agent.selectAction(state: List<float>) -> float`

Compute deterministic squashed continuous action in [-actionScale, actionScale].

Parameters:

- `state`: Continuous observation vector.

Returns: Continuous scalar action.

#### `Td3Agent.trainStep(state: List<float>, action: float, reward: float, nextState: List<float>, done: bool, gamma: float = 0.99) -> float`

Perform one TD3 twin-critic update with clipped double-Q target and delayed actor gradient step.

Parameters:

- `state`: Starting continuous state.
- `action`: Continuous scalar action.
- `reward`: Observed scalar reward.
- `nextState`: Next continuous state.
- `done`: Terminal flag.
- `gamma`: Discount factor.

Returns: Combined twin-critic MSE loss.

### `class SacAgent`

Soft Actor-Critic (SAC) maximum-entropy continuous-control agent with entropy temperature alpha.

#### `SacAgent.init(eng: AutogradEngine, stateDim: int, hidDim: int, actionScale: float = 2.0, alpha: float = 0.2, lr: float = 0.005)`

Construct a SacAgent with twin Q-critics and entropy regularization temperature alpha.

Parameters:

- `eng`: AutogradEngine.
- `stateDim`: Observation dimension.
- `hidDim`: Hidden width.
- `actionScale`: Action bound.
- `alpha`: Entropy regularization temperature (defaults to 0.2).
- `lr`: Learning rate.

#### `SacAgent.sampleAction(state: List<float>, noiseStd: float = 0.15) -> float`

Sample a stochastic continuous action with Gaussian exploration noise squashed to [-actionScale, actionScale].

Parameters:

- `state`: Continuous observation vector.
- `noiseStd`: Exploration standard deviation.

Returns: Continuous scalar action.

#### `SacAgent.trainStep(state: List<float>, action: float, reward: float, nextState: List<float>, done: bool, gamma: float = 0.99) -> float`

Perform one maximum-entropy SAC Bellman update incorporating -alpha * log pi(a'|s').

Parameters:

- `state`: Current state.
- `action`: Executed continuous action.
- `reward`: Observed scalar reward.
- `nextState`: Next continuous state.
- `done`: Terminal flag.
- `gamma`: Discount factor.

Returns: Twin-critic soft Bellman MSE loss.

### `class ReplayBuffer`

Circular experience replay buffer storing (state, action, reward, nextState, done) transitions.

#### `ReplayBuffer.init(capacity: int, seed: int)`

Initialize a fixed-capacity ReplayBuffer with a deterministic sampling seed.

Parameters:

- `capacity`: Maximum number of transitions retained before overwriting oldest entries.
- `seed`: PRNG seed for random batch index sampling.

#### `ReplayBuffer.push(state: List<float>, action: int, reward: float, nextState: List<float>, done: bool) -> nil`

Push a single transition into the ring buffer, overwriting the oldest entry when full.

Parameters:

- `state`: Starting observation vector.
- `action`: Action taken.
- `reward`: Observed scalar reward.
- `nextState`: Resulting observation vector.
- `done`: Whether the episode terminated.

#### `ReplayBuffer.size() -> int`

Return the current number of stored transitions.

Returns: Stored transition count in [0, capacity].

#### `ReplayBuffer.sampleIndices(batchSize: int) -> List<int>`

Sample batchSize transition indices uniformly at random with replacement.

Parameters:

- `batchSize`: Number of indices to draw.

Returns: List of buffer indices in [0, size()).

### `class PrioritizedReplayBuffer`

Proportional Prioritized Experience Replay (PER) buffer sampling transitions weighted by TD-error priority^alpha.

#### `PrioritizedReplayBuffer.init(capacity: int, alpha: float = 0.6, seed: int = 31)`

Initialize a PrioritizedReplayBuffer.

Parameters:

- `capacity`: Maximum number of transitions stored.
- `alpha`: Priority exponent in [0, 1] (0 = uniform, 1 = full prioritization).
- `seed`: Deterministic RNG seed.

#### `PrioritizedReplayBuffer.push(state: List<float>, action: int, reward: float, nextState: List<float>, done: bool, priority: float = 1.0) -> nil`

Insert a transition with an explicit initial priority (for example, |td_error| + eps).

Parameters:

- `state`: Starting observation.
- `action`: Action taken.
- `reward`: Observed scalar reward.
- `nextState`: Next observation.
- `done`: Terminal flag.
- `priority`: Positive priority score.

#### `PrioritizedReplayBuffer.updatePriority(idx: int, priority: float) -> nil`

Update the stored priority for transition index idx after re-evaluating its TD error.

Parameters:

- `idx`: Transition buffer index.
- `priority`: New positive priority score.

#### `PrioritizedReplayBuffer.sampleIndices(batchSize: int) -> List<int>`

Sample batchSize transition indices proportionally to their stored priorities.

Parameters:

- `batchSize`: Number of indices to draw.

Returns: List of sampled buffer indices.

### `class EpsilonGreedySchedule`

Linear epsilon-greedy exploration decay schedule for value-based RL agents.

#### `EpsilonGreedySchedule.init(startEps: float, endEps: float, decaySteps: int)`

Initialize an EpsilonGreedySchedule decaying linearly from startEps to endEps.

Parameters:

- `startEps`: Initial exploration probability at step 0.
- `endEps`: Final minimum exploration probability.
- `decaySteps`: Number of steps over which epsilon decays linearly.

#### `EpsilonGreedySchedule.valueAt(step: int) -> float`

Return the exploration probability epsilon at a given environment step.

Parameters:

- `step`: Current zero-based environment step.

Returns: Exploration probability clamped to [endEps, startEps].

## Distributed & Parallel Training {#distributed}

Source: `src/distributed.up`. ProcessGroup collectives (AllReduce, ReduceScatter, AllGather, AllToAll, P2P), DDP, ZeRO-1/2/3 FSDP, Megatron TP, GPipe/1F1B PP, Ring CP, MoE EP, and 3D DeviceMesh.

### `class ProcessGroup`

Collective communication group for multi-rank data, tensor, pipeline, context, and expert parallel training.

#### `ProcessGroup.init(worldSize: int, backend: str)`

Initialize a ProcessGroup with the given world size and transport backend.

Parameters:

- `worldSize`: Total number of participating ranks (clamped to at least 1).
- `backend`: Backend identifier such as "nccl", "gloo", "xla", or "ring".

#### `ProcessGroup.allReduceSum(buffersByRank: List<List<float>>) -> List<List<float>>`

Sum buffers across all ranks and return identical reduced copies to every rank (used by RowParallelLinear).

Parameters:

- `buffersByRank`: Per-rank float buffers of equal length.

Returns: Summed buffers replicated across all ranks.

#### `ProcessGroup.allReduceMean(gradsByRank: List<List<float>>) -> List<List<float>>`

Average gradient buffers across all ranks and return synchronized copies per rank (core DDP collective).

Parameters:

- `gradsByRank`: Gradient vectors indexed by rank.

Returns: Synchronized mean gradient vectors for every rank.

#### `ProcessGroup.reduceScatterMean(gradsByRank: List<List<float>>) -> List<List<float>>`

Reduce-scatter mean gradients across ranks so each rank receives only its disjoint shard (core ZeRO-2/FSDP collective).

Parameters:

- `gradsByRank`: Full gradient vectors indexed by rank.

Returns: List of disjoint reduced gradient shards, one per rank.

#### `ProcessGroup.broadcast(srcData: List<float>) -> List<List<float>>`

Replicate a source buffer from rank 0 to every rank in the process group.

Parameters:

- `srcData`: Source parameter or tensor buffer.

Returns: List of cloned buffers, one per rank.

#### `ProcessGroup.allGather(shards: List<List<float>>) -> List<float>`

Concatenate parameter or activation shards from all ranks into a flat buffer (core ZeRO-3/FSDP & ColumnParallel collective).

Parameters:

- `shards`: Per-rank shard buffers.

Returns: Concatenated full buffer.

#### `ProcessGroup.allToAll(sendChunks: List<List<List<float>>>) -> List<List<List<float>>>`

Transpose an R x R grid of payload chunks across ranks so rank j receives chunk j from every rank i (core MoE EP & Ulysses CP collective).

Parameters:

- `sendChunks`: 2D list where sendChunks[srcRank][dstRank] is the payload sent from srcRank to dstRank.

Returns: 2D list where recv[dstRank][srcRank] holds the received payloads.

#### `ProcessGroup.sendRecv(payload: List<float>) -> List<float>`

Point-to-point activation or gradient transfer between adjacent pipeline stages.

Parameters:

- `payload`: Activation or gradient buffer sent from srcRank to dstRank.

Returns: Cloned payload received by dstRank.

### `class GradAccumulator`

Micro-batch gradient accumulator enabling large effective batch sizes with constant activation memory.

#### `GradAccumulator.init(params: List<Tensor>, accumSteps: int)`

Initialize a GradAccumulator for a parameter list and micro-batch accumulation count.

Parameters:

- `params`: Model parameter tensors.
- `accumSteps`: Number of micro-batches accumulated before each optimizer step.

#### `GradAccumulator.accumulate(params: List<Tensor>) -> bool`

Accumulate current parameter gradients scaled by 1/accumSteps and return true when ready to step.

Parameters:

- `params`: Parameter tensors whose .grad buffers hold the latest micro-batch gradients.

Returns: True on the final micro-batch when averaged gradients have been written back to params.

### `class ZeroShard`

ZeRO / FSDP parameter partition holding the contiguous slice owned by a single rank.

#### `ZeroShard.init(fullParam: List<float>, rank: int, worldSize: int)`

Partition a full parameter vector and store the slice assigned to rank.

Parameters:

- `fullParam`: Full flat parameter buffer.
- `rank`: Zero-based rank index.
- `worldSize`: Total number of ranks sharing the parameter.

#### `ZeroShard.localSize() -> int`

Return the number of scalar parameters stored in this local shard.

Returns: Local shard element count.

### `class ZeroOptimizerShard`

ZeRO Stage 1/2/3 (FSDP) sharded AdamW optimizer keeping first/second moments partitioned across data-parallel ranks.

#### `ZeroOptimizerShard.init(fullParam: List<float>, rank: int, worldSize: int, stage: int = 3, lr: float = 0.001, weightDecay: float = 0.01)`

Initialize a ZeRO sharded AdamW optimizer partition for a single rank.

Parameters:

- `fullParam`: Full flat parameter vector replicated or sharded across ranks.
- `rank`: Zero-based rank index.
- `worldSize`: Number of data-parallel ranks.
- `stage`: ZeRO optimization stage (1 = optimizer states, 2 = +grads, 3 = +parameters/FSDP).
- `lr`: Learning rate.
- `weightDecay`: Decoupled weight decay coefficient.

#### `ZeroOptimizerShard.stepLocal(localGrad: List<float>) -> List<float>`

Apply one sharded AdamW update on this rank's local parameter slice using its reduced gradient shard.

Parameters:

- `localGrad`: Reduced gradient slice matching this rank's localSize().

Returns: Updated local parameter shard ready for pg.allGather.

### `class ColumnParallelLinear`

Megatron-LM Column-Parallel Linear layer splitting output columns across tpSize tensor-parallel ranks.

#### `ColumnParallelLinear.init(fullWeight: List<float>, inDim: int, outDim: int, tpSize: int)`

Partition a full weight matrix W [inDim, outDim] column-wise across tpSize ranks.

Parameters:

- `fullWeight`: Flat row-major weight matrix of shape [inDim, outDim].
- `inDim`: Input feature dimension.
- `outDim`: Total output feature dimension (must be divisible by tpSize).
- `tpSize`: Tensor parallel group size.

#### `ColumnParallelLinear.forwardSharded(x: List<float>) -> List<List<float>>`

Execute local column-sharded projections Y_r = X @ W_r on every tensor-parallel rank without communication.

Parameters:

- `x`: Flat input vector of length inDim.

Returns: Per-rank output shards of length outDim / tpSize.

### `class RowParallelLinear`

Megatron-LM Row-Parallel Linear layer splitting input rows across tpSize ranks followed by AllReduceSum.

#### `RowParallelLinear.init(fullWeight: List<float>, inDim: int, outDim: int, tpSize: int)`

Partition a full weight matrix W [inDim, outDim] row-wise across tpSize ranks.

Parameters:

- `fullWeight`: Flat row-major weight matrix of shape [inDim, outDim].
- `inDim`: Total input feature dimension (must be divisible by tpSize).
- `outDim`: Output feature dimension.
- `tpSize`: Tensor parallel group size.

#### `RowParallelLinear.forward(pg: ProcessGroup, xShards: List<List<float>>) -> List<float>`

Execute local partial matmuls Y_r = X_r @ W_r and synchronize with a single ProcessGroup.allReduceSum.

Parameters:

- `pg`: Tensor-parallel ProcessGroup.
- `xShards`: Per-rank input shards of length inDim / tpSize (for example, directly from ColumnParallelLinear).

Returns: Replicated full output vector of length outDim matching unsharded X @ W.

### `func pipelineBubbleRatio(numStages: int, numMicroBatches: int) -> float`

Compute the analytical pipeline bubble overhead fraction (P - 1) / (M + P - 1) for GPipe / 1F1B schedules.

Parameters:

- `numStages`: Number of pipeline stages P.
- `numMicroBatches`: Number of micro-batches M per global step.

Returns: Pipeline idle bubble fraction in [0, 1).

### `func pipelineScheduleGpipe(numStages: int, numMicroBatches: int) -> List<str>`

Generate a GPipe execution schedule for stage 0 (all M forwards followed by all M backwards; O(M) activation memory).

Parameters:

- `numStages`: Number of pipeline stages P.
- `numMicroBatches`: Number of micro-batches M.

Returns: Ordered step labels such as ["F0", "F1", ..., "B1", "B0"].

### `func pipelineSchedule1f1b(stageId: int, numStages: int, numMicroBatches: int) -> List<str>`

Generate a 1F1B (One-Forward-One-Backward) schedule for a given stage bounding in-flight activations to O(P).

Parameters:

- `stageId`: Zero-based pipeline stage index in [0, numStages).
- `numStages`: Total number of pipeline stages P.
- `numMicroBatches`: Total micro-batches M.

Returns: Ordered step labels ("F<id>" and "B<id>") for the stage.

### `func ringAttentionStep(qVec: List<float>, kShards: List<List<float>>, vShards: List<List<float>>) -> List<float>`

Execute one Context Parallelism Ring Attention pass over sequence-sharded K/V blocks using online softmax accumulation.

Parameters:

- `qVec`: Local query vector of length headDim.
- `kShards`: List of key vectors sharded across context-parallel ranks (each of length headDim).
- `vShards`: List of value vectors sharded across context-parallel ranks (each of length headDim).

Returns: Exact attention output vector of length headDim matching unsharded attention.

### `class ExpertParallelRouter`

Mixture-of-Experts (MoE) Expert Parallelism router computing Top-K assignments and Switch Transformer load-balancing auxiliary loss.

#### `ExpertParallelRouter.init(numExperts: int, topK: int = 2)`

Initialize an ExpertParallelRouter.

Parameters:

- `numExperts`: Total number of experts distributed across EP ranks.
- `topK`: Number of active experts routed per token (typically 1 or 2).

#### `ExpertParallelRouter.routeTopK(gateLogits: List<List<float>>) -> List<List<int>>`

Route a batch of gate logits [numTokens][numExperts] to top-K expert indices per token.

Parameters:

- `gateLogits`: Per-token router logits over all experts.

Returns: Per-token list of selected top-K expert IDs.

#### `ExpertParallelRouter.loadBalanceLoss(gateLogits: List<List<float>>) -> float`

Compute the Switch Transformer load-balancing auxiliary loss E * sum_i (f_i * P_i) (1.0 when perfectly balanced).

Parameters:

- `gateLogits`: Per-token router logits over all experts.

Returns: Scalar load-balancing auxiliary loss (>= 1.0 ideally near 1.0).

### `class DeviceMesh`

Multi-dimensional 3D/4D/5D Hybrid Parallelism DeviceMesh mapping global rank IDs to (DP, TP, PP, CP, EP) coordinates.

#### `DeviceMesh.init(dpSize: int, tpSize: int = 1, ppSize: int = 1, cpSize: int = 1, epSize: int = 1)`

Construct a DeviceMesh specifying Data, Tensor, Pipeline, Context, and Expert parallelism degrees.

Parameters:

- `dpSize`: Data parallel replicas (DDP / FSDP).
- `tpSize`: Tensor parallel degree (intra-node NVLink).
- `ppSize`: Pipeline parallel stages (inter-node).
- `cpSize`: Context / sequence parallel degree (Ring / Ulysses).
- `epSize`: Expert parallel degree for MoE models.

#### `DeviceMesh.worldSize() -> int`

Return total number of accelerators required by the mesh.

Returns: Product dpSize * tpSize * ppSize * cpSize * epSize.

#### `DeviceMesh.coordsOf(globalRank: int) -> List<int>`

Decode a global rank into [dpRank, tpRank, ppRank, cpRank, epRank] coordinates.

Parameters:

- `globalRank`: Zero-based rank in [0, worldSize()).

Returns: Five-element integer coordinate list [dp, tp, pp, cp, ep].

### `func estimateParallelMemoryMb(numParamsMillions: float, dpSize: int = 1, tpSize: int = 1, ppSize: int = 1, zeroStage: int = 0, mixedPrecision: bool = true) -> float`

Analytical per-GPU training memory estimator (MB) across DDP, ZeRO-1/2/3 (FSDP), Tensor Parallel, and Pipeline Parallel.

Parameters:

- `numParamsMillions`: Model parameter count in millions (for example, 7000.0 for a 7B LLM).
- `dpSize`: Data parallel degree.
- `tpSize`: Tensor parallel degree.
- `ppSize`: Pipeline parallel degree.
- `zeroStage`: ZeRO sharding stage (0 = DDP, 1 = optimizer states, 2 = +grads, 3 = +weights/FSDP).
- `mixedPrecision`: True for BF16/FP16 weights+grads with FP32 AdamW master states (16 bytes/param total), false for pure FP32.

Returns: Estimated per-device static model+grad+optimizer memory in megabytes.

### `func ddpSyncGrads(pg: ProcessGroup, rankParams: List<List<Tensor>>) -> nil`

Synchronize parameter gradients across data-parallel replicas in place via mean AllReduce.

Parameters:

- `pg`: Active ProcessGroup.
- `rankParams`: Parameter lists indexed by rank.

```up
import up.ml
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

### `class HpoRng`

Deterministic LCG pseudo-random helper used by HPO samplers and schedulers.

#### `HpoRng.init(seed: int)`

Initialize an HpoRng with a positive seed.

Parameters:

- `seed`: Initial RNG seed.

#### `HpoRng.nextFloat() -> float`

Draw a uniform float in [0.0, 1.0).

Returns: Uniform pseudo-random float.

#### `HpoRng.nextInt(lo: int, hi: int) -> int`

Draw a uniform integer in [lo, hi] inclusive.

Parameters:

- `lo`: Lower inclusive integer bound.
- `hi`: Upper inclusive integer bound.

Returns: Sampled integer.

#### `HpoRng.nextGaussian() -> float`

Draw an approximate standard normal N(0, 1) variate via Box-Muller transform.

Returns: Sampled Gaussian scalar.

### `class ParamSpec`

Definition of a single hyperparameter dimension in a SearchSpace.

#### `ParamSpec.init(name: str, kind: str, low: float, high: float, choices: List<str>, gridSteps: int = 3)`

Construct a ParamSpec describing a continuous, log-continuous, integer, or categorical parameter.

Parameters:

- `name`: Unique parameter name.
- `kind`: One of "float", "log_float", "int", or "categorical".
- `low`: Lower bound (ignored for categorical).
- `high`: Upper bound (ignored for categorical).
- `choices`: Categorical string choices (empty for numeric parameters).
- `gridSteps`: Number of grid points used by GridSampler for numeric parameters.

#### `ParamSpec.fromUnit(u: float) -> float`

Map a normalized coordinate u in [0, 1] into this parameter's numeric representation.

Parameters:

- `u`: Normalized value in [0, 1].

Returns: Decoded numeric value (index for categorical).

#### `ParamSpec.toUnit(val: float) -> float`

Map a parameter's numeric value back into the normalized unit interval [0, 1].

Parameters:

- `val`: Parameter value (or category index for categorical).

Returns: Normalized coordinate in [0, 1].

### `class SearchSpace`

Collection of hyperparameter dimensions defining an HPO search space.

#### `SearchSpace.init()`

Initialize an empty SearchSpace.

#### `SearchSpace.addFloat(name: str, low: float, high: float, gridSteps: int = 3) -> nil`

Register a uniform continuous float hyperparameter.

Parameters:

- `name`: Parameter name.
- `low`: Lower bound.
- `high`: Upper bound.
- `gridSteps`: Discretization count for GridSampler.

#### `SearchSpace.addLogFloat(name: str, low: float, high: float, gridSteps: int = 3) -> nil`

Register a log-uniform continuous float hyperparameter (ideal for learning rates and weight decay).

Parameters:

- `name`: Parameter name.
- `low`: Positive lower bound.
- `high`: Positive upper bound.
- `gridSteps`: Discretization count for GridSampler.

#### `SearchSpace.addInt(name: str, low: int, high: int, gridSteps: int = 3) -> nil`

Register an integer hyperparameter in [low, high].

Parameters:

- `name`: Parameter name.
- `low`: Lower integer bound.
- `high`: Upper integer bound.
- `gridSteps`: Discretization count for GridSampler.

#### `SearchSpace.addCategorical(name: str, choices: List<str>) -> nil`

Register a categorical string hyperparameter.

Parameters:

- `name`: Parameter name.
- `choices`: Non-empty list of allowed string labels.

#### `SearchSpace.dim() -> int`

Return the number of dimensions in the search space.

Returns: Parameter count.

### `class TrialConfig`

Concrete sampled hyperparameter assignment for a single HPO trial.

#### `TrialConfig.init()`

Initialize an empty TrialConfig.

#### `TrialConfig.getFloat(name: str) -> float`

Read a floating-point hyperparameter by name.

Parameters:

- `name`: Parameter name.

Returns: Float value (or 0.0 if absent).

#### `TrialConfig.getInt(name: str) -> int`

Read an integer hyperparameter by name.

Parameters:

- `name`: Parameter name.

Returns: Rounded integer value.

#### `TrialConfig.getStr(name: str) -> str`

Read a categorical string hyperparameter by name.

Parameters:

- `name`: Parameter name.

Returns: Categorical choice string (or empty string if absent).

#### `TrialConfig.describe(space: SearchSpace) -> str`

Format this configuration into a concise human-readable key=value string.

Parameters:

- `space`: SearchSpace defining parameter order and types.

Returns: Formatted summary string.

### `func decodeUnitConfig(space: SearchSpace, unitVec: List<float>) -> TrialConfig`

Build a TrialConfig by decoding a normalized unit-cube vector against a SearchSpace.

Parameters:

- `space`: SearchSpace definition.
- `unitVec`: Normalized coordinates in [0, 1] of length space.dim().

Returns: Decoded TrialConfig.

### `class TrialResult`

Recorded outcome of one evaluated or pruned HPO trial.

#### `TrialResult.init(trialId: int, config: TrialConfig, score: float, status: str = "completed")`

Construct a TrialResult.

Parameters:

- `trialId`: Zero-based sequential trial index.
- `config`: Evaluated hyperparameter configuration.
- `score`: Objective metric value.
- `status`: Outcome tag ("completed" or "pruned").

### `class HpoStudy`

Experiment tracker storing HPO trials, finding the best configuration, and computing parameter importance.

#### `HpoStudy.init(name: str, space: SearchSpace, minimize: bool = true)`

Initialize an HpoStudy for minimization or maximization over a SearchSpace.

Parameters:

- `name`: Study identifier.
- `space`: Hyperparameter search space.
- `minimize`: True to minimize the objective (for example, loss); false to maximize (for example, accuracy).

#### `HpoStudy.record(config: TrialConfig, score: float, status: str = "completed") -> TrialResult`

Record a completed or pruned trial result into the study history.

Parameters:

- `config`: Evaluated TrialConfig.
- `score`: Final objective value.
- `status`: Outcome tag ("completed" or "pruned").

Returns: Newly created TrialResult.

#### `HpoStudy.isBetter(a: float, b: float) -> bool`

Return true when score a is strictly better than score b under this study's direction.

Parameters:

- `a`: First objective value.
- `b`: Second objective value.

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

#### `GridSampler.init(space: SearchSpace)`

Construct a GridSampler enumerating all grid combinations in space.

Parameters:

- `space`: SearchSpace whose specs define gridSteps or choices.

#### `GridSampler.totalPoints() -> int`

Return the total number of grid points.

Returns: Grid cardinality.

#### `GridSampler.suggest() -> TrialConfig`

Return the next grid TrialConfig (wrapping around after a full sweep).

Returns: Next TrialConfig.

### `class RandomSampler`

Uniform / log-uniform Random Search sampler (Bergstra & Bengio).

#### `RandomSampler.init(space: SearchSpace, seed: int = 42)`

Construct a RandomSampler with a deterministic seed.

Parameters:

- `space`: Target SearchSpace.
- `seed`: PRNG seed.

#### `RandomSampler.suggest() -> TrialConfig`

Sample a single random TrialConfig from the search space.

Returns: Sampled TrialConfig.

### `class TpeSampler`

Tree-structured Parzen Estimator (TPE) Bayesian hyperparameter sampler (Optuna algorithm).

#### `TpeSampler.init(space: SearchSpace, seed: int = 42, startupTrials: int = 6, gamma: float = 0.25, numCandidates: int = 24)`

Construct a TpeSampler with configurable startup exploration and quantile split gamma.

Parameters:

- `space`: SearchSpace to optimize.
- `seed`: PRNG seed.
- `startupTrials`: Number of initial random trials before KDE modeling starts.
- `gamma`: Quantile fraction of best trials forming the good density l(x) (defaults to 0.25).
- `numCandidates`: Number of candidate draws scored by l(x)/g(x) per suggestion.

#### `TpeSampler.kde1d(x: float, samples: List<float>, bandwidth: float) -> float`

Evaluate a 1D Gaussian Parzen window density plus uniform prior at coordinate x.

Parameters:

- `x`: Query coordinate in [0, 1].
- `samples`: Observed coordinates in [0, 1].
- `bandwidth`: Kernel standard deviation.

Returns: Positive density estimate.

#### `TpeSampler.suggest(study: HpoStudy) -> TrialConfig`

Suggest the next TrialConfig maximizing the TPE Expected Improvement proxy l(x) / g(x).

Parameters:

- `study`: HpoStudy containing past trial observations.

Returns: Suggested TrialConfig.

### `func hpoSolveLinear(a: List<List<float>>, b: List<float>) -> List<float>`

Solve a small dense linear system A * x = b via Gaussian elimination with partial pivoting.

Parameters:

- `a`: Matrix A as n x n list of lists (cloned internally).
- `b`: Right-hand-side vector of length n.

Returns: Solution vector x of length n.

### `class BayesianGpSampler`

Gaussian Process Bayesian Optimization sampler using an RBF kernel with UCB / EI acquisition.

#### `BayesianGpSampler.init(space: SearchSpace, seed: int = 101, lengthScale: float = 0.35, noiseVar: float = 1e-4, kappa: float = 1.96, startupTrials: int = 4)`

Construct a BayesianGpSampler with RBF kernel length scale, observation noise, and exploration weight kappa.

Parameters:

- `space`: SearchSpace to optimize.
- `seed`: PRNG seed.
- `lengthScale`: RBF kernel length scale in unit coordinates (defaults to 0.35).
- `noiseVar`: Observation noise variance for numerical stability (defaults to 1e-4).
- `kappa`: Upper/Lower Confidence Bound exploration multiplier (defaults to 1.96).
- `startupTrials`: Initial random warmup trials before GP fitting.

#### `BayesianGpSampler.rbf(a: List<float>, b: List<float>) -> float`

Evaluate the squared-exponential RBF kernel between two unit-cube points.

Parameters:

- `a`: First unit vector.
- `b`: Second unit vector.

Returns: Kernel similarity in (0, 1].

#### `BayesianGpSampler.suggest(study: HpoStudy, numCandidates: int = 48) -> TrialConfig`

Suggest the next TrialConfig maximizing the GP acquisition score (UCB for maximize, LCB for minimize).

Parameters:

- `study`: HpoStudy containing past evaluations.
- `numCandidates`: Random candidate pool evaluated against the GP posterior.

Returns: Next TrialConfig.

### `class MedianPruner`

Early-stopping Median Pruner that stops unpromising trials whose intermediate score trails the median.

#### `MedianPruner.init(warmupSteps: int = 2, minTrials: int = 3, minimize: bool = true)`

Initialize a MedianPruner.

Parameters:

- `warmupSteps`: Minimum intermediate step before pruning can trigger.
- `minTrials`: Minimum prior observations at a step before pruning is enabled.
- `minimize`: True when lower intermediate metrics are better.

#### `MedianPruner.shouldPrune(step: int, value: float) -> bool`

Report an intermediate metric at a given step and check whether the trial should be pruned.

Parameters:

- `step`: Zero-based intermediate epoch or step index.
- `value`: Observed intermediate metric value.

Returns: True if the trial should be pruned early.

### `class SuccessiveHalvingScheduler`

Multi-fidelity Successive Halving / ASHA resource scheduler promoting top 1/eta configurations per rung.

#### `SuccessiveHalvingScheduler.init(minResource: int = 1, maxResource: int = 27, eta: int = 3, minimize: bool = true)`

Initialize a SuccessiveHalvingScheduler.

Parameters:

- `minResource`: Starting resource budget per trial (for example, 1 epoch).
- `maxResource`: Maximum resource budget (for example, 27 epochs).
- `eta`: Reduction factor per rung (typically 2 or 3).
- `minimize`: True when lower scores are better.

#### `SuccessiveHalvingScheduler.rungs() -> List<int>`

Compute the list of resource rungs [minResource, minResource*eta, ..., maxResource].

Returns: Ordered integer resource levels.

#### `SuccessiveHalvingScheduler.promoteIndices(scores: List<float>) -> List<int>`

Select the indices of the top 1/eta performing candidates to promote to the next rung.

Parameters:

- `scores`: Objective scores for the current rung's active candidates.

Returns: Sorted list of promoted candidate indices.

### `class HyperbandBracket`

Hyperband bracket specification pairing initial configuration count with starting resource.

#### `HyperbandBracket.init(bracketId: int, numConfigs: int, initResource: int)`

Construct a HyperbandBracket.

Parameters:

- `bracketId`: Bracket index s from sMax down to 0.
- `numConfigs`: Initial number of configurations allocated to this bracket.
- `initResource`: Starting resource budget per configuration in this bracket.

### `class HyperbandScheduler`

Hyperband multi-bracket scheduler balancing exploration (many short trials) and exploitation (fewer long trials).

#### `HyperbandScheduler.init(maxResource: int = 81, eta: int = 3)`

Initialize a HyperbandScheduler.

Parameters:

- `maxResource`: Maximum resource per configuration (for example, 81 epochs).
- `eta`: Reduction factor (typically 3).

#### `HyperbandScheduler.brackets() -> List<HyperbandBracket>`

Generate all Hyperband brackets from sMax (most aggressive pruning) down to 0 (full budget).

Returns: Ordered list of HyperbandBracket plans.

### `class PbtScheduler`

Population-Based Training (PBT) scheduler that periodically exploits top workers and perturbs hyperparameters.

#### `PbtScheduler.init(exploitFraction: float = 0.25, perturbLow: float = 0.8, perturbHigh: float = 1.2, minimize: bool = true, seed: int = 77)`

Initialize a PbtScheduler.

Parameters:

- `exploitFraction`: Fraction of top/bottom workers eligible for exploit-and-explore (defaults to 0.25).
- `perturbLow`: Multiplicative shrink factor (defaults to 0.8).
- `perturbHigh`: Multiplicative growth factor (defaults to 1.2).
- `minimize`: True when lower scores are better.
- `seed`: Deterministic RNG seed.

#### `PbtScheduler.stepPopulation(hyperparams: List<float>, scores: List<float>, low: float, high: float) -> List<float>`

Perform one PBT exploit-and-explore generation on a population of hyperparameter scalars.

Parameters:

- `hyperparams`: Current hyperparameter value per worker (for example, learning rates).
- `scores`: Current validation score per worker.
- `low`: Minimum allowed hyperparameter value.
- `high`: Maximum allowed hyperparameter value.

Returns: Updated hyperparameter vector for the next training epoch.

## Visualization & Live Progress {#viz}

Source: `src/viz.up`. In-place animated for-loop ProgressBar, Unicode sparklines, terminal ASCII line charts, confusion matrices, SVG/CSV exporters, and up.num interop.

### `func sparkline(values: List<float>) -> str`

Render a list of scalar metrics into a compact single-line Unicode sparkline.

Parameters:

- `values`: Sequence of scalar measurements (for example, per-step training loss).

Returns: Unicode block sparkline string (using ▁▂▃▄▅▆▇█).

```up
import up.ml
func main() {
    print(sparkline([0.9, 0.7, 0.5, 0.35, 0.2, 0.12, 0.08]))
}
```

### `func formatDurationMs(ms: int) -> str`

Format a duration in milliseconds into a human-readable compact ETA string.

Parameters:

- `ms`: Duration in milliseconds.

Returns: Formatted string such as "00:12" or "1.4s".

### `class ProgressBar`

Live in-place animated progress bar for training and evaluation for-loops.

#### `ProgressBar.init(total: int, width: int = 24, title: str = "train", quiet: bool = false)`

Initialize a ProgressBar for a fixed-length training or evaluation loop.

Parameters:

- `total`: Total number of iterations in the loop (clamped to >= 1).
- `width`: Visual bar width in characters (defaults to 24).
- `title`: Short label displayed before the bar (defaults to "train").
- `quiet`: When true, suppresses stdout writes (useful for silent tests or batch logs).

#### `ProgressBar.renderLine(step: int, metricsText: str = "") -> str`

Render a single progress line string with spinner, bar, percentage, rate, ETA, sparkline, and metrics.

Parameters:

- `step`: One-based completed step count in [0, total].
- `metricsText`: Formatted metrics text such as "loss=0.142 lr=0.003".

Returns: Formatted single-line progress string without trailing newline.

#### `ProgressBar.update(step: int, metricVal: float, metricsText: str = "") -> nil`

Advance the progress bar in-place using ANSI carriage return and flush stdout.

Parameters:

- `step`: One-based completed step index.
- `metricVal`: Primary scalar metric (for example, loss) appended to the inline sparkline.
- `metricsText`: Human-readable metrics suffix.

#### `ProgressBar.finish(summaryText: str = "") -> nil`

Finalize the progress bar at 100 percent and emit a trailing newline.

Parameters:

- `summaryText`: Optional final summary metrics suffix.

### `func asciiLineChart(values: List<float>, width: int = 44, height: int = 8, title: str = "Metric Curve") -> str`

Render a multi-line terminal ASCII/Unicode line chart for loss or reward trajectories.

Parameters:

- `values`: Ordered scalar values to plot.
- `width`: Plot canvas width in columns (clamped to >= 16).
- `height`: Plot canvas height in rows (clamped to >= 4).
- `title`: Chart header title.

Returns: Multi-line formatted terminal chart string.

```up
import up.ml
func main() {
    print(asciiLineChart([1.0, 0.72, 0.45, 0.28, 0.15, 0.08], 32, 6, "Training Loss"))
}
```

### `func confusionMatrixAscii(yTrue: List<int>, yPred: List<int>, numClasses: int) -> str`

Render a formatted terminal confusion matrix table for multi-class classification outputs.

Parameters:

- `yTrue`: Ground-truth integer class labels.
- `yPred`: Predicted integer class labels.
- `numClasses`: Total number of classes.

Returns: Formatted multi-line confusion matrix table.

### `func exportLossCurveSvg(trainVals: List<float>, valVals: List<float>, title: str, subtitle: str, dark: bool = true) -> str`

Export a clean dual-series (train + optional validation) SVG training curve.

Parameters:

- `trainVals`: Training metric series (for example, loss per step).
- `valVals`: Optional validation metric series (may be empty).
- `title`: Chart title.
- `subtitle`: Subtitle metadata.
- `dark`: When true, emits a dark-mode monochrome palette; otherwise light-mode.

Returns: Self-contained SVG markup string.

### `func exportMetricsCsv(path: str, headers: List<str>, rows: List<List<float>>) -> int`

Export training metrics to a CSV file consumable by up.num, up.plot, or external analysis tools.

Parameters:

- `path`: Destination CSV file path.
- `headers`: Column names (for example, ["step", "train_loss", "val_loss", "lr"]).
- `rows`: 2D row-major numeric values matching headers.

Returns: Number of bytes written.

### `func tensorToNdArrayView(t: Tensor) -> NdArrayView`

Wrap a Tensor's backing buffer as an up.num-compatible strided NdArrayView without copying.

Parameters:

- `t`: Source up.ml Tensor.

Returns: Zero-copy NdArrayView sharing shape and backing float list.

### `func ndArrayViewToTensor(eng: AutogradEngine, view: NdArrayView, requiresGrad: bool = false) -> Tensor`

Materialize an up.num-compatible NdArrayView into an AutogradEngine Tensor.

Parameters:

- `eng`: Target AutogradEngine.
- `view`: Source NdArrayView.
- `requiresGrad`: Whether gradients should be tracked on the created Tensor.

Returns: Newly registered Tensor on eng.

## Edge Serving & Quantization {#serving}

Source: `src/serving.up`. INT8/INT4 post-training linear quantization, dynamic batching, latency telemetry, and OpenAI JSON/SSE serving.

### `class QuantizedLinearInt8`

Per-channel symmetric INT8 quantized linear projection layer for low-memory inference.

#### `QuantizedLinearInt8.init(weights: List<float>, outDim: int, inDim: int)`

Quantize a flat FP32 weight matrix of shape [outDim, inDim] into symmetric INT8 channels.

Parameters:

- `weights`: Flat row-major FP32 weight values.
- `outDim`: Output feature dimension.
- `inDim`: Input feature dimension.

#### `QuantizedLinearInt8.matvec(x: List<float>) -> List<float>`

Compute a dequantized matrix-vector product against input vector x.

Parameters:

- `x`: Input activation vector of length inDim.

Returns: Output vector of length outDim.

#### `QuantizedLinearInt8.compressionRatio() -> float`

Return the storage compression ratio of INT8 weights plus scales relative to FP32.

Returns: Compression ratio (approximately 4x for large layers).

#### `QuantizedLinearInt8.dequantizeMse(origWeights: List<float>) -> float`

Compute Mean Squared Error between original FP32 weights and dequantized INT8 weights.

Parameters:

- `origWeights`: Original flat FP32 weights of length outDim * inDim.

Returns: Dequantization MSE scalar.

### `class QuantizedLinearInt4`

Group-wise symmetric INT4 quantized linear projection layer for compact edge deployment.

#### `QuantizedLinearInt4.init(weights: List<float>, outDim: int, inDim: int, groupSize: int)`

Quantize a flat FP32 weight matrix into symmetric INT4 groups of size groupSize.

Parameters:

- `weights`: Flat row-major FP32 weight values.
- `outDim`: Output feature dimension.
- `inDim`: Input feature dimension.
- `groupSize`: Number of consecutive weights sharing each scale factor.

#### `QuantizedLinearInt4.matvec(x: List<float>) -> List<float>`

Compute a group-dequantized matrix-vector product against input vector x.

Parameters:

- `x`: Input activation vector of length inDim.

Returns: Output vector of length outDim.

#### `QuantizedLinearInt4.compressionRatio() -> float`

Return the storage compression ratio of packed INT4 weights plus group scales relative to FP32.

Returns: Compression ratio (approaching 8x for large group sizes).

#### `QuantizedLinearInt4.dequantizeMse(origWeights: List<float>) -> float`

Compute Mean Squared Error between original FP32 weights and dequantized INT4 weights.

Parameters:

- `origWeights`: Original flat FP32 weights of length outDim * inDim.

Returns: Dequantization MSE scalar.

### `class EdgeServingEngine`

Lightweight edge serving formatter for OpenAI-compatible chat completion and SSE responses.

#### `EdgeServingEngine.init(modelName: str, maxContext: int)`

Create an EdgeServingEngine for the specified model identifier and context window.

Parameters:

- `modelName`: Public model name reported in JSON responses.
- `maxContext`: Maximum supported context length in tokens.

#### `EdgeServingEngine.formatCompletionResponse(id: str, text: str, promptTokens: int, completionTokens: int) -> str`

Serialize a complete OpenAI-compatible chat.completion JSON payload with usage counters.

Parameters:

- `id`: Unique completion identifier.
- `text`: Assistant message content.
- `promptTokens`: Number of input prompt tokens.
- `completionTokens`: Number of generated output tokens.

Returns: JSON string ready for HTTP response bodies.

#### `EdgeServingEngine.formatSseDelta(id: str, tokenText: str) -> str`

Serialize a single Server-Sent Events streaming token delta frame.

Parameters:

- `id`: Unique completion identifier.
- `tokenText`: Incremental token text emitted in this chunk.

Returns: Formatted SSE line ending with double newline.

### `class LatencyTelemetry`

Request latency recorder computing exact p50, p95, p99, mean, and max percentiles.

#### `LatencyTelemetry.init()`

Initialize an empty LatencyTelemetry collector.

#### `LatencyTelemetry.recordUs(latencyUs: float) -> nil`

Record a single observed request latency in microseconds.

Parameters:

- `latencyUs`: Elapsed duration in microseconds.

#### `LatencyTelemetry.count() -> int`

Return the number of recorded latency samples.

Returns: Sample count.

#### `LatencyTelemetry.meanUs() -> float`

Compute the arithmetic mean latency in microseconds across all samples.

Returns: Mean latency in microseconds (0.0 when empty).

#### `LatencyTelemetry.percentileUs(p: float) -> float`

Compute an arbitrary percentile in [0.0, 1.0] (for example, 0.50, 0.95, 0.99).

Parameters:

- `p`: Percentile quantile in [0.0, 1.0].

Returns: Latency at quantile p in microseconds.

#### `LatencyTelemetry.p50Us() -> float { return this.percentileUs(0.50) }`

Return the median (p50) latency in microseconds.

Returns: p50 latency in microseconds.

#### `LatencyTelemetry.p95Us() -> float { return this.percentileUs(0.95) }`

Return the 95th percentile (p95) latency in microseconds.

Returns: p95 latency in microseconds.

#### `LatencyTelemetry.p99Us() -> float { return this.percentileUs(0.99) }`

Return the 99th percentile (p99) latency in microseconds.

Returns: p99 latency in microseconds.

### `class BatchInferenceQueue`

Bounded FIFO batch inference queue pairing request batching with EdgeServingEngine formatting.

#### `BatchInferenceQueue.init(maxBatchSize: int)`

Initialize a BatchInferenceQueue with an upper bound on batch size.

Parameters:

- `maxBatchSize`: Maximum number of requests flushed per dispatch batch.

#### `BatchInferenceQueue.enqueue(reqId: str, prompt: str) -> nil`

Enqueue a single inference request identifier and prompt text.

Parameters:

- `reqId`: Request identifier.
- `prompt`: Input prompt text.

#### `BatchInferenceQueue.pendingCount() -> int`

Return the number of requests currently waiting in the queue.

Returns: Pending request count.

#### `BatchInferenceQueue.flushBatch(engine: EdgeServingEngine, latencyUsPerItem: float) -> List<str>`

Pop up to maxBatchSize requests, format OpenAI completion payloads, and record telemetry.

Parameters:

- `engine`: EdgeServingEngine used to serialize responses.
- `latencyUsPerItem`: Simulated or measured per-item serving latency in microseconds.

Returns: List of formatted JSON response strings for the flushed batch.
