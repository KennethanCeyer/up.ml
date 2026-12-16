# up.ml API Reference

Complete API reference across all 12 modules in `up.ml`.

## Modules

- [Entry Point (`src/mod.up`)](#mod): Unified module re-exports and package version query.
- [Devices & Backends (`src/device.up`)](#device): Hardware backend probing (CPU, CUDA, MPS, TPU, ROCm, Vulkan, XPU) and lexical device scopes.
- [Autograd & Tensors (`src/tensor.up`)](#tensor): N-dimensional Tensor, reverse-mode tape AutogradEngine, activations, norms, convolutions, and losses.
- [Neural Networks (`src/nn.up`)](#nn): Linear, LayerNorm, RMSNorm, Embedding, Conv2d, CNN, RNN, LSTM, GRU, SelfAttention, and TransformerBlock.
- [Optimizers & Schedules (`src/optim.up`)](#optim): SGD with momentum, AdamW with decoupled weight decay, gradient norm clipping, and cosine warmup.
- [LLM Inference (`src/llm.up`)](#llm): Llama, Qwen2/2.5/3, and Gemma2/3 decoder architectures with RoPE, GQA, SwiGLU/GeGLU, KV-Cache, and BF16 runner.
- [Weights & Tokenizers (`src/weights.up`)](#weights): HuggingFace safetensors (F32/F16/BF16), GGUF v2/v3 headers, and linear-time tokenizer.json BPE/SentencePiece engine.
- [Fine-Tuning & Alignment (`src/finetune.up`)](#finetune): Low-Rank Adaptation (LoRA) linear wrappers, weight merging, and Direct Preference Optimization (DPO) loss.
- [Classical ML (`src/regression.up`)](#regression): StandardScaler, Ridge/Lasso LinearRegression, LogisticRegression, KMeans, and R2/RMSE/MAE/accuracy metrics.
- [Reinforcement Learning (`src/rl.up`)](#rl): Bandit and CartPole environments, GAE, PPO clipped surrogate, GRPO group advantages, and DQN agent.
- [Distributed Training (`src/distributed.up`)](#distributed): ProcessGroup collectives (AllReduce, Broadcast, AllGather), ZeRO parameter sharding, and DDP gradient sync.
- [Edge Serving & Quantization (`src/serving.up`)](#serving): INT8/INT4 post-training linear quantization and OpenAI-compatible JSON and SSE response formatting.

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

Variants: `Add`, `Sub`, `Mul`, `Scale`, `Matmul`, `AddBias`, `Linear`, `Relu`, `Gelu`, `Silu`, `Sigmoid`, `Tanh`, `Sum`, `Mean`, `Reshape`, `Transpose2D`, `Softmax`, `LayerNorm`, `RmsNorm`, `Embedding`, `Conv2d`, `MaxPool2d`, `MseLoss`, `HuberLoss`, `CrossEntropy`

### `func mlComputeSize(shape: List<int>) -> int`

Compute the total number of scalar elements for a given tensor shape.

Parameters:

- `shape`: Dimension sizes along each axis.

Returns: Product of all dimension sizes.

### `class Tensor`

N-dimensional floating-point tensor carrying shape, data, gradient buffer, and device placement.

#### `Tensor.init(id: int, shape: List<int>, data: List<float>, requiresGrad: bool, dev: Device)`

Construct a Tensor with an explicit tape ID, shape, backing buffer, and device.

Parameters:

- `id`: AutogradEngine tensor identifier.
- `shape`: Tensor dimensions.
- `data`: Flat row-major element values.
- `requiresGrad`: Whether gradients should be accumulated during backward.
- `dev`: Compute device descriptor.

#### `Tensor.zeroGrad() -> nil`

Reset every element of the gradient buffer to 0.0.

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

## Neural Networks {#nn}

Source: `src/nn.up`. Linear, LayerNorm, RMSNorm, Embedding, Conv2d, CNN, RNN, LSTM, GRU, SelfAttention, and TransformerBlock.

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

Source: `src/optim.up`. SGD with momentum, AdamW with decoupled weight decay, gradient norm clipping, and cosine warmup.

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

## Fine-Tuning & Alignment {#finetune}

Source: `src/finetune.up`. Low-Rank Adaptation (LoRA) linear wrappers, weight merging, and Direct Preference Optimization (DPO) loss.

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

### `func dpoLossScalar(piChosenLogp: float, piRejectedLogp: float, refChosenLogp: float, refRejectedLogp: float, beta: float) -> float`

Compute the scalar Direct Preference Optimization loss for a chosen/rejected log-probability pair.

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

## Classical ML {#regression}

Source: `src/regression.up`. StandardScaler, Ridge/Lasso LinearRegression, LogisticRegression, KMeans, and R2/RMSE/MAE/accuracy metrics.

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

Source: `src/rl.up`. Bandit and CartPole environments, GAE, PPO clipped surrogate, GRPO group advantages, and DQN agent.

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

### `func computeGae(rewards: List<float>, values: List<float>, dones: List<float>, gamma: float, lam: float) -> List<float>`

Compute Generalized Advantage Estimation (GAE) over a rollout trajectory.

Parameters:

- `rewards`: Per-step rewards.
- `values`: Per-step value function estimates.
- `dones`: Per-step terminal flags (1.0 when terminal, 0.0 otherwise).
- `gamma`: Discount factor in (0, 1].
- `lam`: GAE lambda smoothing factor in [0, 1].

Returns: Per-step advantage estimates.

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

## Distributed Training {#distributed}

Source: `src/distributed.up`. ProcessGroup collectives (AllReduce, Broadcast, AllGather), ZeRO parameter sharding, and DDP gradient sync.

### `class ProcessGroup`

Collective communication group for multi-rank data and model parallel training.

#### `ProcessGroup.init(worldSize: int, backend: str)`

Initialize a ProcessGroup with the given world size and transport backend.

Parameters:

- `worldSize`: Total number of participating ranks (clamped to at least 1).
- `backend`: Backend identifier such as "nccl", "gloo", or "ring".

#### `ProcessGroup.allReduceMean(gradsByRank: List<List<float>>) -> List<List<float>>`

Average gradient buffers across all ranks and return synchronized copies per rank.

Parameters:

- `gradsByRank`: Gradient vectors indexed by rank.

Returns: Synchronized mean gradient vectors for every rank.

#### `ProcessGroup.broadcast(srcData: List<float>) -> List<List<float>>`

Replicate a source buffer from rank 0 to every rank in the process group.

Parameters:

- `srcData`: Source parameter or tensor buffer.

Returns: List of cloned buffers, one per rank.

#### `ProcessGroup.allGather(shards: List<List<float>>) -> List<float>`

Concatenate parameter or activation shards from all ranks into a flat buffer.

Parameters:

- `shards`: Per-rank shard buffers.

Returns: Concatenated full buffer.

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

## Edge Serving & Quantization {#serving}

Source: `src/serving.up`. INT8/INT4 post-training linear quantization and OpenAI-compatible JSON and SSE response formatting.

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
