# up.ml: JAX & PyTorch 1:1 Parity Matrix & up-Native Architecture

`up.ml` pairs a **PyTorch-style dynamic autograd & `nn.Module` ecosystem** with **JAX-style functional transforms, PyTrees, stateless PRNG, and `jit` fusion**, engineered specifically around **`up`'s 5 native language strengths**.

---

## 1. Five `up`-Native Architectural Pillars

### Pillar 1 & 2: Receiver Extensions, Fluent Chaining & Trailing-Block Scopes

Construct tensors directly from native `up` slices or `up.num` views via receiver extensions (`[float].toTensor()`, `[[float]].toTensor()`, `NdArrayView.toTensor()`), chain differentiable N-D operations fluently, and use trailing-block contexts (`noGradScope { ... }`, `enableGradScope { ... }`, `withDeviceScope(dev) { ... }`, `autocastScope("bf16") { ... }`, `sequential { s => ... }`):

```up
import up.ml

func main() {
    x = [[1.0, -0.5, 0.2], [0.4, 0.8, -0.3]].toTensor()
    w1 = randn([3, 6], seed = 7, scale = 0.3, requiresGrad = true)
    b1 = zeros([6], requiresGrad = true)
    w2 = randn([6, 2], seed = 11, scale = 0.3, requiresGrad = true)
    b2 = zeros([2], requiresGrad = true)

    # Fluent N-D chain with broadcasting, GELU, dropout & CrossEntropyLoss
    logits = x.matmul(w1).add(b1).gelu().dropout(0.1, training = true).matmul(w2).add(b2)
    loss = CrossEntropyLoss(labelSmoothing = 0.05).forward(logits, [0, 1])
    loss.backward()

    # Zero-overhead inference under trailing-block noGradScope & autocastScope
    noGradScope {
        autocastScope("bf16") {
            probs = x.matmul(w1).add(b1).gelu().matmul(w2).add(b2).softmax(dim = -1)
            print("loss:", loss.item(), "dtype:", probs.dtype, "gradTracked:", probs.requiresGrad)
        }
    }
}
```

Declarative `sequential { s => ... }` model building with PyTorch-style `AdamW` & `WarmupCosineLR`:

```up
import up.ml

func main() {
    model = sequential { s =>
        _ = s.add(Linear(2, 8, seed = 11).asModule())
             .add(geluModule())
             .add(Linear(8, 2, seed = 23).asModule())
    }
    opt = AdamW(model.parameters(), lr = 0.05, weightDecay = 0.01)
    sched = WarmupCosineLR(0.05, warmupSteps = 5, totalSteps = 20, minLr = 0.005)
    xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]].toTensor()
    ce = CrossEntropyLoss()

    for step in range(20) {
        opt.setLr(sched.step())
        opt.zeroGrad()
        loss = ce.forward(model.forward(xs), [0, 1, 1, 0])
        loss.backward()
        opt.step()
    }
    print("params:", model.asModule().numParameters(), "finalLoss:", ce.forward(model.forward(xs), [0, 1, 1, 0]).item())
}
```

### Pillar 3: `upflow` Parallelism (`MlFlowPool`, `AsyncDataLoader`, RL Rollouts, Async Checkpoints)

Every concurrent pipeline uses real multi-threaded `up` / `down` (`UpFlow<int>`) workers over shared zero-copy C buffers:

```up
import file
import up.ml

func main() {
    pool = MlFlowPool(workers = 2)
    a = randn([16, 16], seed = 3, scale = 0.2)
    b = randn([16, 16], seed = 5, scale = 0.2)
    c = pool.parallelMatmul(a, b)

    # Concurrent RL environment rollouts across upflow worker threads
    rollout = parallelRolloutEpisodes(numWorkers = 2, episodesPerWorker = 3, maxSteps = 20, seed = 42)

    # Prefetching AsyncDataLoader backed by upflow + MlPipe
    dl = AsyncDataLoader(randn([12, 4], seed = 9), zeros([12, 1]), batchSize = 4, shuffle = true, prefetchWorkers = 2)
    batches = 0
    while dl.hasNext() {
        _ = dl.nextBatch()
        batches += 1
    }
    print("parMatmul:", c.shape[0], "rolloutSteps:", rollout.totalSteps, "batches:", batches)
}
```

### Pillar 4: Lazy Execution Graph, Operator Fusion & JAX-Style `jit`

`Tensor.lazy()` builds a fusion graph that automatically collapses `mul + add -> FMA`, `linear + bias + relu/gelu/silu` into a single 4-way AVX2 row-panel GEMM epilogue, `residual + layerNorm` into one pass, and `logSoftmax + nllLoss` into online LogSumExp cross-entropy. `jit(fn)` traces once and reuses `FusedBufferPool` scratch memory across calls:

```up
import up.ml

func main() {
    x = randn([8, 16], seed = 1, scale = 0.3)
    w = randn([16, 16], seed = 2, scale = 0.2)
    b = zeros([16])
    res = randn([8, 16], seed = 3, scale = 0.2)
    gam = ones([16]); bet = zeros([16])

    compiled = jit((t: Tensor) => t.lazy().linear(w, b).gelu().residualLayerNorm(res, gam, bet))
    y1 = compiled.call(x)
    y2 = compiled.call(x)
    st = compiled.stats()
    print("kernels:", st.fusedKernels, "eliminatedIntermediates:", st.eliminatedIntermediates, "cacheHits:", compiled.cacheHits, "y0:", y2.data[0])
}
```

### Pillar 5: Reactive `watch` / `.stream()` Telemetry & Control (`ReactiveTrainer`)

Wire declarative early stopping, NaN/Inf anomaly guards, EMA/windowed smoothing, gradient-spike filters, and periodic async checkpointing directly onto `trainer.loss`, `trainer.step`, `trainer.lr`, and `trainer.gradNorm`:

```up
import up.ml

func main() {
    trainer = ReactiveTrainer().enableEarlyStopping(patience = 3, minDelta = 1e-3).enableNanGuard()
    emaLoss = trainer.loss.stream().ema(0.5).collect()
    spikes = trainer.gradNorm.stream().filter((g: float) => g > 5.0).map((g: float) => g * 2.0).collect()

    trainer.recordStep(1, 1.2, 1e-3, 1.4)
    trainer.recordStep(2, 0.7, 1e-3, 7.5)
    trainer.recordStep(3, 0.7, 1e-3, 1.1)
    trainer.recordStep(4, 0.7, 1e-3, 1.0)
    trainer.recordStep(5, 0.7, 1e-3, 0.9)
    print("stopped:", trainer.shouldStop, "emaLast:", emaLoss.last(), "spikes:", spikes.count())
}
```

---

## 2. 1:1 Parity Matrix: `up.ml` vs PyTorch vs JAX

### A. N-D Autograd Tensor Engine & Broadcasting

| Capability | PyTorch (`torch`) | JAX (`jax.numpy`) | `up.ml` |
|---|---|---|---|
| Tensor from slice / array | `torch.tensor(xs)` | `jnp.array(xs)` | `[float].toTensor()`, `[[float]].toTensor()`, `NdArrayView.toTensor()` |
| Factories | `zeros`, `ones`, `full`, `randn`, `rand`, `arange`, `linspace`, `eye` | `jnp.zeros`, `ones`, `full`, `arange`, `linspace`, `eye` | `zeros`, `ones`, `full`, `randn`, `rand`, `arange`, `linspace`, `eye` |
| N-D Broadcast Arithmetic | `+`, `-`, `*`, `/`, `pow`, `neg` | `+`, `-`, `*`, `/`, `power`, `-x` | `x.add(y)`, `x.sub(y)`, `x.mul(y)`, `x.div(y)`, `x.pow(p)`, `x.neg()`, `x.scale(s)`, `x.addScalar(s)` |
| Matrix / Contractions | `matmul`, `bmm`, `einsum` | `jnp.matmul`, `jnp.einsum` | `x.matmul(y)` (1D/2D/N-D broadcast), `x.bmm(y)`, `einsum(eq, a, b)` |
| Shape / Views | `reshape(-1)`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `flatten` | `reshape`, `swapaxes`, `transpose`, `squeeze`, `expand_dims` | `reshape` (`-1`), `transpose`, `permute`, `squeeze`, `unsqueeze`, `flatten` |
| Indexing / Manipulation | `slice`, `gather`, `scatter`, `index_select`, `masked_fill`, `where`, `cat`, `stack`, `chunk`, `split`, `expand`, `repeat` | `slice`, `take_along_axis`, `where`, `concatenate`, `stack`, `split`, `broadcast_to`, `tile` | `sliceAxis`, `gather`, `scatter`, `indexSelect`, `maskedFill`, `whereTensor`, `cat`, `stack`, `chunk`, `splitAxis`, `expand`, `repeatTensor` |
| Math & Activations | `clamp`, `abs`, `exp`, `log`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `sigmoid`, `relu`, `leaky_relu`, `gelu`, `silu`, `dropout` | `clip`, `abs`, `exp`, `log`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `jax.nn.{sigmoid,relu,leaky_relu,gelu,silu}` | `clamp`, `absVal`, `exp`, `log`, `sqrtVal`, `rsqrt`, `sin`, `cos`, `tanh`, `sigmoid`, `relu`, `leakyRelu`, `gelu`, `silu`, `dropout` |
| Norms, Softmax & Reductions | `softmax`, `log_softmax`, `layer_norm`, `rms_norm`, `sum`, `mean`, `var`, `std`, `norm`, `argmax`, `argmin`, `topk`, `sort` | `jax.nn.{softmax,log_softmax}`, `sum`, `mean`, `var`, `std`, `linalg.norm`, `argmax`, `argmin`, `lax.top_k`, `sort` | `softmax`, `logSoftmax`, `layerNorm`, `rmsNorm`, `sum`, `mean`, `variance`, `std`, `norm`, `argmax`, `argmin`, `topk`, `sortTensor` |
| Autograd & GradCheck | `loss.backward()`, `torch.autograd.gradcheck` | `jax.grad`, `jax.test_util.check_grads` | `loss.backward()`, `gradCheck(fn, x)` (finite-diff vs analytic) |
| Scoped Contexts | `torch.no_grad()`, `torch.enable_grad()`, `torch.autocast(...)` | N/A | `noGradScope { ... }`, `enableGradScope { ... }`, `withDeviceScope(dev) { ... }`, `autocastScope("bf16") { ... }` |

### B. JAX Functional Transforms, PyTrees & Stateless PRNG

| Capability | PyTorch (`torch.func`) | JAX (`jax`) | `up.ml` |
|---|---|---|---|
| Gradient & Value+Grad | `torch.func.grad`, `value_and_grad` | `jax.grad`, `jax.value_and_grad` | `grad(fn, x)`, `valueAndGrad(fn, x)`, `valueAndGradTree(fn, params)` |
| Exact Jacobians | `torch.func.jacrev`, `jacfwd` | `jax.jacrev`, `jax.jacfwd` | `jacrev(fn, x)`, `jacfwd(fn, x)` |
| Batch Vectorization | `torch.func.vmap` | `jax.vmap(fn, in_axes=0)` | `vmap(fn, xs, inAxis = 0)` |
| Recurrent Scan | N/A | `jax.lax.scan` | `scan(stepFn, initCarry, xs)` |
| PyTree Utilities | `torch.utils._pytree` | `jax.tree_util.{tree_map,tree_leaves,tree_flatten,tree_unflatten}` | `PyTree`, `treeMap`, `treeMap2`, `treeLeaves`, `treeFlatten`, `treeUnflatten`, `treeParamCount` |
| Stateless Split PRNG | `torch.Generator` | `jax.random.{PRNGKey,split,fold_in,uniform,normal,randint,bernoulli}` | `prngKey(seed)`, `key.split(n)`, `key.foldIn(i)`, `.uniform`, `.normal`, `.randint`, `.bernoulli` |
| Graph Fusion & JIT | `torch.compile` | `jax.jit` | `Tensor.lazy()`, `jit(fn)`, `FusedBufferPool` |

### C. PyTorch `nn` Module Ecosystem

| Capability | PyTorch (`torch.nn`) | Flax / Equinox | `up.ml` |
|---|---|---|---|
| Base Module & Containers | `nn.Module`, `nn.Sequential`, `nn.ModuleList` | `nn.Module`, `nn.Sequential` | `Module` (`.parameters()`, `.namedParameters()`, `.stateDict()`, `.loadStateDict()`, `.train()`, `.eval()`, `.zeroGrad()`, `.to(dev)`), `Sequential`, `sequential { ... }`, `ModuleList` |
| Dense & Convolutions | `Linear`, `Conv1d`, `Conv2d`, `ConvTranspose2d` | `Dense`, `Conv`, `ConvTranspose` | `Linear`, `Conv1d`, `Conv2d`, `ConvTranspose2d` |
| Normalization & Regularization | `BatchNorm1d`, `BatchNorm2d`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `Dropout` | `BatchNorm`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `Dropout` | `BatchNorm1d`, `BatchNorm2d`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `Dropout` |
| Embeddings & Attention | `Embedding`, `RoPE` (torchtune), `scaled_dot_product_attention`, `MultiheadAttention`, `TransformerEncoderLayer`, `TransformerDecoderLayer` | `Embed`, `MultiHeadDotProductAttention` | `Embedding`, `RoPE`, `ScaledDotProductAttention` (causal + tiled FlashAttention path), `MultiheadAttention`, `SwiGLU`, `TransformerEncoderLayer`, `TransformerDecoderLayer` |
| Recurrent & Pooling | `LSTM`, `GRU`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Flatten` | `LSTMCell`, `GRUCell`, `max_pool`, `avg_pool` | `LSTM`, `GRU`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Flatten`, `Residual` |

### D. Losses, Optimizers, Schedulers, Initialization & Data

| Capability | PyTorch (`torch.nn` / `torch.optim`) | Optax / JAX | `up.ml` |
|---|---|---|---|
| Loss Criteria | `CrossEntropyLoss` (label_smoothing, ignore_index), `BCEWithLogitsLoss`, `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `KLDivLoss`, `CosineEmbeddingLoss` | `optax.softmax_cross_entropy`, `l2_loss`, `huber_loss`, `kl_divergence` | `CrossEntropyLoss`, `BCEWithLogitsLoss`, `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `KLDivLoss`, `CosineEmbeddingLoss`, `InfoNCELoss` |
| Optimizers | `SGD` (momentum, nesterov, weight_decay), `Adam`, `AdamW`, `RMSprop`, `clip_grad_norm_`, `clip_grad_value_` | `optax.{sgd,adam,adamw,rmsprop,lion,adafactor,clip_by_global_norm}` | `SGD`, `Adam`, `AdamW`, `RMSprop`, `Lion`, `Adafactor`, `clipGradNorm`, `clipGradValue` |
| LR Schedulers | `StepLR`, `CosineAnnealingLR`, `OneCycleLR`, `ReduceLROnPlateau` | `warmup_cosine_decay_schedule`, `cosine_decay_schedule` | `StepLR`, `CosineAnnealingLR`, `WarmupCosineLR`, `OneCycleLR`, `ReduceLROnPlateau` |
| Initializers | `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `orthogonal_`, `normal_`, `uniform_` | `jax.nn.initializers.{glorot,he,orthogonal,normal,uniform}` | `initXavierUniformTensor`, `initXavierNormalTensor`, `initKaimingUniformTensor`, `initKaimingNormalTensor`, `initOrthogonal`, `initNormal`, `initUniform` |
| Data & Serialization | `TensorDataset`, `DataLoader` (prefetch/shuffle/drop_last), `safetensors`, GGUF | `grain` / `orbax` | `TensorDataset`, `AsyncDataLoader` (`upflow` + `MlPipe`), `StateDict` `.safetensors` load/save, `saveCheckpointAsync`, GGUF v2/v3, `NdArrayView` interop |

---

## 3. Verified `up 0.2.0` Compiler Edge Cases & Idiomatic Workarounds

Every compiler edge case encountered during the overhaul was reproduced cleanly and resolved with a verified, zero-leak idiomatic pattern:

1. **`watch ident = expr` parser syntax** (`up 0.2.0` returns `E_PARSE: unexpected token '<ident>' on the same line`):
   - *Reproducer*: `func main() { watch loss = 1.0 }`
   - *Verified workaround*: `WatchScalar` / `watchScalar(initVal)` + `.stream().filter { ... }.map { ... }.subscribe { ... }` in `src/reactive.up`, matching `up.num`'s `WatchValue` / `NumStream` convention.
2. **`FlowPool` / `FlowGroup` / `Pipe` stdlib prelude symbols** (`up 0.2.0` returns `E_UNDEFINED_FUNC` because only core linear `up` / `down` (`UpFlow<T>`) is built into the prelude):
   - *Reproducer*: `func main() { p = Pipe(4) }`
   - *Verified workaround*: `MlFlowPool`, `MlPipe`, `AsyncDataLoader`, `parallelRolloutEpisodes`, and `saveCheckpointAsync` in `src/parallel.up`, built directly on real multi-threaded `up` / `down` (`UpFlow<int>`) + `c.alloc` / `Ptr` shared memory.
3. **Built-in `str.slice` / `str.split` method resolution precedence**:
   - *Reproducer*: Calling `this.split(...)` or `this.slice(...)` on a `Tensor` receiver resolves to `str.split` -> `List<str>` / `str.slice` -> `str` in `up 0.2.0`.
   - *Verified workaround*: Named receiver methods `Tensor.sliceAxis(dim, start, end)` and `Tensor.splitAxis(splitSize, dim)`.
4. **Static dispatch on `List<BaseClass>`** (`up 0.2.0` dispatches `Base.forward()` rather than subclass overrides when iterating `List<Base>`):
   - *Reproducer*: `class Sub : Base { func forward(x: float) -> float { return x * 3.0 } }; mods = List<Base>(); mods.push(Sub()); mods[0].forward(5.0)` returns `5.0`.
   - *Verified workaround*: Polymorphic `Module` container storing typed `fwdFn` / `paramsFn` / `namedFn` / `modeFn` closures (`layer.asModule()`), enabling arbitrary heterogeneous `Sequential` and `ModuleList` graphs.
5. **Loop-variable reassignment on heap class references**:
   - *Reproducer*: Reassigning `cur = f(cur)` across loop iterations when `cur` is a class reference can drop the aliased object at iteration exit under deterministic ownership.
   - *Verified workaround*: Accumulate step activations in an owning list (`acts = [x]; acts.push(...)`) inside `Sequential.forward`, `LSTM.forward`, `GRU.forward`, and `scan`, keeping 0-byte leaks (`UP_LEAK_STRICT=1`) and zero UAF.
6. **Zero-arg trailing block `{ ... }` parameter inference**:
   - *Reproducer*: `func scope(body: () -> nil)` invoked as `scope { ... }` reports `E_INVALID_ARG_TYPE: expects fn()->nil, got fn(int)->nil` because bare `{ ... }` infers an implicit `it` parameter.
   - *Verified workaround*: Scoped trailing-block APIs accept `body: (int) -> nil`, allowing concise `noGradScope { ... }`, `enableGradScope { ... }`, `withDeviceScope(dev) { ... }`, and `autocastScope("bf16") { ... }`.
