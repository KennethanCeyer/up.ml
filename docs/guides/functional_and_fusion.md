# Functional Transforms, Lazy Fusion, and Concurrency

This guide explains the functional and systems primitives built directly into `up.ml` for differentiable programming, operator fusion, multi-threaded execution, and reactive telemetry. It assumes you have `up.ml` installed and are familiar with basic `Tensor` operations.

## Receiver Extensions and Scoped Execution

Native `up` slices convert directly to tensors through type receiver extensions (`[float].toTensor()`, `[[float]].toTensor()`, and `NdArrayView.toTensor()`). Execution state such as gradient tracking, mixed precision, and device placement stays scoped to trailing blocks so resources clean up automatically on block exit.

```up
import { autocastScope, noGradScope, randn, toTensor, zeros } from up.ml

func main() {
    x = [[1.0, -0.5, 0.2], [0.4, 0.8, -0.3]].toTensor()
    w1 = randn([3, 6], seed = 7, scale = 0.3, requiresGrad = true)
    b1 = zeros([6], requiresGrad = true)
    w2 = randn([6, 2], seed = 11, scale = 0.3, requiresGrad = true)
    b2 = zeros([2], requiresGrad = true)

    h = x.matmul(w1).add(b1).gelu()
    logits = h.matmul(w2).add(b2)
    loss = logits.pow(2.0).mean()
    loss.backward()

    noGradScope {
        autocastScope("bf16") {
            probs = logits.softmax(-1)
            print("loss=" + formatFloat(loss.item(), 4) + " dtype=" + probs.dtype)
        }
    }
}
```

Verified output:

```text
loss=0.0566 dtype=bf16
```

## Stateless PRNG, Parameter Trees, and Functional Differentiation

`PRNGKey` splits deterministically via SplitMix64 mixing so parallel workers never share mutable random state. `PyTree` organizes named parameter dictionaries for `treeMap`, `treeFlatten`, and `treeUnflatten`. Higher-order transforms (`grad`, `valueAndGrad`, `jacrev`, `jacfwd`, `vmap`, and `scan`) compose cleanly on pure tensor functions.

```up
import { jacfwd, jacrev, prngKey, toTensor, vmap } from up.ml

func main() {
    keys = prngKey(42).split(2)
    x = keys[0].normal([3])
    jr = jacrev((t: Tensor) => t.mul(t).sin(), x)
    jf = jacfwd((t: Tensor) => t.mul(t).sin(), x)
    bx = [[1.0, 2.0], [3.0, 4.0]].toTensor()
    vm = vmap((row: Tensor) => row.scale(2.0).addScalar(1.0), bx, inAxis = 0)
    print("jac_diff=" + formatFloat(jr.sub(jf).absVal().sum().item(), 8) + " vmap0=" + formatFloat(vm.data[0], 2))
}
```

Verified output:

```text
jac_diff=0.00000000 vmap0=3.00
```

## Lazy Operator Fusion and Cached JIT

Calling `Tensor.lazy()` builds a deferred computation graph that fuses multiply-add chains, linear-bias-activation blocks (`relu`, `gelu`, `silu`), residual LayerNorm, and LogSoftmax with NLL loss without allocating intermediate activation buffers. Wrapping a lazy pipeline with `jit(fn)` caches the fused execution plan and reuses `FusedBufferPool` scratch memory across calls.

```up
import { jit, ones, randn, zeros } from up.ml

func main() {
    x = randn([8, 16], seed = 1, scale = 0.3)
    w = randn([16, 16], seed = 2, scale = 0.2)
    b = zeros([16])
    res = randn([8, 16], seed = 3, scale = 0.2)
    gam = ones([16])
    bet = zeros([16])

    compiled = jit((t: Tensor) => t.lazy().linear(w, b).gelu().residualLayerNorm(res, gam, bet))
    _ = compiled.call(x)
    y = compiled.call(x)
    st = compiled.stats()
    print("kernels=" + str(st.fusedKernels) + " eliminated=" + str(st.eliminatedIntermediates) + " cacheHits=" + str(compiled.cacheHits) + " y0=" + formatFloat(y.data[0], 4))
}
```

Verified output:

```text
kernels=2 eliminated=3 cacheHits=1 y0=-0.6251
```

## Parallel Execution and Reactive Training Streams

`MlFlowPool` dispatches matrix multiplications, attention heads, data prefetching (`AsyncDataLoader`), RL episode rollouts (`parallelRolloutEpisodes`), and asynchronous `.safetensors` writes (`saveCheckpointAsync`) across native `upflow` worker threads. `ReactiveTrainer` exposes scalar streams (`WatchScalar` and `MetricStream`) for exponential moving averages, NaN guards, and early stopping.

```up
import { MlFlowPool, ReactiveTrainer, parallelRolloutEpisodes, randn } from up.ml

func main() {
    pool = MlFlowPool(workers = 2)
    c = pool.parallelMatmul(randn([16, 16], seed = 3), randn([16, 16], seed = 5))
    roll = parallelRolloutEpisodes(numWorkers = 2, episodesPerWorker = 2, maxSteps = 20, seed = 7)

    trainer = ReactiveTrainer().enableEarlyStopping(patience = 2).enableNanGuard()
    ema = trainer.loss.stream().ema(0.5).collect()
    trainer.recordStep(1, 0.9, 1e-3, 1.2)
    trainer.recordStep(2, 0.4, 1e-3, 0.8)
    print("parMatmul=" + str(c.shape[0]) + " rolloutSteps=" + str(roll.totalSteps) + " ema=" + formatFloat(ema.last(), 3))
}
```

## Training Lifecycle and Initialization

For production training loops, combine explicit initializers (`initKaimingNormal`, `initXavierUniform`, `initOrthogonal`), balanced mini-batch sampling (`TensorDataset`, `WeightedRandomSampler`), `AdamWOptimizer` with `OneCycleLrScheduler`, dynamic loss scaling (`GradScaler`), exponential weight averaging (`ModelEma`), and `StateDict.saveSafetensors()`.

```up
import file
import { AdamWOptimizer, AutogradEngine, EarlyStopping, GradScaler, LinearLayer, ModelEma, OneCycleLrScheduler, StateDict, Tensor, TensorDataset, WeightedRandomSampler, clipGradNorm, deviceCpu, initKaimingNormal, initXavierUniform } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    fc1 = LinearLayer(eng, 2, 8)
    fc2 = LinearLayer(eng, 8, 1)
    initKaimingNormal(eng, fc1.weight, 0.1)
    initXavierUniform(eng, fc2.weight, 1.0)
    params = List<Tensor>()
    params.extend(fc1.params())
    params.extend(fc2.params())

    ds = TensorDataset([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], [[0.0], [1.0], [1.0], [0.0]])
    sampler = WeightedRandomSampler([1.0, 1.5, 1.5, 1.0], 7)
    opt = AdamWOptimizer(params, 0.01, 0.9, 0.999, 1e-8, 0.01)
    sched = OneCycleLrScheduler(0.05, 25, 0.3, 10.0, 100.0)
    scaler = GradScaler(64.0, 2.0, 0.5, 10)
    ema = ModelEma(params, 0.95)
    stopper = EarlyStopping(12, 1e-4, true)

    lastLoss = 0.0
    for _ in range(25) {
        eng.clearTape()
        opt.zeroGrad()
        idx = sampler.sample(4)
        logits = fc2.forward(eng, eng.leakyRelu(fc1.forward(eng, ds.batchFeatures(eng, idx)), 0.1))
        loss = eng.bceWithLogitsLoss(logits, ds.batchTargets(eng, idx))
        eng.backward(scaler.scaleLoss(eng, loss))
        valid = scaler.unscaleAndCheck(params)
        if valid {
            _ = clipGradNorm(params, 1.0)
            _ = sched.stepAdamW(opt)
            opt.step()
            ema.update(params)
        }
        scaler.update(valid)
        lastLoss = loss.item()
        if stopper.observe(lastLoss) { break }
    }
    sd = StateDict()
    sd.set("fc1.weight", fc1.weight)
    sd.set("fc2.weight", fc2.weight)
    ckpt = file.tempDir() + "/up_ml_guide_lifecycle.safetensors"
    nBytes = sd.saveSafetensors(ckpt)
    if file.exists(ckpt) { file.remove(ckpt) }
    print("bce=" + formatFloat(lastLoss, 4) + " ckpt_bytes=" + str(nBytes))
}
```
