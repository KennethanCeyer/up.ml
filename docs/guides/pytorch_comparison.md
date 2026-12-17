# PyTorch User Guide Cross-Comparison & Migration Guide

This guide cross-compares `up.ml` directly against the [PyTorch Official User Guide & Basics Tutorials](https://pytorch.org/docs/stable/) across every major subsystem, from Tensors and Autograd mechanics to `nn.init`, `state_dict` checkpointing, AMP `GradScaler`, LLM inference, PEFT/Alignment, RL, HPO, and 3D Distributed Parallelism.

## 1. Pillar-by-Pillar Feature Cross-Comparison

| PyTorch User Guide Pillar | PyTorch API | `up.ml` Equivalent | Parity Notes |
| --- | --- | --- | --- |
| **Tensors & Autograd** | `torch.tensor`, `loss.backward()`, `torch.no_grad()`, `torch.autograd.gradcheck` | `AutogradEngine`, `eng.backward(loss)`, `noGrad(eng)` / `noGradBlock`, `numericalGradCheck` | `up.ml` uses an explicit append-only tape; call `eng.clearTape()` at the top of each training step for deterministic zero-GC memory cleanup. |
| **Datasets & Samplers** | `TensorDataset`, `DataLoader`, `WeightedRandomSampler`, `train_test_split` | `TensorDataset`, `DataLoader`, `WeightedRandomSampler`, `trainTestSplit` | Deterministic seeded shuffling and weighted multinomial resampling for imbalanced classes. |
| **Neural Modules** | `nn.Linear`, `Conv1d`/`Conv2d`, `BatchNorm1d`, `LayerNorm`, `RMSNorm`, `Dropout`, `Embedding`, `LSTM`/`GRU`, `MultiheadAttention`, `TransformerEncoderLayer` | `LinearLayer`, `Conv1dLayer`/`Conv2dLayer`, `BatchNorm1dLayer`, `LayerNormLayer`, `RmsNormLayer`, `DropoutLayer`, `EmbeddingLayer`, `LstmLayer`/`GruLayer`, `MultiHeadAttentionLayer`, `SwiGluLayer`, `TransformerBlock` | Every layer exposes `params() -> List<Tensor>` for optimizer registration. |
| **Weight Initialization** | `nn.init.xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `constant_` | `initXavierUniform`, `initXavierNormal`, `initKaimingUniform`, `initKaimingNormal`, `initConstant` | Uses exact `calculateFanInAndFanOut` fan calculations for both 2D Linear and 4D Conv kernels. |
| **Loss Functions** | `MSELoss`, `L1Loss`, `HuberLoss`, `CrossEntropyLoss`, `BCEWithLogitsLoss`, `KLDivLoss` | `eng.mseLoss`, `eng.l1Loss`, `eng.huberLoss`, `eng.crossEntropyLoss`, `eng.bceWithLogitsLoss`, `eng.klDivLoss` | Numerically stable LogSumExp and softplus formulations verified by finite-difference `numericalGradCheck`. |
| **Optimizers & Clipping** | `optim.SGD`, `optim.RMSprop`, `optim.AdamW`, `clip_grad_norm_`, `clip_grad_value_` | `SgdOptimizer`, `RmsPropOptimizer`, `AdamWOptimizer`, `clipGradNorm`, `clipGradValue` | `AdamWOptimizer` applies decoupled weight decay with 4 way unrolled inner loops compiled under LLVM `-O3`. |
| **LR Schedulers** | `StepLR`, `ExponentialLR`, `CosineAnnealingLR`, `OneCycleLR`, `ReduceLROnPlateau` | `StepLrScheduler`, `ExponentialLrScheduler`, `CosineAnnealingScheduler`, `OneCycleLrScheduler`, `ReduceLrOnPlateau` | Includes built-in linear warmup and validation-driven plateau backoff. |
| **Mixed Precision & Lifecycle** | `torch.amp.autocast`, `torch.amp.GradScaler`, EMA, EarlyStopping, `torch.profiler` | `autocast(rt, "bf16", ...)`, `GradScaler`, `ModelEma`, `EarlyStopping`, `StepProfiler` | Dynamic loss scaling with NaN/Inf overflow backoff and periodic scale growth. |
| **Save / Load Model** | `torch.save(model.state_dict())`, `safetensors` | `StateDict.saveSafetensors(path)`, `StateDict.loadSafetensors(path)`, `SafetensorsFile`, `parseGgufHeader` | Standard HuggingFace `.safetensors` binary format (safe, zero-pickle, cross-framework compatible with PyTorch). |
| **Open-Weight LLMs & Hub** | `transformers` + `huggingface_hub` + `kagglehub` | `up.ml.hub.huggingface`, `up.ml.hub.kaggle`, `CompactLlmModel` (Llama / Qwen / Gemma), `KvCache`, `HfTokenizer` | Native BF16 packed lookup-table matvec runs 135M to 500M models without Python runtime overhead. |
| **PEFT & Alignment** | `peft` (LoRA/DoRA/QLoRA) + `trl` (SFT/DPO/IPO/KTO/ORPO/SimPO/CPO/RLHF/GRPO/DAPO) | `LoRALinear`, `DoRALinear`, `QLoRALinear`, `sftMaskedCrossEntropy`, `RewardModelHead`, `dpoBatchLoss`, `ipoLossScalar`, `ktoLossScalar`, `orpoLossScalar`, `simpoLossScalar`, `cpoLossScalar`, `rlhfPpoReward`, `grpoLoss`, `dapoClipHigherLoss` | All PEFT and post-training objectives ship in the single native package. |
| **RL, HPO & Distributed** | `stable-baselines3`, `optuna`, `torch.distributed` (DDP/FSDP/TP/PP) | `rl.up` (Q-Learning..SAC/GRPO), `hpo.up` (TPE/GP-UCB/Hyperband/PBT), `distributed.up` (DDP/ZeRO-3/Megatron TP/1F1B PP/Ring CP/MoE EP/`DeviceMesh`) | Built-in single-process collective verification plus cluster memory planning. |

## 2. Honest Architectural Differences to Know Before Migrating

1. **Deterministic Scope Memory vs. Python Garbage Collection**: PyTorch relies on Python reference counting + cyclic GC to free intermediate autograd graphs. `up.ml` allocates intermediate nodes on `AutogradEngine`'s explicit tape so you call `eng.clearTape()` at the start of every training iteration and `noGrad(eng)` during evaluation for predictable zero-leak memory usage.
2. **AOT LLVM `-O3` Compilation vs. Eager + `torch.compile`**: Instead of tracing Python bytecode with TorchDynamo/Inductor at runtime, `up build -O3` compiles the entire training or inference program ahead of time into a native binary with zero interpreter startup latency.
3. **Distributed Multi-Node Transport**: `distributed.up` implements exact numerical semantics for all 7 collectives (`AllReduce`, `ReduceScatter`, `AllGather`, `Broadcast`, `AllToAll`, `Send/Recv`) and 5D parallelism (`DDP`, `ZeRO-1/2/3`, `TP`, `PP`, `CP`, `EP`) inside a single host process for algorithm verification, sharding correctness, and memory planning; real multi-host RDMA/NCCL transport requires linking an external C FFI NCCL/MPI runtime.
4. **Hardware Kernels**: `deviceAuto()` probes CUDA, MPS, TPU, ROCm, Vulkan, and XPU metadata and scopes placement via `DeviceContext`, while core numeric kernels currently execute on LLVM `-O3` vectorized CPU unless bound to an external accelerator kernel backend.

## 3. Step-by-Step Migration: PyTorch Training Loop -> `up.ml`

### Step 1: Replace `nn.Module` + `nn.init` + `DataLoader` + `AdamW` + `OneCycleLR`

In PyTorch, a standard production training loop combines Kaiming weight initialization, `TensorDataset`, `BCEWithLogitsLoss`, `AdamW`, `OneCycleLR`, `GradScaler`, `ModelEma`, `EarlyStopping`, and `state_dict` checkpointing.

### Step 2: Run the Complete PyTorch-Style Training Pipeline in `up.ml`

```up
import file
import up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    fc1 = LinearLayer(eng, 2, 8)
    fc2 = LinearLayer(eng, 8, 1)

    # 1. PyTorch torch.nn.init parity: Kaiming normal for LeakyReLU hidden layer, Xavier for output
    initKaimingNormal(eng, fc1.weight, 0.1)
    initConstant(fc1.bias, 0.0)
    initXavierUniform(eng, fc2.weight, 1.0)
    initConstant(fc2.bias, 0.0)

    params = List<Tensor>()
    params.extend(fc1.params())
    params.extend(fc2.params())

    # 2. TensorDataset + WeightedRandomSampler for imbalanced binary classification
    ds = TensorDataset(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        [[0.0], [1.0], [1.0], [0.0]]
    )
    sampler = WeightedRandomSampler([1.0, 1.5, 1.5, 1.0], 7)

    # 3. AdamW + OneCycleLR + AMP GradScaler + ModelEma + EarlyStopping + StepProfiler
    opt = AdamWOptimizer(params, 0.01, 0.9, 0.999, 1e-8, 0.01)
    sched = OneCycleLrScheduler(0.05, 40, 0.3, 10.0, 100.0)
    scaler = GradScaler(64.0, 2.0, 0.5, 10)
    ema = ModelEma(params, 0.95)
    stopper = EarlyStopping(15, 1e-4, true)
    prof = StepProfiler()

    lastLoss = 0.0
    for step in range(40) {
        eng.clearTape()
        opt.zeroGrad()
        idxs = sampler.sample(4)
        bx = ds.batchFeatures(eng, idxs)
        by = ds.batchTargets(eng, idxs)

        prof.begin("forward")
        h = eng.leakyRelu(fc1.forward(eng, bx), 0.1)
        logits = fc2.forward(eng, h)
        loss = eng.bceWithLogitsLoss(logits, by)
        _ = prof.end("forward")

        prof.begin("backward")
        scaled = scaler.scaleLoss(eng, loss)
        eng.backward(scaled)
        valid = scaler.unscaleAndCheck(params)
        _ = prof.end("backward")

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

    # 4. Evaluate with EMA weights and save standard .safetensors state_dict
    ema.applyTo(params)
    sd = StateDict()
    sd.set("fc1.weight", fc1.weight)
    sd.set("fc1.bias", fc1.bias)
    sd.set("fc2.weight", fc2.weight)
    sd.set("fc2.bias", fc2.bias)
    ckpt = file.tempDir() + "/up_ml_migration_demo.safetensors"
    nBytes = sd.saveSafetensors(ckpt)
    if file.exists(ckpt) { file.remove(ckpt) }
    ema.restore(params)

    print("final_bce=" + formatFloat(lastLoss, 4) + " ckpt_bytes=" + str(nBytes) + " skipped=" + str(scaler.skippedSteps))
}
```
