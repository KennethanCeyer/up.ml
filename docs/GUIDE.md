# up.ml User Guide

This guide walks through installing `up.ml`, building autograd training loops, loading Llama, Qwen, and Gemma checkpoints, adapting weights with LoRA, training reinforcement learning agents, and deploying quantized edge serving endpoints.

## Installation and Autograd

Add `up.ml` to your project with [upkg](https://upkg.uplang.dev):

```bash
up pkg add up.ml
```

Or declare it in `upkg.toml`:

```toml
[dependencies]
"up.ml" = "0.1.0"
```

`AutogradEngine` tracks tensor operations onto a reverse-mode tape. Allocate parameters with `requiresGrad = true`, run a forward pass, call `backward` on the scalar loss tensor, and read gradients from each tensor's `grad` buffer.

```up
import up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = eng.makeTensor([2, 2], [1.0, 2.0, 3.0, 4.0], true)
    w = eng.makeTensor([2, 1], [0.5, -0.5], true)

    loss = eng.mean(eng.gelu(eng.matmul(x, w)))
    eng.backward(loss)
    print("loss:", formatFloat(loss.item(), 4))
}
```

Disable tape recording during evaluation with `guard = noGrad(eng)` and call `guard.close()` when leaving the inference block.

## Neural Networks and Optimizers

The `nn` module provides `LinearLayer`, `BatchNorm1dLayer`, `DropoutLayer`, `LayerNormLayer`, `RmsNormLayer`, `EmbeddingLayer`, `Conv1dLayer`, `Conv2dLayer`, `SimpleCnn`, `RnnLayer`, `LstmLayer`, `GruLayer`, `SelfAttentionLayer`, `MultiHeadAttentionLayer`, `SwiGluLayer`, and `TransformerBlock`. Each layer exposes `params()` for `SgdOptimizer` or `AdamWOptimizer`.

```up
import up.ml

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

## LLM Inference and HuggingFace Weights

Use `loadCompactLlm` and `loadHfTokenizer` to run Llama 3, Qwen2/2.5/3, and Gemma2/3 models from standard HuggingFace directories (`config.json`, `model.safetensors`, `tokenizer.json`). `CompactLlmModel` keeps BF16 weights packed in raw byte buffers and executes lookup-table matrix-vector products with RoPE, Grouped-Query Attention, and `KvCache`.

```up no-run
import up.ml

func main() {
    tk = loadHfTokenizer("./model/tokenizer.json")
    model = loadCompactLlm("./model", deviceAuto())
    ids = [model.cfg.bosTokenId]
    ids.extend(tk.encode("Explain reverse-mode autograd:"))
    outIds = compactGenerateGreedy(model, ids, 24)
    print(tk.decode(outIds))
}
```

## LoRA Fine-Tuning and DPO Alignment

`LoRALinear` freezes a base weight matrix and attaches trainable low-rank matrices `loraA` and `loraB`. After training, call `mergeIntoBase()` to fold the scaled adapter delta into a single inference matrix with zero runtime overhead.

```up
import up.ml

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

## Reinforcement Learning

`rl.up` includes `BanditEnv`, `CartPoleEnv`, `ReplayBuffer`, `EpsilonGreedySchedule`, `DqnAgent`, `computeGae`, `ppoClippedLoss`, `grpoGroupAdvantages`, and `grpoLoss`. Use `DqnAgent` for discrete control or `grpoLoss` for group-normalized LLM policy alignment.

## Distributed Training and Hardware Backends

`deviceAuto()` probes CUDA, Apple MPS, Cloud TPU, ROCm, Intel XPU, and Vulkan before falling back to LLVM O3 CPU execution. Manage active placement with `DeviceContext` and `withDevice`. For multi-rank runs, `ProcessGroup` implements `allReduceMean`, `broadcast`, and `allGather`, paired with `ddpSyncGrads` and `ZeroShard`.

## Edge Serving and Quantization

`QuantizedLinearInt8` and `QuantizedLinearInt4` compress FP32 weights for low-memory deployment, while `EdgeServingEngine`, `BatchInferenceQueue`, and `LatencyTelemetry` format OpenAI-compatible `chat.completion` JSON bodies and Server-Sent Events token chunks with p50, p95, and p99 tracking.

For the full API reference, see [REFERENCE.md](./REFERENCE.md) or browse [ml.uplang.dev/reference](https://ml.uplang.dev/reference).
