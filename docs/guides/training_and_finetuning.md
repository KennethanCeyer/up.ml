# Training & Fine-Tuning (SFT, LoRA, QLoRA, DPO)

## End-to-End Training Loop

`AutogradEngine` records tensor operations onto a flat reverse-mode tape and computes exact analytical gradients on `eng.backward(loss)` with zero reference cycles and deterministic scope cleanup.

```up
import up.ml

func main() {
    eng = AutogradEngine(deviceAuto(), 42)
    fc1 = LinearLayer(eng, 8, 16)
    fc2 = LinearLayer(eng, 16, 4)
    params = List<Tensor>()
    params.extend(fc1.params())
    params.extend(fc2.params())
    opt = AdamWOptimizer(params, 1e-3, 0.9, 0.999, 1e-8, 0.01)

    xBatch = eng.randnTensor([4, 8], 0.5, false)
    yBatch = [0, 1, 2, 3]
    lastLoss = 0.0
    for step in range(20) {
        eng.clearTape()
        opt.zeroGrad()
        opt.lr = cosineWarmupLr(step, 4, 20, 1e-3, 1e-5)
        logits = fc2.forward(eng, eng.gelu(fc1.forward(eng, xBatch)))
        loss = eng.crossEntropyLoss(logits, yBatch)
        lastLoss = loss.item()
        eng.backward(loss)
        _ = clipGradNorm(params, 1.0)
        opt.step()
    }
    print("final_loss:", formatFloat(lastLoss, 4))
}
```

## LoRA Parameter-Efficient Fine-Tuning

`LoRALinear` freezes the pre-trained base weight matrix `W` and trains low-rank adapters `A` (`[inDim, r]`) and `B` (`[r, outDim]`) scaled by `alpha / r`. Call `.mergeIntoBase()` after training to fold the adapter back into `W` for zero inference overhead:

```up
import up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    baseWeight = eng.randnTensor([32, 32], 0.05, false)
    lora = LoRALinear(eng, baseWeight, 8, 16.0)
    opt = AdamWOptimizer(lora.trainableParams(), 3e-4, 0.9, 0.999, 1e-8, 0.0)
    x = eng.randnTensor([4, 32], 0.5, false)
    y = eng.randnTensor([4, 32], 0.5, false)
    eng.clearTape()
    opt.zeroGrad()
    loss = eng.mseLoss(lora.forward(eng, x), y)
    eng.backward(loss)
    opt.step()
    mergedWeight = lora.mergeIntoBase()
    print("merged:", mergedWeight.rows(), "x", mergedWeight.cols())
}
```

## Direct Preference Optimization (DPO)

Align policy models on `(chosen, rejected)` preference pairs without training a separate reward model using `dpoLossScalar(piChosenLogp, piRejectedLogp, refChosenLogp, refRejectedLogp, beta)`.
