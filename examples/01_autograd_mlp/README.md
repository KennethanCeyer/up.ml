# 01: Reverse-Mode Tape Training & Inference

Trains a 2-layer SiLU MLP with Huber loss, gradient clipping, AdamW, and cosine annealing, then runs inference on trained and unseen vectors.

## Core Code

```up
eng = AutogradEngine(deviceCpu(), 42)
fc1 = LinearLayer(eng, 4, 16)
fc2 = LinearLayer(eng, 16, 1)
opt = AdamWOptimizer(params, 0.025, 0.9, 0.999, 1e-8, 0.01)
sched = CosineAnnealingScheduler(5, 60, 0.025, 0.002)

for step in range(60) {
    eng.clearTape(); opt.zeroGrad()
    pred = fc2.forward(eng, eng.silu(fc1.forward(eng, xs)))
    loss = eng.huberLoss(pred, ys, 1.0)
    eng.backward(loss)
    _ = clipGradNorm(params, 1.0)
    _ = sched.stepAdamW(opt); opt.step()
}

# Inference on unseen input
q = eng.makeTensor([1, 4], [0.5, 0.5, 0.1, -0.1], false)
y = fc2.forward(eng, eng.silu(fc1.forward(eng, q)))
```

## Run

```bash
up run -O3 examples/01_autograd_mlp/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_light.svg">
  <img src="./termrec_dark.svg" width="680" alt="Reverse-Mode Tape Training & Inference terminal recording">
</picture>

## Execution & Inference Output

Input [1.0, 0.0, 0.5, -0.5] predicts 1.4966 (target 1.5000); unseen [0.5, 0.5, 0.1, -0.1] predicts 0.9811.

```text
train: start_loss=0.428580 mid_loss=0.006906 final_loss=0.000137
infer [1.0, 0.0, 0.5, -0.5] -> pred=1.4966 (target=1.5000)
infer [0.0, 1.0, -0.5, 0.5] -> pred=-0.5108 (target=-0.5000)
infer [1.0, 1.0, 0.2, 0.2]  -> pred=1.9745 (target=2.0000)
infer [-1.0, 0.5, 0.0, 1.0] -> pred=-0.9914 (target=-1.0000)
infer unseen [0.5, 0.5, 0.1, -0.1] -> pred=0.9811
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./loss_curve_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./loss_curve_light.svg">
  <img src="./loss_curve_dark.svg" width="640" alt="Reverse-Mode Tape Training & Inference up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
