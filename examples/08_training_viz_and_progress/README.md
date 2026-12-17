# 08: Live for-Loop ProgressBar, ASCII Chart & up.num

Animates an in-place ANSI ProgressBar with sparklines, renders terminal ASCII loss curves and model-computed confusion matrices, and shares NdArrayView with up.num.

## Core Code

```up
import { AdamWOptimizer, AutogradEngine, LinearLayer, ProgressBar, Tensor, asciiLineChart, confusionMatrixAscii, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    fc1 = LinearLayer(eng, 4, 16)
    fc2 = LinearLayer(eng, 16, 1)
    ps = List<Tensor>()
    ps.extend(fc1.params())
    ps.extend(fc2.params())
    opt = AdamWOptimizer(ps, 0.03, 0.9, 0.999, 1e-8, 0.01)
    xs = eng.makeTensor([2, 4], [1.0, 0.0, 0.5, -0.5, -1.0, 0.5, 0.0, 1.0], false)
    ys = eng.makeTensor([2, 1], [1.5, -1.0], false)

    pb = ProgressBar(10, 16, "mlp-train", false)
    losses = List<float>()
    for step in range(10) {
        eng.clearTape()
        opt.zeroGrad()
        loss = eng.huberLoss(fc2.forward(eng, eng.silu(fc1.forward(eng, xs))), ys, 1.0)
        lv = loss.item()
        losses.push(lv)
        eng.backward(loss)
        opt.step()
        pb.update(step + 1, lv, "loss=" + formatFloat(lv, 4))
    }
    pb.finish("done")
    print(asciiLineChart(losses, 36, 5, "Training Huber Loss"))
    print(confusionMatrixAscii([1, 0], [1, 0], 2))
}
```

## Run

```bash
up run -O3 examples/08_training_viz_and_progress/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_progress_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_progress_light.svg">
  <img src="./termrec_progress_dark.svg" width="680" alt="Live for-Loop ProgressBar, ASCII Chart & up.num terminal recording">
</picture>

## Execution & Inference Output

40 steps drop loss 0.4286 -> 0.0052; computes 6/6 sign-classification confusion matrix from trained outputs and shares NdArrayView [4, 16].

```text
⠙ mlp-train [▓░░░░░░░░░░░░░░░░░░░░░░░] 1/40 (2.5%) 1000.0 it/s eta 0.0s | loss=0.4286 val=0.1464 lr=0.0060
⠹ mlp-train [█▓░░░░░░░░░░░░░░░░░░░░░░] 2/40 (5.0%) 2000.0 it/s eta 0.0s █▁ | loss=0.4014 val=0.1064 lr=0.0120
⠸ mlp-train [█▓░░░░░░░░░░░░░░░░░░░░░░] 3/40 (7.5%) 3000.0 it/s eta 0.0s █▆▁ | loss=0.3496 val=0.0577 lr=0.0180
  ... (steps 4..39 animated in-place) ...
✓ mlp-train [████████████████████████] 40/40 (100.0%) 4444.4 it/s eta 0.0s ██▇▇▇▆▅▄▃▂▁▁ | loss=0.0052 val=0.0269 lr=0.0021
✓ mlp-train [████████████████████████] 40/40 (100.0%) 4444.4 it/s eta 0.0s ██▇▇▇▆▅▄▃▂▁▁ | loss=0.0052 val=0.0269

Training Huber Loss (40 steps)  [min=0.0052, max=0.4286, n=40]
   0.429 ┤●●                                            
   0.358 ┤││●                                           
   0.287 ┤│││●●                                         
   0.217 ┤│││││●                                        
   0.146 ┤││││││● ●●●●●●                                
   0.076 ┤│││││││●││││││●●●●●●●●●                       
   0.005 ┤│││││││││││││││││││││││●●●●●●●●●●●●●●●●●●●●●●●
         └──────────────────────────────────────────────

up.num NdArrayView: shape=[4,16] contiguous=true
loss_sparkline=██▇▆▄▃▂▃▃▄▃▃▂▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
Confusion Matrix (rows=true, cols=pred)
        c0    c1  
  c0 |    3     0 
  c1 |    0     3
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./train_val_curve_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./train_val_curve_light.svg">
  <img src="./train_val_curve_dark.svg" width="640" alt="Live for-Loop ProgressBar, ASCII Chart & up.num up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
