# 08: Live for-Loop ProgressBar, ASCII Chart & up.num

Animates an in-place ANSI ProgressBar with sparklines, renders terminal ASCII loss curves and confusion matrices, and shares NdArrayView with up.num.

## Core Code

```up
bar = ProgressBar("mlp-train", 40)
for step in range(40) {
    # ... forward, backward, AdamW step ...
    bar.update(step + 1, lossVal, "val=" + formatFloat(valLoss, 4))
}
bar.finish()
print(asciiLineChart("Training Huber Loss (40 steps)", losses, 46, 7))
print(confusionMatrixAscii(yTrue, yPred, ["c0", "c1"]))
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

40 steps drop loss 0.4286 -> 0.0052; prints confusion matrix (5/6 correct) and zero-copy NdArrayView [4, 16].

```text
⠙ mlp-train [▓░░░░░░░░░░░░░░░░░░░░░░░] 1/40 (2.5%) 1000.0 it/s eta 0.0s | loss=0.4286 val=0.1464 lr=0.0060
⠹ mlp-train [█▓░░░░░░░░░░░░░░░░░░░░░░] 2/40 (5.0%) 2000.0 it/s eta 0.0s █▁ | loss=0.4014 val=0.1064 lr=0.0120
⠸ mlp-train [█▓░░░░░░░░░░░░░░░░░░░░░░] 3/40 (7.5%) 3000.0 it/s eta 0.0s █▆▁ | loss=0.3496 val=0.0577 lr=0.0180
  ... (steps 4..39 animated in-place) ...
✓ mlp-train [████████████████████████] 40/40 (100.0%) 20000.0 it/s eta 0.0s ██▇▇▇▆▅▄▃▂▁▁ | loss=0.0052 val=0.0269 lr=0.0021
✓ mlp-train [████████████████████████] 40/40 (100.0%) 20000.0 it/s eta 0.0s ██▇▇▇▆▅▄▃▂▁▁ | loss=0.0052 val=0.0269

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
  c1 |    1     2
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./train_val_curve_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./train_val_curve_light.svg">
  <img src="./train_val_curve_dark.svg" width="640" alt="Live for-Loop ProgressBar, ASCII Chart & up.num up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
