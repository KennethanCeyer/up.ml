# 08 — Training Visualization, `up.num` Interop, and Live `for`-Loop Progress Bar

Demonstrates how to animate real-time training progress directly inside a `for` loop with `ProgressBar` (in-place ANSI carriage return `\r\x1b[K`, spinner, progress bar, iterations/sec, ETA, and inline Unicode sparkline), inspect terminal ASCII loss curves (`asciiLineChart`) and confusion matrices (`confusionMatrixAscii`), exchange tensors zero-copy with `up.num` via `NdArrayView`, and export dual-series SVG charts (`exportLossCurveSvg`).

## Run

```bash
up run -O3 examples/08_training_viz_and_progress/main.up
```

To slow down step animation so you can watch each frame update smoothly in a terminal:

```bash
UP_ML_DEMO_ANIM=1 up run -O3 examples/08_training_viz_and_progress/main.up
```

## Live Terminal Recording (`termrec`)

<img src="./termrec_progress_dark.svg#gh-dark-mode-only" width="680" alt="Live for-loop ProgressBar and ASCII chart recording" />
<img src="./termrec_progress_light.svg#gh-light-mode-only" width="680" alt="Live for-loop ProgressBar and ASCII chart recording" />

## Generated Dual-Series SVG Curve

<img src="./train_val_curve_dark.svg#gh-dark-mode-only" width="560" alt="Training and validation loss curve" />
<img src="./train_val_curve_light.svg#gh-light-mode-only" width="560" alt="Training and validation loss curve" />
