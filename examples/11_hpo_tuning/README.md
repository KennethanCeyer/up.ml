# 11: TPE Bayesian, GP-UCB, MedianPruner, Hyperband & PBT

Optimizes lr, weight decay, hidden width, and activation across 18 neural trials with TPE, GP-UCB, MedianPruner, parameter importance, Hyperband, and PBT.

## Core Code

```up
tpe = TpeSampler(space, 42)
gp  = BayesianGpSampler(space, 2.0, 42)
pruner = MedianPruner(2, 6)

for t in range(18) {
    cfg = t < 12 ? tpe.suggest(study) : gp.suggest(study, 24)
    res = evaluateMlpTrial(cfg, 24, pruner)
    _ = study.record(cfg, res[0], res[1] > 0.5 ? "pruned" : "completed")
}
best = study.bestTrial()
imp  = study.paramImportance()
```

## Run

```bash
up run -O3 examples/11_hpo_tuning/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_hpo_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_hpo_light.svg">
  <img src="./termrec_hpo_dark.svg" width="680" alt="TPE Bayesian, GP-UCB, MedianPruner, Hyperband & PBT terminal recording">
</picture>

## Execution & Inference Output

Trial #6 achieves best_loss=0.00235 (lr=0.08, hid=12, act=silu) while pruning 6 underperforming trials.

```text
best_trial=#6 best_loss=0.00235 pruned=6
best_config: lr=0.08000 wd=0.01895 hid=12 act=silu
importance: lr=0.47 wd=0.08 hid=0.24 act=0.21
hyperband_brackets=4 pbt_adapted_lr=0.0240
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./hpo_convergence_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./hpo_convergence_light.svg">
  <img src="./hpo_convergence_dark.svg" width="640" alt="TPE Bayesian, GP-UCB, MedianPruner, Hyperband & PBT up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
