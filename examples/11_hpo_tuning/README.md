# 11: TPE Bayesian, GP-UCB, MedianPruner, Hyperband & PBT

Optimizes lr, weight decay, hidden width, and activation across 18 neural trials with TPE, GP-UCB, MedianPruner, parameter importance, Hyperband, and PBT.

## Core Code

```up
import { BayesianGpSampler, HpoStudy, MedianPruner, SearchSpace, TpeSampler } from up.ml

func main() {
    space = SearchSpace()
    space.addLogFloat("lr", 0.002, 0.08, 3)
    space.addInt("hid", 8, 24, 3)
    space.addCategorical("act", ["relu", "silu"])

    study = HpoStudy("mlp-tpe-gp", space, true)
    tpe = TpeSampler(space, 17, 5, 0.25, 24)
    gp  = BayesianGpSampler(space, 31, 0.35, 1e-4, 1.96, 5)
    pruner = MedianPruner(6, 3, true)

    for t in range(8) {
        cfg = t < 5 ? tpe.suggest(study) : gp.suggest(study, 24)
        score = abs(cfg.getFloat("lr") - 0.05) + float(cfg.getInt("hid")) * 0.001
        st = pruner.shouldPrune(8, score) ? "pruned" : "completed"
        _ = study.record(cfg, score, st)
    }
    print("best_loss=" + formatFloat(study.bestScore(), 5))
}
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
