# Hyperparameter Optimization (HPO)

`src/hpo.up` provides an Optuna / Ray-Tune-grade hyperparameter optimization suite compiled natively with `up`.

## Supported Search, Pruning, and Scheduling Algorithms

| Component | Class | Algorithm | Best For |
| --- | --- | --- | --- |
| **Search Space** | `SearchSpace`, `ParamSpec` | `addFloat`, `addLogFloat`, `addInt`, `addCategorical` | Mixed continuous, log-scale (LR/WD), integer, and categorical spaces |
| **Grid Search** | `GridSampler` | Exhaustive Cartesian product | Small 2–3D sweeps |
| **Random Search** | `RandomSampler` | Independent uniform / log-uniform draws | High-dimensional baselines |
| **TPE Bayesian** | `TpeSampler` | Tree-structured Parzen Estimator (`l(x)/g(x)` KDE) | General deep learning HPO (10–100 trials) |
| **GP Bayesian** | `BayesianGpSampler` | RBF Gaussian Process + UCB/LCB acquisition | Expensive smooth low-to-medium-D objectives |
| **Early Stopping** | `MedianPruner` | Stops trials trailing the median at intermediate steps | Cutting wasted epochs on poor configs |
| **Multi-Fidelity** | `SuccessiveHalvingScheduler`, `HyperbandScheduler` | Rung promotion (top `1/eta`) & multi-bracket budgets | Large sweeps with partial-epoch fidelity |
| **Online Evolution** | `PbtScheduler` | Population-Based Training (exploit top + perturb `0.8x`/`1.2x`) | Dynamic schedules during long training runs |
| **Study Analytics** | `HpoStudy` | `bestTrial()`, `bestScore()`, `paramImportance()` | Tracking trials & diagnosing sensitive parameters |

## Runnable TPE + GP + MedianPruner Example

```up
import math
import up.ml

func main() {
    space = SearchSpace()
    space.addLogFloat("lr", 0.001, 0.1, 3)
    space.addFloat("wd", 0.0, 0.05, 2)
    space.addInt("hid", 8, 32, 3)
    space.addCategorical("act", ["relu", "silu"])

    study = HpoStudy("mlp-search", space, true)
    tpe = TpeSampler(space, 17, 4, 0.25, 20)
    gp = BayesianGpSampler(space, 31, 0.35, 1e-4, 1.96, 4)
    pruner = MedianPruner(2, 3, true)

    for i in range(12) {
        cfg = i < 8 ? tpe.suggest(study) : gp.suggest(study, 20)
        dLr = math.log(cfg.getFloat("lr")) - math.log(0.015)
        dWd = cfg.getFloat("wd") - 0.01
        score = dLr * dLr + dWd * dWd + (cfg.getStr("act") == "silu" ? 0.0 : 0.05)
        if pruner.shouldPrune(2, score * 1.2) {
            _ = study.record(cfg, score, "pruned")
        } else {
            _ = study.record(cfg, score, "completed")
        }
    }
    best = study.bestTrial()
    imp = study.paramImportance()
    print("best=" + formatFloat(best.score, 5) + " cfg=" + best.config.describe(space))
    print("lr_importance=" + formatFloat(imp["lr"], 2))
}
```

See the full neural-network tuning showcase and `termrec` recording in [`examples/11_hpo_tuning/`](../../examples/11_hpo_tuning/).
