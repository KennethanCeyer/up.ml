# Hyperparameter Optimization (LaTeX Theory & Step-by-Step Guide)

`src/hpo.up` provides an Optuna and Ray-Tune-style hyperparameter optimization suite compiled natively with `up`, covering Grid and Random baselines, Tree-structured Parzen Estimator (TPE) Bayesian optimization, Gaussian Process UCB, Median Pruning, Successive Halving / Hyperband multi-fidelity scheduling, and Population-Based Training (PBT).

---

## 1. Mathematical Formulations (LaTeX)

### 1.1 Tree-structured Parzen Estimator (`TpeSampler`)

Given completed trials $\{(x_i, y_i)\}_{i=1}^{n}$, TPE splits observations at the $\gamma$-quantile threshold $y^*$ into a "good" density $\ell(x) = p(x \mid y < y^*)$ and a "bad" density $g(x) = p(x \mid y \ge y^*)$ using Parzen kernel density estimators. Maximizing Expected Improvement $\text{EI}_{y^*}(x)$ simplifies directly to maximizing the density ratio:

$$\operatorname{EI}_{y^*}(x) = \int_{-\infty}^{y^*} (y^* - y)\, p(y \mid x)\, dy \;\propto\; \left(\gamma + \frac{g(x)}{\ell(x)}(1 - \gamma)\right)^{-1} \implies x_{\text{next}} = \arg\max_{x} \frac{\ell(x)}{g(x)}$$

### 1.2 Gaussian Process Bayesian Optimization (`BayesianGpSampler`)

Models the unknown objective $f(x) \sim \mathcal{GP}(0, k(x, x'))$ with a Radial Basis Function (RBF) covariance kernel:

$$k(x, x') = \exp\!\left(-\frac{\|x - x'\|_2^2}{2 \ell^2}\right)$$

Conditioning on observed points $(X, y)$ with observation noise $\sigma_n^2$ yields posterior mean $\mu(x_*)$ and uncertainty $\sigma(x_*)$:

$$\mu(x_*) = k_*^{\top} (K + \sigma_n^2 I)^{-1} y, \qquad \sigma^2(x_*) = k(x_*, x_*) - k_*^{\top} (K + \sigma_n^2 I)^{-1} k_*$$

For minimization, `BayesianGpSampler` selects the next candidate minimizing the Lower Confidence Bound (LCB) acquisition $\alpha_{\text{LCB}}(x) = \mu(x) - \kappa \sigma(x)$, balancing exploitation ($\mu$) and exploration ($\sigma$).

### 1.3 Successive Halving (`SuccessiveHalvingScheduler`) & Hyperband (`HyperbandScheduler`)

Given maximum per-trial budget $R$ and reduction factor $\eta > 1$ (typically $\eta = 3$), Successive Halving starts $n_0$ trials at budget $r_0$, keeps only the top $\lfloor n_k / \eta \rfloor$ survivors at each rung, and multiplies their resource budget by $\eta$. Hyperband hedges against unknown convergence speed by hedging over $s_{\max} + 1$ brackets ($s_{\max} = \lfloor \log_\eta R \rfloor$) with total bracket budget $B = (s_{\max} + 1) R$.

---

## 2. Supported Search, Pruning, and Scheduling Algorithms

| Component | Class | Algorithm | Best For |
| --- | --- | --- | --- |
| **Search Space** | `SearchSpace`, `ParamSpec` | `addFloat`, `addLogFloat`, `addInt`, `addCategorical` | Mixed continuous, log-scale (LR/WD), integer, and categorical spaces |
| **Grid Search** | `GridSampler` | Exhaustive Cartesian product | Small 2D to 3D sweeps |
| **Random Search** | `RandomSampler` | Independent uniform / log-uniform draws | High-dimensional baselines |
| **TPE Bayesian** | `TpeSampler` | Tree-structured Parzen Estimator ($\ell(x)/g(x)$ KDE) | General deep learning HPO (10 to 100 trials) |
| **GP Bayesian** | `BayesianGpSampler` | RBF Gaussian Process + LCB/UCB acquisition | Expensive smooth low-to-medium-D objectives |
| **Early Stopping** | `MedianPruner` | Stops trials trailing the median at intermediate steps | Cutting wasted epochs on poor configs |
| **Multi-Fidelity** | `SuccessiveHalvingScheduler`, `HyperbandScheduler` | Rung promotion (top $1/\eta$) & multi-bracket budgets | Large sweeps with partial-epoch fidelity |
| **Online Evolution** | `PbtScheduler` | Population-Based Training (exploit top + perturb $0.8\times$/$1.2\times$) | Dynamic schedules during long training runs |
| **Study Analytics** | `HpoStudy` | `bestTrial()`, `bestScore()`, `paramImportance()` | Tracking trials & diagnosing sensitive parameters |

---

## 3. Step-by-Step HPO Implementation

1. **Step 1**: Declare a mixed continuous, log-uniform, integer, and categorical `SearchSpace`.
2. **Step 2**: Warm up with `TpeSampler`, refine with `BayesianGpSampler`, and prune weak intermediate curves with `MedianPruner`.
3. **Step 3**: Query `study.bestTrial()` and `study.paramImportance()` to identify which hyperparameter drives validation loss.

```up
import math
import { BayesianGpSampler, HpoStudy, MedianPruner, SearchSpace, TpeSampler } from up.ml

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
