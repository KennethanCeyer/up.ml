# 11 — Hyperparameter Optimization (Grid, Random, TPE Bayesian, GP-UCB, MedianPruner, Hyperband, PBT)

Tunes a real `up.ml` neural network (`lr`, `wd`, `hid`, `act`) using `SearchSpace`, `TpeSampler` (Optuna-style Tree-structured Parzen Estimator), `BayesianGpSampler` (Gaussian Process + UCB), and `MedianPruner`, reports normalized hyperparameter importance (`study.paramImportance()`), and demonstrates `HyperbandScheduler` brackets and `PbtScheduler` population adaptation.

## Run

```bash
up run -O3 examples/11_hpo_tuning/main.up
```

## Live Terminal Recording (`termrec`)

<img src="./termrec_hpo_dark.svg#gh-dark-mode-only" width="680" alt="HPO tuning termrec recording" />
<img src="./termrec_hpo_light.svg#gh-light-mode-only" width="680" alt="HPO tuning termrec recording" />

## HPO Convergence Chart

<img src="./hpo_convergence_dark.svg#gh-dark-mode-only" width="560" alt="HPO best-so-far convergence curve" />
<img src="./hpo_convergence_light.svg#gh-light-mode-only" width="560" alt="HPO best-so-far convergence curve" />
