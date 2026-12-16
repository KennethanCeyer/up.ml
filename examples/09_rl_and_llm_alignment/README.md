# 09 — Expanded RL Suite & LLM Post-Training Alignment

Showcases the complete Reinforcement Learning suite (`GridWorldEnv`, `CartPoleEnv`, `ContinuousPendulumEnv`, `QLearningAgent`, `SarsaAgent`, `DoubleDqnAgent`, `PrioritizedReplayBuffer`, `ReinforceAgent`, `A2cAgent`, `PpoAgent`, `Td3Agent`, `SacAgent`) alongside modern LLM alignment methods (`DoRALinear`, `QLoRALinear`, `sftMaskedCrossEntropy`, `RewardModelHead`, `bradleyTerryRewardLoss`, `dpoBatchLoss` / cDPO, `ipoLossScalar`, `ktoLossScalar`, `orpoLossScalar`, `simpoLossScalar`, `cpoLossScalar`, `rlhfPpoReward`, `AdaptiveKlController`, `grpoLoss`, `dapoClipHigherLoss`, and `bestOfNSelect`).

## Run

```bash
up run -O3 examples/09_rl_and_llm_alignment/main.up
```

## Live Terminal Recording (`termrec`)

<img src="./termrec_rl_align_dark.svg#gh-dark-mode-only" width="680" alt="RL and LLM Alignment termrec recording" />
<img src="./termrec_rl_align_light.svg#gh-light-mode-only" width="680" alt="RL and LLM Alignment termrec recording" />

## Generated Comparison Chart

<img src="./alignment_rl_dark.svg#gh-dark-mode-only" width="560" alt="LLM alignment objectives chart" />
<img src="./alignment_rl_light.svg#gh-light-mode-only" width="560" alt="LLM alignment objectives chart" />
