# 09: RL Suite (PPO/TD3/SAC) & Alignment (DPO/KTO/ORPO/SimPO)

Steps GridWorld, CartPole, and ContinuousPendulum with PPO/TD3/SAC, then evaluates DoRA, QLoRA (5.33x), SFT, DPO, IPO, KTO, ORPO, SimPO, CPO, DAPO, and Best-of-N.

## Core Code

```up
import { AutogradEngine, DoRALinear, QLoRALinear, bestOfNSelect, deviceCpu, dpoLossScalar, ktoLossScalar, orpoLossScalar, simpoLossScalar } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 29)
    baseW = eng.randnTensor([16, 16], 0.08, false)
    dora  = DoRALinear(eng, baseW, 4, 8.0)
    qlora = QLoRALinear(eng, baseW.data, 16, 16, 4, 8.0, 16)

    dpoL   = dpoLossScalar(-1.1, -2.9, -1.5, -2.1, 0.1)
    ktoL   = ktoLossScalar(-1.1, -1.5, 0.05, true, 0.1, 1.0, 1.0)
    orpoL  = orpoLossScalar(0.9, -0.5, -1.7, 0.1)
    simpoL = simpoLossScalar(-0.5, -1.7, 2.0, 0.5)
    bestIdx = bestOfNSelect(["resp_A", "resp_B", "resp_C"], [0.42, 0.91, 0.68])
    print("dora_params=" + str(len(dora.trainableParams())) + " qlora=" + formatFloat(qlora.baseCompressionRatio(), 2) + "x dpo=" + formatFloat(dpoL, 4) + " best=#" + str(bestIdx))
}
```

## Run

```bash
up run -O3 examples/09_rl_and_llm_alignment/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_rl_align_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_rl_align_light.svg">
  <img src="./termrec_rl_align_dark.svg" width="680" alt="RL Suite (PPO/TD3/SAC) & Alignment (DPO/KTO/ORPO/SimPO) terminal recording">
</picture>

## Execution & Inference Output

QLoRA compresses base weights 5.33x; Best-of-N scorer selects response #1 (score 0.91).

```text
rl_ppo=-6.4815 rl_td3=11.1269 rl_sac=15.7686
align_sft=2.4150 dpo=0.6349 ipo=1.6900 kto=0.5025
align_orpo=0.9135 simpo=0.1394 cpo=1.5072 dapo=-0.4003
qlora_ratio=5.33x best_of_n_idx=1
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./alignment_rl_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./alignment_rl_light.svg">
  <img src="./alignment_rl_dark.svg" width="640" alt="RL Suite (PPO/TD3/SAC) & Alignment (DPO/KTO/ORPO/SimPO) up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
