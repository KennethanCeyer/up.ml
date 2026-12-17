# 04: LoRA Adapter Merge, DPO/PPO/GRPO & DQN

Fine-tunes a rank-2 LoRA adapter, verifies bit-exact inference after mergeIntoBase(), computes DPO/PPO/GRPO losses, and steps a CartPole DQN policy.

## Core Code

```up
import { AdamWOptimizer, AutogradEngine, LinearLayer, LoRALinear, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 7)
    base = LinearLayer(eng, 8, 4)
    lora = LoRALinear(eng, base.weight, 2, 4.0)
    opt = AdamWOptimizer(lora.trainableParams(), 0.03, 0.9, 0.999, 1e-8, 0.0)
    x = eng.randnTensor([4, 8], 0.5, false)
    target = eng.randnTensor([4, 4], 0.5, false)

    for step in range(30) {
        eng.clearTape()
        opt.zeroGrad()
        loss = eng.mseLoss(lora.forward(eng, x), target)
        eng.backward(loss)
        opt.step()
    }
    preMerge = lora.forward(eng, x)
    mergedW = lora.mergeIntoBase()
    postMerge = eng.matmul(x, mergedW)
    print("pre=" + formatFloat(preMerge.data[0], 4) + " post=" + formatFloat(postMerge.data[0], 4))
}
```

## Run

```bash
up run -O3 examples/04_lora_and_rl/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_light.svg">
  <img src="./termrec_dark.svg" width="680" alt="LoRA Adapter Merge, DPO/PPO/GRPO & DQN terminal recording">
</picture>

## Execution & Inference Output

Pre-merge and post-merge LoRA outputs match exactly (max_diff=0.000000); DQN selects initial action 1.

```text
lora_train: start=0.4805 end=0.0700
lora_infer: pre_merge[0]=-0.0223 post_merge[0]=-0.0223 max_diff=0.000000
align_loss: dpo=0.6210 ppo=-1.1052 grpo=-0.0889
dqn_infer:  cartpole_init_action=1 rollout_reward=10.0
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./lora_rl_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./lora_rl_light.svg">
  <img src="./lora_rl_dark.svg" width="640" alt="LoRA Adapter Merge, DPO/PPO/GRPO & DQN up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
