# Training, PEFT, and LLM Alignment (SFT, LoRA, DoRA, QLoRA, RM, RLHF, DPO, IPO, KTO, ORPO, SimPO, CPO, GRPO, DAPO, Best-of-N)

`up.ml` covers the complete LLM post-training lifecycle in `src/finetune.up` and `src/rl.up`: parameter-efficient adaptation, instruction-masked supervised fine-tuning, reward modeling, offline preference optimization (both reference-based and reference-free), online RLHF/verifiable reasoning RL, and test-time Best-of-N selection.

## Parameter-Efficient Fine-Tuning (PEFT)

| Method | Class | What Trains | Memory / Quality Tradeoff |
| --- | --- | --- | --- |
| **LoRA** | `LoRALinear` | Low-rank `A`, `B` (`alpha / r`) | Zero inference overhead after `mergeIntoBase()` |
| **DoRA** | `DoRALinear` | Directional `A`, `B` + column magnitude `m` | Closer to full fine-tuning dynamics at low ranks |
| **QLoRA** | `QLoRALinear` | FP32 `A`, `B` over frozen group-INT4 base weights | ~5.3x–6.4x base weight memory compression |

## Complete LLM Alignment Objective Suite

| Method | Function / Class | Requires Ref Model? | Feedback Format | When to Use |
| --- | --- | :---: | --- | --- |
| **SFT (Masked)** | `sftMaskedCrossEntropy` | No | Prompt (`-100`) + completion | Stage-1 instruction tuning |
| **Reward Model** | `RewardModelHead`, `bradleyTerryRewardLoss` | No | `(chosen, rejected)` pairs | Train scalar reward model for RLHF / Best-of-N |
| **RLHF / PPO** | `rlhfPpoReward`, `AdaptiveKlController`, `ppoClippedLoss` | Yes | Online rollouts + RM | Online exploration with dynamic KL target |
| **DPO / cDPO** | `dpoLossScalar`, `dpoBatchLoss` | Yes | `(chosen, rejected)` pairs | Stable offline preference alignment (`labelSmoothing > 0` for noisy labels) |
| **IPO** | `ipoLossScalar` | Yes | `(chosen, rejected)` pairs | Squared margin loss resistant to DPO overfitting |
| **KTO** | `ktoLossScalar` | Yes | **Unpaired** thumbs-up / thumbs-down | Real-world binary user feedback without pairs |
| **ORPO** | `orpoLossScalar` | **No** | SFT + `(chosen, rejected)` | Single-stage monolithic SFT + alignment (no ref model RAM!) |
| **SimPO** | `simpoLossScalar` | **No** | Length-normalized `(chosen, rejected)` | Simple reference-free alignment with reward margin `gamma` |
| **CPO** | `cpoLossScalar` | **No** | `(chosen, rejected)` + NLL | Reference-free contrastive preference + behavior cloning |
| **GRPO** | `grpoGroupAdvantages`, `grpoLoss` | Yes | Group of `G` completions + verifier | Critic-free reasoning alignment (DeepSeek-R1 style) |
| **DAPO** | `dapoClipHigherLoss` | Optional | Group advantages (`clipLow`, `clipHigh`) | Asymmetric clip-higher prevents entropy collapse |
| **Best-of-N** | `bestOfNSelect` | No | `N` candidates + scores | Inference-time rejection sampling / reranking |

## Runnable PEFT + Alignment Example

```up
import up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    baseW = eng.randnTensor([16, 16], 0.08, false)
    x = eng.randnTensor([4, 16], 0.5, false)

    # 1. LoRA, DoRA, and 4-bit QLoRA adapters
    lora = LoRALinear(eng, baseW, 4, 8.0)
    dora = DoRALinear(eng, baseW, 4, 8.0)
    qlora = QLoRALinear(eng, baseW.data, 16, 16, 4, 8.0, 16)
    _ = dora.forward(eng, x)
    _ = qlora.forward(eng, x)
    merged = lora.mergeIntoBase()

    # 2. Prompt-masked SFT loss (-100 tokens receive zero gradient)
    logits = eng.randnTensor([4, 8], 0.3, true)
    sft = sftMaskedCrossEntropy(eng, logits, [-100, -100, 2, 5], -100)
    eng.backward(sft)

    # 3. Preference & online alignment objectives
    dpo = dpoBatchLoss([-1.1], [-2.9], [-1.5], [-2.1], 0.1, 0.05)
    ipo = ipoLossScalar(-1.1, -2.9, -1.5, -2.1, 0.2)
    kto = ktoLossScalar(-1.1, -1.5, 0.05, true, 0.1, 1.0, 1.0)
    orpo = orpoLossScalar(0.9, -0.5, -1.7, 0.1)
    simpo = simpoLossScalar(-0.5, -1.7, 2.0, 0.5)
    dapo = dapoClipHigherLoss([-0.7, -1.3], [-0.9, -1.2], [1.1, -0.6], 0.2, 0.28)
    klCtrl = AdaptiveKlController(0.05, 0.05, 100.0)
    nextBeta = klCtrl.update(0.09, 10)
    best = bestOfNSelect(["draft_a", "draft_b", "draft_c"], [0.4, 0.92, 0.65])

    print("merged=" + str(merged.rows()) + "x" + str(merged.cols()) + " qlora=" + formatFloat(qlora.baseCompressionRatio(), 2) + "x")
    print("sft=" + formatFloat(sft.item(), 3) + " dpo=" + formatFloat(dpo, 3) + " ipo=" + formatFloat(ipo, 3) + " kto=" + formatFloat(kto, 3))
    print("orpo=" + formatFloat(orpo, 3) + " simpo=" + formatFloat(simpo, 3) + " dapo=" + formatFloat(dapo, 3) + " beta=" + formatFloat(nextBeta, 4) + " best=" + str(best))
}
```
