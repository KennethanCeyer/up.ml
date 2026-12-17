# Training, PEFT, and LLM Alignment (LaTeX Theory & Step-by-Step Guide)

`up.ml` covers the complete LLM post-training lifecycle in `src/finetune.up` and `src/rl.up`: parameter-efficient adaptation (LoRA, DoRA, QLoRA), instruction-masked SFT, Bradley-Terry reward modeling, offline preference optimization (DPO/cDPO, IPO, KTO, ORPO, SimPO, CPO), online RLHF/verifiable reasoning RL (PPO, GRPO, DAPO), and test-time Best-of-N selection.

---

## 1. Parameter-Efficient Fine-Tuning (PEFT): LoRA, DoRA, and QLoRA

### Mathematical Formulation

1. **LoRA (Low-Rank Adaptation)**: Instead of updating a full frozen weight matrix $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, LoRA parameterizes the update $\Delta W$ via 2 low-rank matrices $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$ ($r \ll \min(d_{\text{in}}, d_{\text{out}})$):

$$W' = W_0 + \frac{\alpha}{r} B A, \qquad h = W_0 x + \frac{\alpha}{r} B (A x)$$

Initializing $A$ with Kaiming noise and $B = 0$ guarantees $\Delta W = 0$ at step $0$. After training, `mergeIntoBase()` folds $\frac{\alpha}{r}BA$ into $W_0$ with **zero inference latency overhead**.

2. **DoRA (Weight-Decomposed Low-Rank Adaptation)**: Decouples each output channel into a learnable magnitude vector $m \in \mathbb{R}^{d_{\text{out}}}$ and a unit-norm direction:

$$W_{\text{DoRA}} = m \odot \frac{W_0 + \frac{\alpha}{r} B A}{\left\| W_0 + \frac{\alpha}{r} B A \right\|_c}$$

3. **QLoRA**: Quantizes the frozen base matrix $W_0$ into group-packed 4-bit integers (`QuantizedLinearInt4`, achieving ~5.3x to 6.4x compression) while keeping the low-rank adapters $A, B$ in full FP32 precision.

| Method | Class | What Trains | Memory / Quality Tradeoff |
| --- | --- | --- | --- |
| **LoRA** | `LoRALinear` | Low-rank `A`, `B` (`alpha / r`) | Zero inference overhead after `mergeIntoBase()` |
| **DoRA** | `DoRALinear` | Directional `A`, `B` + column magnitude `m` | Closer to full fine-tuning dynamics at low ranks |
| **QLoRA** | `QLoRALinear` | FP32 `A`, `B` over frozen group-INT4 base weights | ~5.3x to 6.4x base weight memory compression |

### Step-by-Step PEFT Implementation

1. **Step 1**: Create a frozen base matrix `baseW` (`requiresGrad = false`).
2. **Step 2**: Wrap it with `LoRALinear`, `DoRALinear`, or `QLoRALinear` (rank `r = 4`, scaling `alpha = 8.0`).
3. **Step 3**: Optimize only `adapter.trainableParams()` with `AdamWOptimizer`, then merge into the base weight for deployment.

```up
import { AdamWOptimizer, AutogradEngine, DoRALinear, LoRALinear, QLoRALinear, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    baseW = eng.randnTensor([16, 16], 0.08, false)
    x = eng.randnTensor([4, 16], 0.5, false)
    target = eng.randnTensor([4, 16], 0.2, false)

    lora = LoRALinear(eng, baseW, 4, 8.0)
    dora = DoRALinear(eng, baseW, 4, 8.0)
    qlora = QLoRALinear(eng, baseW.data, 16, 16, 4, 8.0, 16)
    opt = AdamWOptimizer(lora.trainableParams(), 0.01, 0.9, 0.999, 1e-8, 0.0)

    for _ in range(10) {
        eng.clearTape()
        opt.zeroGrad()
        loss = eng.mseLoss(lora.forward(eng, x), target)
        eng.backward(loss)
        opt.step()
    }
    _ = dora.forward(eng, x)
    _ = qlora.forward(eng, x)
    merged = lora.mergeIntoBase()
    print("merged=" + str(merged.rows()) + "x" + str(merged.cols()) + " qlora=" + formatFloat(qlora.baseCompressionRatio(), 2) + "x")
}
```

---

## 2. LLM Post-Training & Alignment Objectives (LaTeX Derivations)

### 2.1 Prompt-Masked SFT & Bradley-Terry Reward Modeling

- **Prompt-Masked SFT (`sftMaskedCrossEntropy`)**: Computes negative log-likelihood strictly over assistant completion tokens ($y_t \ne -100$):

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \log \pi_\theta(y_t \mid y_{<t}), \qquad \mathcal{M} = \{t : y_t \ne -100\}$$

- **Bradley-Terry Reward Model (`bradleyTerryRewardLoss`)**: Trains a scalar head $r_\phi(x, y)$ so chosen completions $y_w$ outscore rejected completions $y_l$ by margin $m \ge 0$:

$$\mathcal{L}_{\text{RM}}(\phi) = -\log \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l) - m\right)$$

### 2.2 Reference-Based Preference Objectives (DPO/cDPO, IPO, KTO)

Let $\Delta_\theta = \beta \left[\left(\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x)\right) - \left(\log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x)\right)\right]$ denote the implicit log-reward margin (where the intractable partition function $Z(x)$ cancels identically):

- **DPO & Conservative cDPO (`dpoLossScalar`, `dpoBatchLoss`)** with label smoothing $\epsilon \in [0, 0.5)$:

$$\mathcal{L}_{\text{cDPO}} = -(1 - \epsilon)\log\sigma(\Delta_\theta) - \epsilon\log\sigma(-\Delta_\theta)$$

- **IPO (`ipoLossScalar`)**: Prevents DPO's unbounded logit drift on deterministic datasets by regressing the log-ratio margin toward $\frac{1}{2\beta}$:

$$\mathcal{L}_{\text{IPO}} = \left(\left[\log\frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \log\frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}\right] - \frac{1}{2\beta}\right)^2$$

- **KTO (`ktoLossScalar`)**: Works on **unpaired** binary feedback ($y^+$ desirable or $y^-$ undesirable) via Kahneman-Tversky prospect theory with reference KL baseline $z_0$:

$$\mathcal{L}_{\text{KTO}} = \begin{cases} \lambda_D \left(1 - \sigma(\beta(\log\tfrac{\pi_\theta}{\pi_{\text{ref}}} - z_0))\right) & \text{if desirable} \\ \lambda_U \left(1 - \sigma(\beta(z_0 - \log\tfrac{\pi_\theta}{\pi_{\text{ref}}}))\right) & \text{if undesirable} \end{cases}$$

### 2.3 Reference-Free Alignment (ORPO, SimPO, CPO) & Online RLHF / DAPO

Eliminating $\pi_{\text{ref}}$ cuts policy-serving memory in half:

- **ORPO (`orpoLossScalar`)**: Combines SFT NLL with a log-odds ratio penalty $\operatorname{odds}_\theta(y) = \frac{p_\theta(y)}{1 - p_\theta(y)}$:

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}} - \lambda \log \sigma\!\left(\log\frac{\operatorname{odds}_\theta(y_w)}{\operatorname{odds}_\theta(y_l)}\right)$$

- **SimPO (`simpoLossScalar`)**: Uses length-normalized average log-probability $\bar{\ell}_\theta(y) = \frac{1}{|y|}\log\pi_\theta(y\mid x)$ with target margin $\gamma$:

$$\mathcal{L}_{\text{SimPO}} = -\log\sigma\!\left(\beta(\bar{\ell}_\theta(y_w) - \bar{\ell}_\theta(y_l)) - \gamma\right)$$

- **DAPO (`dapoClipHigherLoss`)**: Decouples PPO's symmetric clip range into asymmetric $[\varepsilon_{\text{low}}, \varepsilon_{\text{high}}]$ (for example `0.2` and `0.28`) so rare exploratory reasoning tokens are not clipped prematurely:

$$\mathcal{L}_{\text{DAPO}} = -\frac{1}{G}\sum_{i=1}^{G}\min\!\left(r_i \hat{A}_i,\; \operatorname{clip}(r_i, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}})\hat{A}_i\right), \qquad r_i = \exp(\log\pi_\theta - \log\pi_{\text{old}})$$

| Method | Function / Class | Requires Ref Model? | Feedback Format | When to Use |
| --- | --- | :---: | --- | --- |
| **SFT (Masked)** | `sftMaskedCrossEntropy` | No | Prompt (`-100`) + completion | Stage-1 instruction tuning |
| **Reward Model** | `RewardModelHead`, `bradleyTerryRewardLoss` | No | `(chosen, rejected)` pairs | Train scalar reward model for RLHF / Best-of-N |
| **RLHF / PPO** | `rlhfPpoReward`, `AdaptiveKlController`, `ppoClippedLoss` | Yes | Online rollouts + RM | Online exploration with dynamic KL target |
| **DPO / cDPO** | `dpoLossScalar`, `dpoBatchLoss` | Yes | `(chosen, rejected)` pairs | Stable offline preference alignment |
| **IPO** | `ipoLossScalar` | Yes | `(chosen, rejected)` pairs | Squared margin loss resistant to DPO overfitting |
| **KTO** | `ktoLossScalar` | Yes | **Unpaired** thumbs-up / thumbs-down | Binary user feedback without pairs |
| **ORPO** | `orpoLossScalar` | **No** | SFT + `(chosen, rejected)` | Single-stage SFT + alignment (no ref model RAM) |
| **SimPO** | `simpoLossScalar` | **No** | Length-normalized `(chosen, rejected)` | Reference-free alignment with margin `gamma` |
| **CPO** | `cpoLossScalar` | **No** | `(chosen, rejected)` + NLL | Reference-free contrastive preference + NLL |
| **GRPO** | `grpoGroupAdvantages`, `grpoLoss` | Yes | Group of `G` completions + verifier | Critic-free reasoning alignment |
| **DAPO** | `dapoClipHigherLoss` | Optional | Group advantages (`clipLow`, `clipHigh`) | Asymmetric clip-higher prevents entropy collapse |
| **Best-of-N** | `bestOfNSelect` | No | `N` candidates + scores | Inference-time rejection sampling / reranking |

### Step-by-Step Alignment Implementation

```up
import { AdaptiveKlController, AutogradEngine, bestOfNSelect, cpoLossScalar, dapoClipHigherLoss, deviceCpu, dpoBatchLoss, ipoLossScalar, ktoLossScalar, orpoLossScalar, sftMaskedCrossEntropy, simpoLossScalar } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)

    # Step 1: Prompt-masked SFT loss (-100 tokens receive zero gradient)
    logits = eng.randnTensor([4, 8], 0.3, true)
    sft = sftMaskedCrossEntropy(eng, logits, [-100, -100, 2, 5], -100)
    eng.backward(sft)

    # Step 2: Reference-based (cDPO, IPO, KTO) & reference-free (ORPO, SimPO, CPO) losses
    dpo = dpoBatchLoss([-1.1], [-2.9], [-1.5], [-2.1], 0.1, 0.05)
    ipo = ipoLossScalar(-1.1, -2.9, -1.5, -2.1, 0.2)
    kto = ktoLossScalar(-1.1, -1.5, 0.05, true, 0.1, 1.0, 1.0)
    orpo = orpoLossScalar(0.9, -0.5, -1.7, 0.1)
    simpo = simpoLossScalar(-0.5, -1.7, 2.0, 0.5)
    cpo = cpoLossScalar(-1.1, -2.9, 0.8, 0.1, 1.0)

    # Step 3: Online DAPO asymmetric clip-higher + Adaptive KL + Best-of-N selection
    dapo = dapoClipHigherLoss([-0.7, -1.3], [-0.9, -1.2], [1.1, -0.6], 0.2, 0.28)
    klCtrl = AdaptiveKlController(0.05, 0.05, 100.0)
    nextBeta = klCtrl.update(0.09, 10)
    best = bestOfNSelect(["draft_a", "draft_b", "draft_c"], [0.4, 0.92, 0.65])

    print("sft=" + formatFloat(sft.item(), 3) + " dpo=" + formatFloat(dpo, 3) + " ipo=" + formatFloat(ipo, 3) + " kto=" + formatFloat(kto, 3))
    print("orpo=" + formatFloat(orpo, 3) + " simpo=" + formatFloat(simpo, 3) + " cpo=" + formatFloat(cpo, 3) + " dapo=" + formatFloat(dapo, 3) + " beta=" + formatFloat(nextBeta, 4) + " best=" + str(best))
}
```
