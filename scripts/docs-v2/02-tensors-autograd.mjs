// Group 2: Tensors & Autograd (6 single-concept chapters)
export const GROUP_2_CHAPTERS = [
  {
    slug: "tensors-and-broadcasting",
    group: "Tensors & Autograd",
    title: "Tensors & Broadcasting",
    description: "N-D tensor storage, row-major strides, zero-copy transpose views, NumPy/PyTorch broadcasting rules, slicing, concatenation, and binary serialization.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/functional_and_fusion.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "autograd-engine", reason: "Track gradients through broadcasted ops and inspect reverse-mode VJP reduction." },
      { slug: "kernel-fusion", reason: "Eliminate intermediate tensor allocations with Tensor.lazy() and jit()." },
      { slug: "core-layers", reason: "Feed N-D tensors [B, C, H, W] and [B, T, D] into neural layers." },
      { slug: "hardware-backends", reason: "Place tensors on CPU SIMD, CUDA, Metal, or Web ES2022 devices." },
    ],
    sections: [
      {
        id: "storage-strides",
        heading: "N-D Storage, Strides & Contiguous Views",
        body: "Every `Tensor` stores a flat floating-point buffer paired with `shape`, `strides`, and `offset`. Metadata-only views like `tensorTransposeView` permute `strides` in O(1) without copying data, while `tensorContiguous` materializes a dense row-major buffer when a downstream BLAS/GEMM kernel requires contiguous memory.",
        shapeFlow: ["Raw List [6]", "Tensor [2, 3] strides=[3, 1]", "Transpose View [3, 2] strides=[1, 3]", "Contiguous [3, 2] strides=[2, 1]"],
        math: {
          title: "Strided Memory Indexing & Broadcast Shape Rule",
          formulas: [
            { label: "Row-Major Element Offset", tex: "\\text{idx}(i_0, \\dots, i_{k-1}) = \\text{offset} + \\sum_{d=0}^{k-1} i_d \\cdot s_d" },
            { label: "Right-Aligned Broadcast Dimension", tex: "d_{\\text{out}} = \\begin{cases} \\max(a, b) & \\text{if } a = b \\lor a = 1 \\lor b = 1 \\\\ \\text{error} & \\text{otherwise} \\end{cases}" },
          ],
          legend: [
            "s_d is the stride along axis d; for contiguous C-order tensors, s_d = ∏_{j>d} shape[j].",
            "Broadcasting aligns trailing axes from right to left and implicitly expands size-1 dimensions without allocating.",
          ],
        },
        codeTitle: "tensors_broadcasting.up",
        codeLang: "up",
        runnable: true,
        liveKey: "tensor-broadcast",
        code: `import { toTensor, randn, cat, stack, tensorTransposeView, tensorContiguous, tensorBroadcastShapes, mlFormatShape, tensorSerializeBytes, tensorDeserializeBytes } from up.ml

func main() {
    a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]].toTensor()   # [2, 3]
    bias = [10.0, 20.0, 30.0].toTensor()                # [3] -> broadcasts to [2, 3]
    shifted = a.add(bias)

    viewT = tensorTransposeView(shifted, 0, 1)          # O(1) strided view [3, 2]
    denseT = tensorContiguous(viewT)

    joined = cat([a, shifted], 0)                       # [4, 3]
    stacked = stack([a, shifted], 0)                    # [2, 2, 3]
    bcShape = tensorBroadcastShapes([4, 1, 3], [1, 5, 3])

    raw = tensorSerializeBytes(denseT)
    restored = tensorDeserializeBytes(raw)

    print("shifted[0,0]=" + formatFloat(shifted.data[0], 1), "viewContig=" + str(viewT.isContiguous()), "denseContig=" + str(denseT.isContiguous()))
    print("cat=" + mlFormatShape(joined.shape), "stack=" + mlFormatShape(stacked.shape), "bc=" + mlFormatShape(bcShape))
    print("serializedBytes=" + str(len(raw)), "restoredShape=" + mlFormatShape(restored.shape))
}`,
        pitfalls: [
          "Non-contiguous views in raw `data` indexing: Reading `viewT.data[i]` directly bypasses `strides` and `offset`. Always call `tensorContiguous(viewT)` before passing raw slices to external FFI or flat loops.",
          "Accidental outer-product broadcasting: Adding `[N, 1]` and `[1, N]` silently produces an `[N, N]` matrix (O(N²) memory!). Inspect `mlFormatShape(t.shape)` whenever loss or activation shapes unexpectedly grow.",
          "Shape mismatch diagnostics: `up.ml` prints the layer name, expected shape, and actual shape (for example `[4, 8]` vs `[4, 16]`) rather than crashing with opaque index-out-of-bounds errors.",
        ],
      },
      {
        id: "tensor-ops-reference",
        heading: "Core Tensor Operations & Selection Guide",
        body: "Use metadata views (`reshape`, `transpose`) when changing logical layout, structural ops (`cat`, `stack`, `slice`) when assembling batches, and `einsum` for expressive multi-axis contractions.",
        table: {
          headers: ["Operation", "Shape Transform", "Allocates Copy?", "Autograd Support"],
          rows: [
            ["a.add(b) / a.mul(b)", "Broadcasted [..., M, N]", "Yes (result buffer)", "Full VJP with broadcast un-reduction"],
            ["a.matmul(b) / a.bmm(b)", "[..., M, K] × [..., K, N] → [..., M, N]", "Yes (AVX2/BLAS GEMM)", "Full dA = dY·Bᵀ, dB = Aᵀ·dY"],
            ["tensorTransposeView(a, d0, d1)", "Swaps axes d0 and d1", "No (O(1) stride swap)", "Use a.transpose(d0, d1) for autograd"],
            ["cat([a, b], dim)", "Concatenates along existing axis", "Yes", "Slices upstream grad back to each input"],
            ["stack([a, b], dim)", "Inserts a new axis of length len(list)", "Yes", "Unbinds upstream grad along dim"],
            ["tensorSerializeBytes(a)", "Exact shape + IEEE-754 bytes", "Yes (Bytes buffer)", "N/A (persistence / RPC)"],
          ],
        },
      },
    ],
  },

  {
    slug: "autograd-engine",
    group: "Tensors & Autograd",
    title: "Autograd Engine & Computation Graphs",
    description: "Reverse-mode automatic differentiation (VJP), topological backward traversal, explicit tape management, O(1) inference scopes, and finite-difference gradcheck.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/autograd_and_mechanics.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "tensors-and-broadcasting", reason: "Understand how broadcasted shapes reduce gradients during backward()." },
      { slug: "functional-transforms", reason: "Compute Jacobians (jacrev/jacfwd) and pure valueAndGrad without mutable state." },
      { slug: "loss-functions", reason: "Explore numerically stable backward formulas for CrossEntropy, Focal, and CTC." },
      { slug: "mixed-precision-amp", reason: "Recompute activations during backward with gradCheckpoint to cut peak memory." },
    ],
    sections: [
      {
        id: "reverse-mode-vjp",
        heading: "Reverse-Mode VJP & Finite-Difference Gradcheck",
        body: "For scalar objectives L(θ) with millions of parameters, reverse-mode differentiation computes the entire gradient vector ∇_θ L in a single backward pass whose cost is a small constant multiple of the forward pass. `up.ml` also ships a central-difference `gradCheck` harness so custom ops can be verified to `< 1e-7` accuracy in f64.",
        shapeFlow: ["Leaf Params (requiresGrad=true)", "Forward DAG Recording", "Scalar Loss.backward()", "Reverse Topological VJP", "Leaf .grad Populated"],
        math: {
          title: "Reverse-Mode Vector-Jacobian Product & Central-Difference Verification",
          formulas: [
            { label: "Reverse-Mode Chain Rule", tex: "\\bar{x} = \\frac{\\partial \\mathcal{L}}{\\partial x} = \\sum_{v \\in \\text{out}(x)} \\left(\\frac{\\partial v}{\\partial x}\\right)^{\\!\\top} \\bar{v}" },
            { label: "Central-Difference Gradcheck", tex: "\\frac{\\partial f}{\\partial x_i} \\approx \\frac{f(x + \\varepsilon e_i) - f(x - \\varepsilon e_i)}{2\\varepsilon}, \\quad \\text{err} = O(\\varepsilon^2)" },
          ],
          legend: [
            "v̄ is the upstream cotangent flowing back from the scalar loss.",
            "Central differences cancel first-order truncation error, achieving ~1e-9 accuracy at ε = 1e-5 in float64.",
          ],
        },
        steps: [
          { title: "Build the dynamic graph during forward", text: "Any operation involving at least one `requiresGrad = true` tensor records a backward node linking inputs and saved activations." },
          { title: "Accumulate cotangents via backward()", text: "Calling `loss.backward()` runs reverse topological sort and sums gradients into every leaf tensor's `.grad` buffer (handling fan-out diamond graphs automatically)." },
          { title: "Verify custom math with gradCheck", text: "Always validate custom differentiable blocks with `gradCheck(fn, x, 1e-5, 1e-4, 1e-3)` before launching long training runs." },
        ],
        codeTitle: "autograd_gradcheck.up",
        codeLang: "up",
        runnable: true,
        liveKey: "autograd-gradcheck",
        code: `import { Tensor, randn, gradCheck, noGradScope, AutogradEngine, deviceCpu } from up.ml

func main() {
    x = randn([2, 3], 7, 0.5, true)
    rep = gradCheck(func(t: Tensor) -> Tensor { return t.mul(t).gelu().sum() }, x, 1e-5, 1e-4, 1e-3)
    print("gradCheck passed=" + str(rep.passed), "maxAbsErr=" + formatFloat(rep.maxAbsError, 8))

    # Explicit AutogradEngine tape lifecycle & zero-tape inference scope:
    eng = AutogradEngine(deviceCpu(), 42)
    w = eng.randnTensor([3, 2], 0.4, true)
    inp = eng.makeTensor([2, 3], [1.0, -0.5, 0.25, 0.3, 0.8, -0.4], false)
    loss = eng.mean(eng.relu(eng.matmul(inp, w)))
    eng.backward(loss)
    tapeBefore = len(eng.tape)
    eng.clearTape()

    noGradScope { _ =>
        pred = x.mul(x)
        print("tapeBefore=" + str(tapeBefore), "tapeAfterClear=" + str(len(eng.tape)), "noGrad=" + str(pred.requiresGrad))
    }
}`,
        pitfalls: [
          "Tape memory leak in `AutogradEngine` loops: When using explicit `AutogradEngine`, call `eng.clearTape()` at the start of every training iteration — otherwise every past step's activations stay alive until OOM.",
          "Evaluating validation sets without `noGradScope`: Leaving autograd enabled during evaluation retains intermediate tensors for every validation batch, doubling memory usage unnecessarily.",
          "Non-differentiable kinks in `gradCheck`: Testing finite differences right on `x = 0` for `relu(x)` or `abs(x)` can trip finite-difference checks because left/right subgradients differ.",
        ],
      },
      {
        id: "live-autograd-runner",
        heading: "Interactive Live Run: Backpropagation & Loss Convergence",
        body: "Adjust training epochs and learning rate to run the real transpiled `up.ml` autograd MLP in your browser and inspect live forward/backward loss reduction.",
        liveDemo: {
          kind: "live-xor",
          title: "Live up.ml Autograd MLP Runner (uptrans ES2022)",
          caption: "Executes webDemoMlpXor from src/web_demos.up directly in your browser with real AdamW backward passes.",
        },
      },
    ],
  },

  {
    slug: "parameter-initialization",
    group: "Tensors & Autograd",
    title: "Parameter Initialization",
    description: "Preserve signal and gradient variance across deep layers using Xavier/Glorot, Kaiming/He, LeCun, Orthogonal, and GPT-style residual scaling.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/autograd_and_mechanics.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "autograd-engine", reason: "See how poorly scaled initial weights cause vanishing or exploding VJP norms." },
      { slug: "core-layers", reason: "Review default initialization inside Linear, Conv2d, and Normalization layers." },
      { slug: "optimizers-and-schedulers", reason: "Combine proper init with LR warmup and AdamW weight decay." },
    ],
    sections: [
      {
        id: "variance-preservation",
        heading: "Variance-Preserving Initialization Theory",
        body: "If an L-layer network initializes weights with standard deviation slightly too large (`> 1/√fan_in`) or too small (`< 1/√fan_in`), activation and gradient variances grow or decay exponentially as `c^L`. Xavier and Kaiming initialization pick the exact variance that keeps signal magnitude constant across depth.",
        math: {
          title: "Xavier/Glorot, Kaiming/He & Residual Depth Scaling",
          formulas: [
            { label: "Xavier / Glorot Normal (Tanh, Sigmoid, Linear)", tex: "W \\sim \\mathcal{N}\\!\\left(0,\\; \\frac{2}{n_{\\text{in}} + n_{\\text{out}}}\\right)" },
            { label: "Kaiming / He Normal (ReLU, SiLU, GELU)", tex: "W \\sim \\mathcal{N}\\!\\left(0,\\; \\frac{2}{n_{\\text{in}}}\\right)" },
            { label: "GPT Residual Projection Scaling", tex: "W_{\\text{proj}} \\sim \\mathcal{N}\\!\\left(0,\\; \\frac{\\sigma_0^2}{2 N_{\\text{layers}}}\\right)" },
          ],
          legend: [
            "n_in (fan_in) and n_out (fan_out) are the input and output feature counts of the layer.",
            "The factor of 2 in Kaiming compensates for ReLU zeroing out half of the zero-mean pre-activations.",
            "Scaling residual output projections by 1/√(2L) keeps residual stream variance O(1) in deep Transformers.",
          ],
        },
        codeTitle: "init_variance_check.up",
        codeLang: "up",
        runnable: true,
        liveKey: "init-variance",
        code: `import { Linear, randn, noGradScope } from up.ml

func main() {
    # Measure activation variance across a 6-layer MLP with variance-preserving init
    x = randn([16, 32], 42, 1.0, false)
    layers = [
        Linear(32, 32, true, 100), Linear(32, 32, true, 101), Linear(32, 32, true, 102),
        Linear(32, 32, true, 103), Linear(32, 32, true, 104), Linear(32, 32, true, 105)
    ]
    noGradScope { _ =>
        h = x
        for i in range(6) {
            h = layers[i].forward(h).gelu()
        }
        meanVal = h.mean().item()
        diff = h.addScalar(-meanVal)
        varVal = diff.mul(diff).mean().item()
        print("depth=6", "mean=" + formatFloat(meanVal, 4), "var=" + formatFloat(varVal, 4), "numel=" + str(h.numel()))
    }
}`,
        table: {
          headers: ["Initializer", "Recommended Activation / Layer", "PyTorch Equivalent", "Why Choose It"],
          rows: [
            ["Xavier / Glorot", "Tanh, Sigmoid, Softmax projections", "nn.init.xavier_normal_", "Balances forward & backward variance for symmetric activations"],
            ["Kaiming / He", "ReLU, LeakyReLU, GELU, SiLU, Conv2d", "nn.init.kaiming_normal_", "Compensates for negative-half attenuation in ReLU-family ops"],
            ["Small Normal (0.02)", "Embeddings & Transformer projections", "nn.init.normal_(std=0.02)", "Standard LLM recipe; scale output proj by 1/√(2L)"],
            ["Ones / Zeros", "Norm gamma = 1, beta/bias = 0", "nn.init.ones_ / zeros_", "Starts normalization layers as an exact identity map"],
          ],
        },
        pitfalls: [
          "Initializing all weights to zero: Every hidden unit computes identical outputs and receives identical gradients, permanently breaking symmetry so the network behaves like a 1-neuron model.",
          "Forgetting to scale deep residual projections: In 24+ layer Transformers without `1/√(2L)` scaling on attention/MLP output projections, initial logits explode into Softmax saturation on step 0.",
        ],
      },
    ],
  },

  {
    slug: "loss-functions",
    group: "Tensors & Autograd",
    title: "Loss Functions",
    description: "Numerically stable CrossEntropy, FocalLoss, CTCLoss, BCEWithLogits, KLDiv, Huber, MSE, and L1 losses — including extreme logit (±1000) overflow protection.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/autograd_and_mechanics.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "autograd-engine", reason: "Verify custom loss backward passes using central-difference gradCheck." },
      { slug: "optimizers-and-schedulers", reason: "Clip gradients and step parameters after computing loss.backward()." },
      { slug: "llm-alignment", reason: "Go beyond standard cross-entropy with DPO, ORPO, and SimPO preference losses." },
    ],
    sections: [
      {
        id: "stable-losses",
        heading: "Numerically Stable Classification, Sequence & Regression Losses",
        body: "Naive `log(softmax(z))` overflows to `NaN` whenever `z > 709` in float64 (or `z > 88` in float32). Every probabilistic loss in `up.ml` uses the shifted LogSumExp identity so even extreme logits like `±1000` produce exact finite losses and bounded gradients.",
        shapeFlow: ["Logits [B, C]", "Shift z - max(z)", "LogSumExp [B]", "Per-Sample Loss [B]", "Mean Scalar []"],
        math: {
          title: "Stable Cross-Entropy, Focal Modulation & CTC Forward-Backward",
          formulas: [
            { label: "LogSumExp Cross-Entropy (Overflow-Safe)", tex: "\\mathcal{L}_{\\text{CE}}(z, y) = -\\left(z_y - m - \\log\\sum_c e^{z_c - m}\\right), \\quad m = \\max_c z_c" },
            { label: "Focal Loss (Hard-Example Mining)", tex: "\\mathcal{L}_{\\text{Focal}}(p_t) = -\\alpha_t (1 - p_t)^{\\gamma} \\log(p_t)" },
            { label: "Huber / Smooth-L1 Loss", tex: "\\mathcal{L}_{\\delta}(r) = \\begin{cases} \\frac{1}{2} r^2 & |r| \\le \\delta \\\\ \\delta(|r| - \\frac{1}{2}\\delta) & |r| > \\delta \\end{cases}" },
          ],
          legend: [
            "Subtracting m = max_c z_c guarantees every exponent lies in (0, 1], preventing exp(+1000) = Inf.",
            "Focal γ > 0 down-weights easy well-classified examples in imbalanced detection/classification datasets.",
            "Huber transitions smoothly from quadratic L2 near zero to linear L1 for outliers, preventing gradient spikes.",
          ],
        },
        codeTitle: "losses_showcase.up",
        codeLang: "up",
        runnable: true,
        liveKey: "losses-stable",
        code: `import { toTensor, randn, CrossEntropyLoss, FocalLoss, CTCLoss, HuberLoss } from up.ml

func main() {
    # Extreme logits (+/- 1000) remain 100% finite thanks to LogSumExp shifting
    extremeLogits = [[1000.0, -1000.0, 0.0], [-500.0, 500.0, 100.0]].toTensor()
    ce = CrossEntropyLoss(0.05)
    ceLoss = ce.forward(extremeLogits, [0, 1])

    logits = randn([4, 5], 12, 0.6, true)
    focal = FocalLoss(2.0, 0.25)
    focalLoss = focal.forward(logits, [0, 2, 4, 1])
    focalLoss.backward()

    # Sequence alignment without frame-level labels via CTCLoss
    ctc = CTCLoss(0)
    logProbs = randn([6, 1, 5], 4, 0.5, true).logSoftmax(-1)
    ctcLoss = ctc.forward(logProbs, [[1, 2, 3]])

    pred = [1.0, 5.0, -2.0].toTensor()
    tgt = [1.2, 1.0, -2.1].toTensor()
    huber = HuberLoss(1.0).forward(pred, tgt)

    print("extremeCE=" + formatFloat(ceLoss.item(), 4), "focal=" + formatFloat(focalLoss.item(), 4))
    print("ctc=" + formatFloat(ctcLoss.item(), 4), "huber=" + formatFloat(huber.item(), 4))
}`,
        table: {
          headers: ["Loss Class", "Input Expected", "Target Format", "When to Use"],
          rows: [
            ["CrossEntropyLoss(smoothing)", "Raw logits [B, C]", "List<int> class indices", "Multi-class classification & next-token LLM training"],
            ["FocalLoss(gamma, alpha)", "Raw logits [B, C]", "List<int> class indices", "Severely imbalanced classes (fraud, anomaly, object detection)"],
            ["CTCLoss(blank)", "logSoftmax probs [T, B, C]", "List<List<int>> token seqs", "Speech ASR / OCR when input & output alignments differ"],
            ["HuberLoss(delta) / L1 / MSE", "Continuous preds [B, ...]", "Continuous Tensor [B, ...]", "Regression (Huber/L1 for noisy outliers, MSE for Gaussian noise)"],
            ["BCEWithLogitsLoss", "Raw logits [B, K]", "Binary Tensor {0, 1}", "Multi-label tagging where multiple classes can be active at once"],
          ],
        },
        pitfalls: [
          "Applying `softmax()` before `CrossEntropyLoss`: `CrossEntropyLoss` expects raw unnormalized logits. Passing already-softmaxed probabilities squashes gradients and prevents loss from converging toward 0.",
          "Passing raw logits to `CTCLoss`: Unlike `CrossEntropyLoss`, `CTCLoss` expects log-probabilities (`logits.logSoftmax(-1)`) shaped `[T, B, C]` where `T >= 2*targetLen + 1` for repeated tokens.",
        ],
      },
    ],
  },

  {
    slug: "optimizers-and-schedulers",
    group: "Tensors & Autograd",
    title: "Optimizers & LR Schedulers",
    description: "Decoupled AdamW, SGD with momentum, Lion, Adafactor, global gradient norm clipping, and Cosine / OneCycle / ReduceLROnPlateau schedules.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/autograd_and_mechanics.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "training-lifecycle", reason: "Wire optimizers, LR schedulers, EMA, and EarlyStopping into a full training loop." },
      { slug: "mixed-precision-amp", reason: "Guard optimizer.step() against FP16 overflow with AmpGradScaler." },
      { slug: "checkpointing-and-serialization", reason: "Save and restore AdamW moment states (m, v, step) for exact resume." },
    ],
    sections: [
      {
        id: "adamw-and-clipping",
        heading: "Decoupled Weight Decay (AdamW) & Overflow-Safe Gradient Clipping",
        body: "Classical L2 regularization adds `λθ` to the gradient before adaptive moment division, which weakens regularization on large-gradient parameters. `AdamW` decouples weight decay directly from the parameter update, matching modern Transformer and vision recipes. Pair it with `clipGradNorm` (which also sanitizes NaN/Inf gradients safely) to stabilize deep RNNs and LLMs.",
        math: {
          title: "AdamW Decoupled Update & Global L2 Gradient Clipping",
          formulas: [
            { label: "Bias-Corrected Moments & Decoupled Decay", tex: "m_t = \\beta_1 m_{t-1} + (1 - \\beta_1) g_t, \\quad v_t = \\beta_2 v_{t-1} + (1 - \\beta_2) g_t^2" },
            { label: "Parameter Step", tex: "\\theta_t = \\theta_{t-1}(1 - \\eta \\lambda) - \\eta \\frac{\\hat{m}_t}{\\sqrt{\\hat{v}_t} + \\epsilon}" },
            { label: "Global Norm Clipping", tex: "g \\leftarrow g \\cdot \\min\\!\\left(1,\\; \\frac{\\tau}{\\|g\\|_2 + 10^{-12}}\\right)" },
          ],
          legend: [
            "λ is decoupled weight decay (typically 0.01–0.1 for Transformers; 0.0 for biases and LayerNorm/RMSNorm).",
            "clipGradNorm rescales the global norm across all parameters jointly so gradient direction is preserved.",
          ],
        },
        codeTitle: "adamw_onecycle.up",
        codeLang: "up",
        runnable: true,
        liveKey: "optim-onecycle",
        code: `import { Linear, AdamW, OneCycleLR, clipGradNorm, randn } from up.ml

func main() {
    fc = Linear(8, 4, true, 1)
    opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
    sched = OneCycleLR(1e-2, 20, 0.3, 25.0, 1000.0)
    x = randn([4, 8], 2, 0.5, false)

    lrStart = 0.0
    lrPeak = 0.0
    lrEnd = 0.0
    lastNorm = 0.0
    for step in range(20) {
        lr = sched.step()
        if step == 0 { lrStart = lr }
        if lr > lrPeak { lrPeak = lr }
        lrEnd = lr
        opt.setLr(lr)
        opt.zeroGrad()
        loss = fc.forward(x).pow(2.0).mean()
        loss.backward()
        lastNorm = clipGradNorm(fc.parameters(), 1.0)
        opt.step()
    }
    print("lrStart=" + formatFloat(lrStart, 5), "lrPeak=" + formatFloat(lrPeak, 5), "lrEnd=" + formatFloat(lrEnd, 6))
    print("clippedGradNorm=" + formatFloat(lastNorm, 4))
}`,
        table: {
          headers: ["Optimizer / Scheduler", "Memory per Param", "Best Workload", "Key Hyperparameters"],
          rows: [
            ["AdamW", "2× (m, v states)", "Transformers, LLMs, general DL", "lr=3e-4, beta1=0.9, beta2=0.95/0.999, wd=0.01–0.1"],
            ["SGD + Momentum", "1× (velocity)", "CNNs, ResNets, convex problems", "lr=0.01–0.1, momentum=0.9, nesterov"],
            ["Lion", "1× (sign momentum)", "Memory-constrained vision/LLM", "lr ~3–10× smaller than AdamW, wd ~3–10× larger"],
            ["OneCycleLR", "O(1)", "Fast super-convergence on fixed budgets", "maxLr, totalSteps, pctStart=0.3"],
            ["ReduceLROnPlateau", "O(1)", "Noisy validation curves", "factor=0.5, patience=3..10"],
          ],
        },
        pitfalls: [
          "Calling `clipGradNorm` *before* `scaler.unscale()` in AMP: Clipping scaled gradients clips them `scale` times too aggressively. Always unscale first, then clip.",
          "Stepping a per-epoch scheduler inside the inner batch loop: `OneCycleLR` and `CosineAnnealingLR` expect `totalSteps` to match how often you call `sched.step()` — mismatching causes LR to collapse prematurely.",
        ],
      },
    ],
  },

  {
    slug: "mixed-precision-amp",
    group: "Tensors & Autograd",
    title: "Mixed Precision (AMP) & Checkpointing",
    description: "Cut memory footprint by 2×–4× and accelerate tensor cores using FP16/BF16 casting, dynamic AmpGradScaler, gradient checkpointing, and micro-batch accumulation.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/autograd_and_mechanics.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "optimizers-and-schedulers", reason: "Combine AmpGradScaler with AdamW and clipGradNorm safely." },
      { slug: "distributed-training", reason: "Stack AMP and activation checkpointing with ZeRO/FSDP for multi-billion models." },
      { slug: "quantization", reason: "Move from FP16/BF16 training to INT8/INT4 post-training quantization for inference." },
    ],
    sections: [
      {
        id: "fp16-bf16-scaler",
        heading: "FP16 vs BF16, Dynamic Loss Scaling & Activation Checkpointing",
        body: "FP16 offers 10 bits of mantissa precision but only 5 exponent bits (max `65,504`, subnormal underflow below `6×10⁻⁵`). `AmpGradScaler` multiplies the loss by a dynamic factor `S` before `backward()` to push small gradients into representable FP16 range, unscales them before `opt.step()`, and automatically skips any step containing `Inf` or `NaN` while halving `S`. Pair AMP with `gradCheckpoint` (recomputing activations during backward) and `DynamicGradAccumulator` to train larger batches on limited RAM/VRAM.",
        shapeFlow: ["FP32 Master Weights", "Cast FP16/BF16 Forward", "S × Loss → backward()", "Unscale /S + Inf Check", "Safe FP32 AdamW Step"],
        math: {
          title: "Dynamic Loss Scaling & Gradient Checkpointing Tradeoff",
          formulas: [
            { label: "Scaled Backward & Safe Unscale", tex: "\\tilde{g} = \\nabla_\\theta (S \\cdot \\mathcal{L}), \\qquad g = \\frac{\\tilde{g}}{S}, \\qquad S_{t+1} = \\begin{cases} 0.5\\,S_t & \\text{if } \\exists\\,\\text{Inf/NaN} \\\\ 2\\,S_t & \\text{after } K \\text{ clean steps} \\end{cases}" },
            { label: "Checkpointed Memory Complexity", tex: "\\text{Mem}_{\\text{std}} = O(L), \\qquad \\text{Mem}_{\\text{ckpt}} = O(\\sqrt{L}) \\quad (+\\sim 33\\%\\text{ compute})" },
          ],
          legend: [
            "BF16 shares FP32's 8-bit exponent range (±3.4e38) so it rarely needs loss scaling, whereas FP16 requires AmpGradScaler.",
            "gradCheckpoint runs forward under noGradScope and replays the segment during backward, trading one extra forward pass for massive memory savings.",
          ],
        },
        codeTitle: "amp_checkpoint_accum.up",
        codeLang: "up",
        runnable: true,
        liveKey: "amp-ckpt",
        code: `import { Tensor, Linear, AdamW, AmpGradScaler, gradCheckpoint, castTensorFp16, castTensorBf16, DynamicGradAccumulator, randn } from up.ml

func main() {
    fc = Linear(8, 8, true, 1)
    opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
    scaler = AmpGradScaler(512.0, 2.0, 0.5, 50, true)
    accum = DynamicGradAccumulator(fc.parameters(), 2)

    steppedCount = 0
    for mb in range(2) {
        x = randn([4, 8], 10 + mb, 0.5, true)
        # Recompute hidden activations on backward to cut peak memory:
        y = gradCheckpoint(func(t: Tensor) -> Tensor { return fc.forward(t).relu() }, x)
        loss = y.mul(y).mean()
        scaler.scaleLoss(loss).backward()
        if accum.accumulate(fc.parameters()) {
            ok = scaler.step(fc.parameters(), func() { opt.step() })
            scaler.update(ok)
            if ok { steppedCount += 1 }
            opt.zeroGrad()
        }
    }

    sample = randn([2, 4], 7, 0.5, false)
    y16 = castTensorFp16(sample)
    ybf = castTensorBf16(sample)
    print("accumSteps=" + str(steppedCount), "scale=" + formatFloat(scaler.scale, 1), "fp16[0]=" + formatFloat(y16.data[0], 4), "bf16[0]=" + formatFloat(ybf.data[0], 4))
}`,
        table: {
          headers: ["Precision Mode", "Exponent / Mantissa", "Needs GradScaler?", "Best Hardware Target"],
          rows: [
            ["FP32 (default)", "8 exp / 23 mantissa", "No", "Reference training, small models, gradcheck"],
            ["BF16", "8 exp / 7 mantissa", "Rarely (same range as FP32)", "Ampere+ CUDA, Apple Silicon M3+, TPU, AVX-512"],
            ["FP16", "5 exp / 10 mantissa", "Yes (AmpGradScaler mandatory)", "Older GPUs (Turing/Volta), Apple M1/M2, Edge GPU"],
          ],
        },
        pitfalls: [
          "FP16 underflow on tiny gradients: Without `AmpGradScaler`, gradients below `5.96e-8` round to exact zero in FP16, silently freezing training while loss appears flat.",
          "Stochastic layers inside `gradCheckpoint`: If you wrap a `Dropout` layer inside `gradCheckpoint`, ensure deterministic seeding or place dropout outside the checkpointed segment so forward and recomputed backward masks stay aligned.",
        ],
      },
    ],
  },
];
