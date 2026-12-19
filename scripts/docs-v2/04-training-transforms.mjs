// Group 4: Training, Transforms & Data (6 single-concept chapters)
export const GROUP_4_CHAPTERS = [
  {
    slug: "training-lifecycle",
    group: "Training, Transforms & Data",
    title: "Training Lifecycle & Evaluation",
    description: "Production training loops: train()/eval()/infer() separation, ModelEma weight averaging, EarlyStopping, reactive NaN guards, and validation metrics.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/training_and_finetuning.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "optimizers-and-schedulers", reason: "Pair training loops with AdamW, OneCycleLR, and global gradient clipping." },
      { slug: "checkpointing-and-serialization", reason: "Persist best/latest snapshots and resume mid-epoch cleanly." },
      { slug: "experiment-tracking", reason: "Stream epoch metrics to JSONL, WandB/MLflow sinks, and HTML5 reports." },
      { slug: "visualization-and-progress", reason: "Add animated terminal progress bars and SVG loss curves." },
    ],
    sections: [
      {
        id: "lifecycle-primitives",
        heading: "Complete Production Loop: EMA, EarlyStopping & Reactive Guards",
        body: "Robust training separates training updates (`model.train()`, autograd active, Dropout/BN stochastic) from evaluation (`model.eval()` / `model.infer()`, zero-tape deterministic) and tracks exponential moving average weights (`ModelEma`) plus automatic `EarlyStopping` and `ReactiveTrainer` NaN guards.",
        shapeFlow: ["Epoch Start", "Train Step (train() + backward + clip)", "EMA Update (θ_ema ← 0.999 θ_ema + 0.001 θ)", "Eval (infer() / noGradScope)", "EarlyStopping + Checkpoint"],
        math: {
          title: "Exponential Moving Average (ModelEma) Weights",
          formulas: [
            { label: "Shadow Weight Update", tex: "\\theta_{\\text{ema}}^{(t)} = \\mu \\cdot \\theta_{\\text{ema}}^{(t-1)} + (1 - \\mu) \\cdot \\theta^{(t)}, \\qquad \\mu \\in [0.99, 0.9999]" },
          ],
          legend: [
            "Evaluating with EMA shadow weights smooths SGD/AdamW step noise and consistently improves generalization on vision and diffusion models.",
          ],
        },
        codeTitle: "production_lifecycle.up",
        codeLang: "up",
        runnable: true,
        liveKey: "lifecycle-train",
        code: `import { Linear, AdamW, ModelEma, EarlyStopping, ReactiveTrainer, randn, noGradScope } from up.ml

func main() {
    fc = Linear(8, 4, true, 1)
    opt = AdamW(fc.parameters(), 0.05, 0.9, 0.999, 1e-8, 0.01)
    ema = ModelEma(fc.parameters(), 0.95)
    stopper = EarlyStopping(3, 1e-4, true)
    reactive = ReactiveTrainer().enableEarlyStopping(3).enableNanGuard()

    xTrain = randn([8, 8], 10, 0.5, false)
    yTrain = randn([8, 4], 11, 0.2, false)
    xVal = randn([4, 8], 12, 0.5, false)
    yVal = randn([4, 4], 13, 0.2, false)

    lastVal = 0.0
    stopped = false
    for ep in range(6) {
        opt.zeroGrad()
        diff = fc.forward(xTrain).sub(yTrain)
        loss = diff.mul(diff).mean()
        loss.backward()
        opt.step()
        ema.update(fc.parameters())

        noGradScope { _ =>
            vDiff = fc.forward(xVal).sub(yVal)
            lastVal = vDiff.mul(vDiff).mean().item()
        }
        reactive.recordStep(ep + 1, lastVal, 0.05, 0.5)
        if stopper.observe(lastVal) {
            stopped = true
            break
        }
    }
    print("epochsRun=" + str(int(reactive.step.get())), "valLoss=" + formatFloat(lastVal, 4), "earlyStopped=" + str(stopped))
}`,
        demo: {
          light: "/examples/08_training_viz_and_progress/train_val_curve_light.svg",
          dark: "/examples/08_training_viz_and_progress/train_val_curve_dark.svg",
          alt: "Real up.ml train vs validation loss curve with best epoch marker",
          caption: "Train vs validation convergence generated natively by examples/08_training_viz_and_progress.",
        },
        pitfalls: [
          "Data leakage from fitting scalers or EMA stats on validation splits: Fit normalization statistics strictly on training folds and evaluate validation inside `noGradScope`.",
          "Evaluating `EarlyStopping` on training loss instead of validation loss: Training loss drops monotonically even while the model severely overfits.",
        ],
      },
    ],
  },

  {
    slug: "functional-transforms",
    group: "Training, Transforms & Data",
    title: "Functional Transforms (grad, vmap, jit)",
    description: "JAX-inspired composable pure transforms: grad, valueAndGrad, jacrev, jacfwd, vmap batch vectorization, scan, PyTree parameter maps, and stateless PRNGKey splitting.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/functional_and_fusion.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "autograd-engine", reason: "Compare imperative Tensor.backward() with pure valueAndGrad and Jacobians." },
      { slug: "kernel-fusion", reason: "Accelerate pure transformed functions with LazyTensor fusion and jit()." },
      { slug: "pytorch-migration", reason: "See side-by-side JAX / torch.func to up.ml translation tables." },
    ],
    sections: [
      {
        id: "pure-transforms",
        heading: "Differentiation, Vectorization & Stateless PRNGKey",
        body: "When writing meta-learning, per-sample gradient clipping, physics-informed neural networks (PINNs), or sensitivity analysis, pure functional transforms avoid hidden mutable state. `jacrev` computes reverse-mode Jacobians (fast when outputs < inputs), `jacfwd` computes forward-mode Jacobians (fast when inputs < outputs), `vmap` lifts single-example functions over batches automatically, and `prngKey(seed).split(n)` produces reproducible independent random streams.",
        shapeFlow: ["f: [D] → [M]", "jacrev / jacfwd → [M, D]", "vmap(f, inAxis=0): [B, D] → [B, M]", "prngKey(42).split(2) → [k0, k1]"],
        math: {
          title: "Forward vs Reverse Jacobian Complexity & Stateless PRNG Split",
          formulas: [
            { label: "Jacobian Matrix (m outputs, n inputs)", tex: "J_f(x)_{ij} = \\frac{\\partial f_i(x)}{\\partial x_j}, \\qquad \\text{jacrev}: O(m), \\quad \\text{jacfwd}: O(n)" },
            { label: "Deterministic Key Splitting", tex: "(k_1, k_2) = \\text{split}(k_0), \\qquad k_1 \\perp k_2 \\text{ with zero global RNG mutation}" },
          ],
          legend: [
            "Choose jacrev when m ≪ n (scalar losses, classification); choose jacfwd when n ≪ m (sensitivity to few parameters).",
            "Reusing a PRNGKey without splitting generates identical noise across layers or batches.",
          ],
        },
        codeTitle: "functional_transforms_demo.up",
        codeLang: "up",
        runnable: true,
        liveKey: "func-transforms",
        code: `import { Tensor, jacfwd, jacrev, prngKey, toTensor, vmap, valueAndGrad } from up.ml

func main() {
    keys = prngKey(42).split(2)
    x = keys[0].normal([3])

    # Reverse-mode vs Forward-mode Jacobian parity check
    jr = jacrev((t: Tensor) => t.mul(t).sin(), x)
    jf = jacfwd((t: Tensor) => t.mul(t).sin(), x)
    maxDiff = jr.sub(jf).absVal().sum().item()

    # Pure valueAndGrad + batch vectorization via vmap
    vg = valueAndGrad((t: Tensor) => t.mul(t).sum(), x)
    bx = [[1.0, 2.0], [3.0, 4.0]].toTensor()
    vm = vmap((row: Tensor) => row.scale(2.0).addScalar(1.0), bx, inAxis = 0)

    print("jacDiff=" + formatFloat(maxDiff, 8), "val=" + formatFloat(vg.value.item(), 4))
    print("vmapRow0=" + formatFloat(vm.data[0], 2), "vmapRow1=" + formatFloat(vm.data[2], 2))
}`,
        table: {
          headers: ["Transform", "JAX Equivalent", "Primary Use Case"],
          rows: [
            ["grad / valueAndGrad", "jax.grad / jax.value_and_grad", "Pure optimization loops without mutating .grad fields"],
            ["jacrev / jacfwd", "jax.jacrev / jax.jacfwd", "Full Jacobian matrices, Gauss-Newton / Hessian-vector products"],
            ["vmap(fn, x, inAxis)", "jax.vmap", "Per-example gradients, batched ensembles, clean single-item code"],
            ["treeMap / treeFlatten", "jax.tree_util.tree_map", "Applying weight decay, clipping, or EMA uniformly over parameter trees"],
            ["prngKey(seed).split(n)", "jax.random.split", "Order-independent, thread-safe random sampling across workers"],
          ],
        },
        pitfalls: [
          "Reusing the same `PRNGKey` across steps: Always split `keys = key.split(2)` and carry `keys[1]` forward; reusing `keys[0]` repeats the exact same dropout mask or random initialization.",
          "Side effects inside `vmap`/`jit`: Mutating outer counters or I/O inside transformed closures executes once per trace or per slice unexpectedly. Keep transformed functions strictly pure.",
        ],
      },
    ],
  },

  {
    slug: "kernel-fusion",
    group: "Training, Transforms & Data",
    title: "Kernel Fusion & Lazy JIT",
    description: "Eliminate intermediate tensor allocations with Tensor.lazy() DAG capture, FMA / MatMul+Bias+Act epilogue fusion, residual+LayerNorm fusion, and shape-cached jit().",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/functional_and_fusion.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "functional-transforms", reason: "Combine pure functional transforms with cached jit() plans." },
      { slug: "upgraph-and-onnx", reason: "Persist fused computation graphs as compact .upgraph binaries." },
      { slug: "hardware-backends", reason: "Run fused epilogues on AVX2/NEON SIMD and GPU backends." },
    ],
    sections: [
      {
        id: "lazy-fusion-passes",
        heading: "Memory-Bound Bottlenecks & Automated Fusion Passes",
        body: "Modern CPUs and GPUs spend far more energy moving tensors between DRAM and registers than computing FLOPs. Executing `x.matmul(w).add(b).gelu()` eagerly writes 3 separate buffers to memory. `Tensor.lazy()` builds a deferred DAG and fuses compatible chains (`Mul+Add → FMA`, `MatMul+Bias+Act → FusedLinearBiasAct`, `Add+LayerNorm → FusedResidualLayerNorm`) into a single pass, while `jit(fn)` caches the compiled plan by input shape.",
        shapeFlow: ["Unfused: MatMul → [RAM] → Add → [RAM] → GELU → [RAM]", "Fused: FusedLinearBiasAct (1 kernel, 0 intermediate RAM writes)"],
        math: {
          title: "Arithmetic Intensity & Memory Traffic Reduction",
          formulas: [
            { label: "Operational Intensity (Roofline Model)", tex: "I = \\frac{\\text{FLOPs}}{\\text{Bytes Transferred}}, \\qquad \\text{Fused Traffic} = \\frac{1}{k}\\,\\text{Eager Traffic}" },
          ],
          legend: [
            "Fusing k elementwise or epilogue ops eliminates (k - 1) full tensor round-trips to DRAM, shifting workloads closer to peak compute.",
          ],
        },
        codeTitle: "lazy_kernel_fusion.up",
        codeLang: "up",
        runnable: true,
        liveKey: "upgraph-fuse",
        code: `import { Tensor, jit, ones, randn, zeros } from up.ml

func main() {
    x = randn([8, 16], 1, 0.3, false)
    w = randn([16, 16], 2, 0.2, false)
    b = zeros([16])
    res = randn([8, 16], 3, 0.2, false)
    gam = ones([16])
    bet = zeros([16])

    compiled = jit((t: Tensor) => t.lazy().linear(w, b).gelu().residualLayerNorm(res, gam, bet))
    _ = compiled.call(x)   # Trace & fuse plan once
    y = compiled.call(x)   # Cache hit reuses fused plan & scratch pool
    st = compiled.stats()
    print("fusedKernels=" + str(st.fusedKernels), "eliminated=" + str(st.eliminatedIntermediates), "cacheHits=" + str(compiled.cacheHits))
    print("y[0]=" + formatFloat(y.data[0], 4))
}`,
        demo: {
          light: "/demos/graph_fusion_light.webp",
          dark: "/demos/graph_fusion_dark.webp",
          alt: "Real up.ml graph operator fusion node reduction visualization",
          caption: "Operator fusion pass collapsing MatMul + Bias + GELU into FusedLinearBiasAct.",
        },
        liveDemo: {
          kind: "live-upgraph",
          title: "Live up.ml Graph Fusion & Parity Verifier",
          caption: "Runs real webDemoUpGraphRuntime + webDemoUpGraphHex from src/web_demos.up directly in your browser.",
        },
        pitfalls: [
          "Changing input shapes on every call to `jit()`: Each distinct shape triggers a fresh trace/plan compilation. Pad variable-length batches into fixed buckets (e.g., multiples of 16 or 64) to keep `cacheHits` near 100%.",
          "Data-dependent `if` branches inside `jit()`: Python/up scalar control flow is evaluated at trace time. Use branchless tensor ops (`whereTensor`, `maskedFill`) inside fused regions.",
        ],
      },
    ],
  },

  {
    slug: "concurrency-and-dataloaders",
    group: "Training, Transforms & Data",
    title: "Concurrency & DataLoaders",
    description: "Build non-blocking input pipelines with Dataset, IterableDataset, seeded BatchDataLoader, custom collateFn, DistributedSampler, and upflow multi-worker parallelism.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/functional_and_fusion.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "training-lifecycle", reason: "Connect BatchDataLoader batches directly to your epoch training loop." },
      { slug: "distributed-training", reason: "Partition shards cleanly across ranks with DistributedSampler." },
      { slug: "hardware-backends", reason: "Keep CPU/GPU compute saturated while workers prefetch next batches." },
    ],
    sections: [
      {
        id: "dataloader-pipeline",
        heading: "Dataset, IterableDataset, DistributedSampler & upflow Prefetch",
        body: "Data starvation is one of the most common hidden bottlenecks in deep learning. `up.ml` provides PyTorch-compatible `Dataset` (map-style random access) and `IterableDataset` (streaming logs/shards), wrapped by `BatchDataLoader` with deterministic per-epoch shuffling, `dropLast`, custom `collateFn`, `DistributedSampler`, and `MlFlowPool` multi-worker execution backed by `upflow`.",
        shapeFlow: ["Dataset (N items)", "Seeded Shuffle / DistributedSampler", "Prefetch Workers (upflow)", "collateFn → Batch [B, D]", "Model.forward()"],
        codeTitle: "dataloader_upflow.up",
        codeLang: "up",
        runnable: true,
        liveKey: "dataloader-flow",
        code: `import { randn, datasetFromTensors, BatchDataLoader, DistributedSampler, MlFlowPool } from up.ml

func main() {
    xAll = randn([32, 8], 1, 0.5, false)
    yAll = randn([32, 2], 2, 0.5, false)
    ds = datasetFromTensors(xAll, yAll)

    # Deterministic seeded shuffle, batch_size=8, drop_last=false, prefetch workers=1
    loader = BatchDataLoader(ds, 8, true, false, 1, 42)
    loader.prepareEpoch()
    b0 = loader.nextBatch()

    # Multi-rank shard partitioning (rank 0 of 4)
    sampler = DistributedSampler(32, 4, 0, true, false, 42)
    sampler.setEpoch(0)
    rank0Indices = sampler.indices()

    # Parallel matrix multiply across upflow worker pool
    pool = MlFlowPool(2)
    prod = pool.parallelMatmul(randn([8, 16], 3, 0.4, false), randn([16, 8], 4, 0.4, false))

    print("numBatches=" + str(loader.numBatches()), "batch0X=" + str(b0.features.shape[0]) + "x" + str(b0.features.shape[1]))
    print("rank0ShardLen=" + str(len(rank0Indices)), "parMatmulNumel=" + str(prod.numel()))
}`,
        table: {
          headers: ["Component", "PyTorch Equivalent", "When to Use"],
          rows: [
            ["Dataset / datasetFromTensors", "torch.utils.data.TensorDataset", "In-memory or random-access indexed datasets"],
            ["IterableDataset", "torch.utils.data.IterableDataset", "Streaming web datasets, huge sharded JSONL/Parquet corpora"],
            ["BatchDataLoader", "torch.utils.data.DataLoader", "Shuffled mini-batches with drop_last, custom collate, prefetch"],
            ["DistributedSampler", "DistributedSampler", "Guaranteeing disjoint shards per rank across DDP/FSDP workers"],
            ["MlFlowPool", "ThreadPoolExecutor / intra-op threads", "Parallel matmul, batched attention, and concurrent RL rollouts"],
          ],
        },
        pitfalls: [
          "Forgetting `sampler.indicesForEpoch(epoch)` / `loader.prepareEpoch()` at the start of each epoch: Without advancing the epoch seed, every epoch sees the exact same sample ordering, hurting SGD generalization.",
          "BatchNorm crash on a trailing 1-sample batch: If `N % batchSize == 1` and your model uses `BatchNorm`, set `dropLast = true` so variance is never computed over a single item.",
        ],
      },
    ],
  },

  {
    slug: "reinforcement-learning",
    group: "Training, Transforms & Data",
    title: "Reinforcement Learning",
    description: "Tabular Q-Learning & SARSA, Double DQN with Prioritized Experience Replay, GAE + Clipped PPO, continuous TD3 & SAC, and critic-free GRPO.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/reinforcement_learning.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "llm-alignment", reason: "Apply GRPO and PPO to LLM reasoning and preference reward models." },
      { slug: "concurrency-and-dataloaders", reason: "Speed up environment rollouts with parallelRolloutEpisodes." },
      { slug: "hpo", reason: "Tune discount γ, GAE λ, entropy bonus, and clip ε systematically." },
    ],
    sections: [
      {
        id: "rl-algorithms",
        heading: "DQN, GAE + PPO, Continuous TD3/SAC & GRPO",
        body: "up.ml ships built-in environments (`GridWorldEnv`, `CartPoleEnv`, `ContinuousPendulumEnv`, `MultiArmedBanditEnv`) alongside full value-based, actor-critic, continuous-control, and group-relative policy optimization agents.",
        shapeFlow: ["Env State s_t", "Policy π_θ(a|s)", "Step → (s_{t+1}, r_t, done)", "Replay Buffer / GAE Advantage Â_t", "Clipped PPO / DQN / TD3 Update"],
        math: {
          title: "Double DQN, Generalized Advantage Estimation (GAE) & Clipped PPO / GRPO",
          formulas: [
            { label: "Double DQN Target (Decoupled Action Selection)", tex: "y_t = r_t + \\gamma (1 - d_t)\\, Q_{\\theta^-}\\!\\left(s_{t+1},\\; \\arg\\max_{a'} Q_\\theta(s_{t+1}, a')\\right)" },
            { label: "GAE(γ, λ) Advantage", tex: "\\hat{A}_t = \\sum_{l=0}^{T-t-1} (\\gamma \\lambda)^l \\delta_{t+l}, \\qquad \\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t)" },
            { label: "Clipped PPO Surrogate & GRPO Group Advantage", tex: "L^{\\text{CLIP}} = \\mathbb{E}\\!\\left[\\min\\!\\big(r_t(\\theta)\\hat{A}_t,\\; \\text{clip}(r_t(\\theta), 1-\\epsilon, 1+\\epsilon)\\hat{A}_t\\big)\\right], \\quad \\hat{A}_i^{\\text{GRPO}} = \\frac{R_i - \\mu_G}{\\sigma_G + \\epsilon}" },
          ],
          legend: [
            "Double DQN prevents upward Q-value overestimation bias caused by max over noisy critic estimates.",
            "GRPO removes the value critic network entirely by normalizing rewards across G sampled completions per prompt.",
          ],
        },
        codeTitle: "rl_gae_td3.up",
        codeLang: "up",
        runnable: true,
        liveKey: "rl-grid",
        code: `import { AutogradEngine, deviceCpu, CartPoleEnv, Td3Agent, computeGae, grpoGroupAdvantages } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 7)
    env = CartPoleEnv()
    agent = Td3Agent(eng, 4, 16, 2.0, 0.005, 2)
    obs = env.reset()
    act = agent.selectAction(obs)

    # GAE advantages over a 3-step trajectory
    adv = computeGae([1.0, 1.0, 0.0], [0.5, 0.6, 0.4, 0.0], [0.0, 0.0, 1.0], 0.99, 0.95)
    # Critic-free GRPO normalized group advantages
    grpoAdv = grpoGroupAdvantages([0.2, 0.8, 0.9, 0.1])

    print("td3Action=" + formatFloat(act, 4), "gae0=" + formatFloat(adv[0], 4))
    print("grpoAdv0=" + formatFloat(grpoAdv[0], 3), "grpoAdv2=" + formatFloat(grpoAdv[2], 3))
}`,
        demo: {
          light: "/examples/04_lora_and_rl/lora_rl_light.svg",
          dark: "/examples/04_lora_and_rl/lora_rl_dark.svg",
          alt: "Real up.ml RL episode reward and LoRA convergence plots",
          caption: "Real RL policy convergence generated by examples/04_lora_and_rl.",
        },
        liveDemo: {
          kind: "live-rl",
          title: "Live up.ml GridWorld (Q-Learning/SARSA) & Control (DQN/PPO/SAC) Runner",
          caption: "Trains and evaluates real up.ml RL agents live in your browser via webDemoRlGridWorld and webDemoRlControlLive.",
        },
        pitfalls: [
          "Too large PPO clip ratio `ε` or too many epochs per rollout: Causes policy collapse where `r_t(θ)` diverges far from 1.0. Keep `ε ∈ [0.1, 0.2]` and normalize advantages to zero mean / unit std.",
          "Missing target network soft-updates (`tau`) in DQN/TD3/SAC: Updating Q-targets from the live network creates a chasing feedback loop that diverges rapidly.",
        ],
      },
    ],
  },

  {
    slug: "hpo",
    group: "Training, Transforms & Data",
    title: "Hyperparameter Optimization (HPO)",
    description: "Automated hyperparameter search using Grid/Random samplers, Tree-structured Parzen Estimators (TPE), Gaussian Process Expected Improvement, and Hyperband / MedianPruner.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/hpo.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "training-lifecycle", reason: "Report intermediate validation losses to prune unpromising trials early." },
      { slug: "experiment-tracking", reason: "Record every HPO trial config and best metric in ExperimentTracker." },
      { slug: "optimizers-and-schedulers", reason: "Search log-uniform learning rates and weight decays effectively." },
    ],
    sections: [
      {
        id: "tpe-gp-pruning",
        heading: "TPE Bayesian Search, Gaussian Process EI & Early Trial Pruning",
        body: "Grid search scales exponentially with hyperparameter count and wastes budget on unimportant dimensions. `TpeSampler` models good (`l(x)`) vs bad (`g(x)`) configurations via Parzen density ratios, while `MedianPruner` and `Hyperband` terminate underperforming runs mid-training.",
        math: {
          title: "TPE Acquisition Ratio & Gaussian Process Expected Improvement",
          formulas: [
            { label: "TPE Expected Improvement Proxy", tex: "\\text{EI}_{y^*}(x) \\propto \\left(\\gamma + \\frac{g(x)}{l(x)}(1 - \\gamma)\\right)^{-1} \\implies x_{\\text{next}} = \\arg\\max_x \\frac{l(x)}{g(x)}" },
            { label: "GP Lower Confidence Bound (Minimization)", tex: "\\alpha_{\\text{LCB}}(x) = \\mu(x) - \\kappa\\,\\sigma(x)" },
          ],
          legend: [
            "l(x) is the kernel density over top-γ trials (e.g. best 25%); g(x) is the density over the remaining trials.",
            "Always sample learning rates and weight decays on a log scale (addLogFloat) rather than linear scale.",
          ],
        },
        codeTitle: "hpo_tpe_study.up",
        codeLang: "up",
        runnable: true,
        liveKey: "hpo-tpe",
        code: `import { SearchSpace, HpoStudy, TpeSampler, MedianPruner } from up.ml

func main() {
    space = SearchSpace()
    space.addLogFloat("lr", 1e-4, 1e-1, 4)
    space.addInt("hidden", 16, 128, 4)
    space.addCategorical("act", ["relu", "gelu", "silu"])

    study = HpoStudy("mlp-sweep", space, true)
    sampler = TpeSampler(space, 42)
    pruner = MedianPruner(2, 1)

    for i in range(8) {
        trial = sampler.suggest(study)
        lr = trial.getFloat("lr")
        # Synthetic convex bowl around lr = 0.01
        err = (lr - 0.01) * (lr - 0.01) * 100.0 + 0.05 * float(i % 3)
        _ = pruner.shouldPrune(1, err)
        _ = study.record(trial, err, "completed")
    }

    best = study.bestTrial()
    print("trials=" + str(len(study.trials)), "bestLr=" + formatFloat(best.config.getFloat("lr"), 5), "bestScore=" + formatFloat(best.score, 5))
}`,
        demo: {
          light: "/examples/11_hpo_tuning/hpo_convergence_light.svg",
          dark: "/examples/11_hpo_tuning/hpo_convergence_dark.svg",
          alt: "Real up.ml HPO TPE convergence vs random search chart",
          caption: "TPE Bayesian optimization converging faster than random baselines (examples/11_hpo_tuning).",
        },
        table: {
          headers: ["Sampler / Pruner", "Optuna Equivalent", "Best Budget"],
          rows: [
            ["RandomSampler", "RandomSampler", "High-dimensional exploration / quick sanity check"],
            ["TpeSampler", "TPESampler", "Mixed continuous + integer + categorical spaces (20–500 trials)"],
            ["GpSampler", "GPSampler / BoTorch", "Expensive low-dimensional continuous spaces (< 50 trials)"],
            ["MedianPruner / Hyperband", "MedianPruner / HyperbandPruner", "Killing diverging runs after epoch 2–5 to save 3×–5× compute"],
          ],
        },
        pitfalls: [
          "Sampling learning rates linearly (`addFloat(1e-5, 1e-1)`): 90% of samples land in `[0.01, 0.1]` and almost none explore `[1e-5, 1e-3]`. Always use `addLogFloat` for LRs and regularization scales.",
          "Pruning before warmup completes: Set `MedianPruner` warmup steps above your LR warmup period so slow-starting cosine schedules are not prematurely killed.",
        ],
      },
    ],
  },
];
