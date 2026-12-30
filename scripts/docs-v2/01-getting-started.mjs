// Group 1: Getting Started (3 single-concept chapters)
export const GROUP_1_CHAPTERS = [
  {
    slug: "installation",
    group: "Getting Started",
    title: "Installation",
    description: "Install up.ml with upkg, configure native SIMD/BLAS acceleration, and verify your toolchain in under a minute.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/GUIDE.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "getting-started", reason: "Build and run your first end-to-end autograd training program." },
      { slug: "hardware-backends", reason: "Configure AVX2/NEON SIMD, CUDA cuBLAS, Apple Metal/MPS, and Web ES2022 targets." },
      { slug: "pytorch-migration", reason: "Coming from PyTorch or JAX? Map your mental model and APIs side-by-side." },
    ],
    sections: [
      {
        id: "install-upkg",
        heading: "Install with upkg",
        body: "up.ml is distributed as a native up package with zero Python runtime dependencies. Installing via upkg resolves transitive math bindings and prepares optional native SIMD/GPU kernels automatically.",
        steps: [
          { title: "Verify your up toolchain", text: "Ensure `up >= 0.5.16` is installed so LLVM O3 vectorization, trailing-block scopes, and `uptrans` ES2022 compilation are available." },
          { title: "Add up.ml to your workspace", text: "Run `upkg add up.ml` inside your project directory to pin the latest release in `upkg.toml` and `upkg.lock`." },
          { title: "Optional: compile native SIMD/GPU kernels", text: "Run `scripts/build-native.sh` (Linux/macOS) or enable auto-detected AVX2, Apple Accelerate AMX, or CUDA cuBLAS acceleration." },
        ],
        codeTitle: "terminal",
        codeLang: "bash",
        code: `up --version
upkg add up.ml`,
        output: `up 0.5.16
+ up.ml@0.1.0 (resolved in 180ms)
Updated upkg.toml and upkg.lock`,
      },
      {
        id: "upkg-manifest",
        heading: "Declare in upkg.toml",
        body: "For reproducible CI and multi-machine builds, pin `up.ml` alongside optional `up.num` (zero-copy N-D array interop) and `up.plot` (headless SVG/PNG training curves) in `upkg.toml`.",
        codeTitle: "upkg.toml",
        codeLang: "toml",
        code: `[package]
name = "my-ml-app"
version = "0.1.0"

[dependencies]
up.ml = "0.1.0"`,
        output: `# Manifest validated by upkg check: 1 direct dependency (up.ml 0.1.0)`,
      },
      {
        id: "verify-setup",
        heading: "Verify Runtime & Active Backend",
        body: "Run a quick probe program to confirm the package version, auto-detected compute device, active SIMD/GPU kernel backend, and forward-pass tensor execution.",
        codeTitle: "verify_install.up",
        codeLang: "up",
        runnable: true,
        liveKey: "verify-install",
        code: `import { upMlVersion, deviceAuto, deviceActiveBackend, mlNativeIsAvailable, randn, Linear } from up.ml

func main() {
    dev = deviceAuto()
    fc = Linear(4, 2, true, 42)
    x = randn([2, 4], 7, 0.5, false)
    y = fc.forward(x)
    print("up.ml:", upMlVersion(), "device:", dev.deviceId())
    print("backend:", deviceActiveBackend(), "nativeSimd:", mlNativeIsAvailable())
    print("forward shape:", y.shape[0], "x", y.shape[1], "y[0]:", formatFloat(y.data[0], 4))
}`,
        pitfalls: [
          "Running without `-O3`: `up run` uses fast debug compilation (`-O0`) for rapid iteration. For benchmarks or real training workloads, always compile with `up build -O3`.",
          "Pure-up fallback testing: Set `UP_ML_NO_NATIVE=1` in CI to verify deterministic parity between the native C/SIMD kernel and the pure-up implementation.",
          "Browser / Web builds: `uptrans` compiles `.up` models directly to ES2022 where `deviceAuto()` returns `web:0` with identical numerical semantics.",
        ],
      },
      {
        id: "ecosystem-comparison",
        heading: "Toolchain Comparison (up.ml vs PyTorch vs Burn/Candle)",
        body: "Unlike Python-hosted frameworks that require a virtualenv, wheel ABI matching, and C++ extension builds, up.ml compiles directly into a single native binary or ES2022 browser bundle.",
        table: {
          headers: ["Dimension", "up.ml", "PyTorch (Python)", "Candle / Burn (Rust)"],
          rows: [
            ["Runtime footprint", "Single LLVM binary (~3 MB) or ES2022 JS", "Python + libtorch (>800 MB)", "Single Rust binary (~8–20 MB)"],
            ["Browser execution", "First-class via uptrans ES2022 (same .up code)", "Requires ONNX/WASM export step", "WASM target with separate glue"],
            ["Memory model", "Deterministic scope cleanup + 0-byte strict check", "Python GC + C++ refcount cycles", "Borrow checker / Arc"],
            ["Best fit", "End-to-end native ML, edge serving, isomorphic web", "Large research ecosystem & HuggingFace scripts", "Systems-heavy Rust inference servers"],
          ],
        },
      },
    ],
  },

  {
    slug: "getting-started",
    group: "Getting Started",
    title: "Quick Start",
    description: "Train your first neural network from scratch in 25 lines of up.ml, understand the tensor-to-serving pipeline, and run an interactive MLP right in the docs.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/GUIDE.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "tensors-and-broadcasting", reason: "Master N-D tensor creation, views, slicing, and broadcasting rules." },
      { slug: "autograd-engine", reason: "Learn how reverse-mode VJP tapes, clearTape(), and noGradScope work." },
      { slug: "core-layers", reason: "Build deeper models with Sequential, Conv2d, LayerNorm, and Dropout." },
      { slug: "pytorch-migration", reason: "Quick reference for developers migrating existing PyTorch training loops." },
    ],
    sections: [
      {
        id: "architecture-overview",
        heading: "End-to-End Architecture",
        body: "up.ml layers high-level PyTorch-style modules, LLM decoders, and edge serving engines cleanly over a unified N-D dynamic autograd core and multi-backend hardware dispatcher.",
        shapeFlow: ["Raw Data / Dataset", "Tensor [B, D]", "Module.forward()", "Loss Scalar []", "backward() → AdamW.step()", ".upgraph / ONNX / Edge"],
        demo: {
          light: "/diagrams/ml_architecture_light.svg",
          dark: "/diagrams/ml_architecture_dark.svg",
          alt: "up.ml layered architecture from hardware backends through autograd, neural modules, LLMs, and edge serving",
          caption: "Layered architecture of up.ml: one unified codebase targeting LLVM-O3 CPU/GPU binaries and uptrans ES2022 web runtimes.",
        },
      },
      {
        id: "first-program",
        heading: "Your First Complete Training Loop (XOR MLP)",
        body: "The classic XOR classification task cannot be solved by a single linear layer because its decision boundary is non-linear. Below, we train a 2-layer MLP (`2 → 8 → 1`) with `tanh` activation, `MSE` loss, and `AdamW` in ~25 lines.",
        math: {
          title: "Two-Layer MLP Forward & MSE Objective",
          formulas: [
            { label: "Forward Pass", tex: "\\hat{y} = \\tanh(X W_1 + b_1)\\, W_2 + b_2" },
            { label: "Mean Squared Error", tex: "\\mathcal{L}(\\theta) = \\frac{1}{N} \\sum_{i=1}^{N} (\\hat{y}_i - y_i)^2" },
          ],
          legend: [
            "X ∈ ℝ^{4×2} holds the four XOR input corners (±1, ±1).",
            "W₁ ∈ ℝ^{2×8} projects inputs into an 8-D non-linear hidden space.",
            "AdamW updates all 4 parameter tensors while decaying weights independently of adaptive moments.",
          ],
        },
        steps: [
          { title: "Instantiate layers and optimizer", text: "Create two `Linear` modules with deterministic seeds and pass their combined `parameters()` into `AdamW`." },
          { title: "Zero gradients before each step", text: "Call `opt.zeroGrad()` so gradients from the previous iteration do not accumulate unintentionally." },
          { title: "Forward → Loss → Backward → Step", text: "Compute predictions, call `loss.backward()` to populate `.grad` on every leaf parameter, and invoke `opt.step()`." },
          { title: "Evaluate inside noGradScope", text: "Disable autograd tape construction during inference so evaluation runs in O(1) memory." },
        ],
        codeTitle: "quickstart_xor.up",
        codeLang: "up",
        runnable: true,
        liveKey: "mlp-xor",
        actionLabel: "Open Playground",
        code: `import { Linear, AdamW, toTensor, noGradScope } from up.ml

func main() {
    x = [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]].toTensor()
    y = [[0.0], [1.0], [1.0], [0.0]].toTensor()

    fc1 = Linear(2, 8, true, 42)
    fc2 = Linear(8, 1, true, 43)
    params = [fc1.weight, fc1.bias, fc2.weight, fc2.bias]
    opt = AdamW(params, 0.08, 0.9, 0.999, 1e-8, 0.0)

    initLoss = 0.0
    finalLoss = 0.0
    for epoch in range(120) {
        opt.zeroGrad()
        h = fc1.forward(x).tanh()
        pred = fc2.forward(h)
        diff = pred.sub(y)
        loss = diff.mul(diff).mean()
        if epoch == 0 { initLoss = loss.item() }
        finalLoss = loss.item()
        loss.backward()
        opt.step()
    }

    noGradScope { _ =>
        out = fc2.forward(fc1.forward(x).tanh())
        print("initLoss=" + formatFloat(initLoss, 4), "finalLoss=" + formatFloat(finalLoss, 5))
        print("preds:", formatFloat(out.data[0], 3), formatFloat(out.data[1], 3), formatFloat(out.data[2], 3), formatFloat(out.data[3], 3))
    }
}`,
        pitfalls: [
          "Forgetting `opt.zeroGrad()`: Gradients accumulate into `.grad` by design (to support gradient accumulation). Skipping `zeroGrad()` causes rapid oscillation or NaN divergence.",
          "Using ReLU with unlucky seeds on tiny 4-sample XOR: With only 8 hidden units, dead ReLU neurons can stall convergence; `tanh` or `gelu` provides smooth gradients across negative quadrants.",
        ],
      },
      {
        id: "interactive-mlp-live",
        heading: "Interactive Live Demo: Decision Boundary Training",
        body: "Click directly on the canvas to add solid (class 1) or ring (class 0) points, switch between XOR, concentric Circles, and Clusters, and watch a live 2-layer MLP adapt its non-linear decision boundary in real time.",
        liveDemo: {
          kind: "mlp-train",
          title: "Interactive 2D MLP Decision Boundary Trainer",
          caption: "Click the 2D plane to place new labeled samples and watch backpropagation reshape the decision contour.",
        },
        demo: {
          light: "/examples/01_autograd_mlp/loss_curve_light.svg",
          dark: "/examples/01_autograd_mlp/loss_curve_dark.svg",
          alt: "Real up.ml autograd MLP training loss curve generated by examples/01_autograd_mlp",
          caption: "Training loss curve generated by compiling and running examples/01_autograd_mlp at LLVM -O3 with up.plot.",
        },
      },
    ],
  },

  {
    slug: "pytorch-migration",
    group: "Getting Started",
    title: "PyTorch Migration Guide",
    description: "Translate existing PyTorch and JAX codebases to up.ml with an exact API mapping table, scoping idioms, and subtle numerical/lifecycle differences.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/GUIDE.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "tensors-and-broadcasting", reason: "Inspect up.ml tensor creation, shape views, and broadcasting semantics." },
      { slug: "autograd-engine", reason: "Compare dynamic Tensor.backward() vs explicit AutogradEngine tapes." },
      { slug: "functional-transforms", reason: "JAX users: explore grad, vmap, jit, PyTree, and stateless PRNGKey." },
      { slug: "upgraph-and-onnx", reason: "Import existing PyTorch models directly via ONNX OpSet 18." },
    ],
    sections: [
      {
        id: "api-mapping",
        heading: "PyTorch / JAX to up.ml Side-by-Side Mapping",
        body: "up.ml intentionally mirrors PyTorch's eager `Module` ergonomics alongside JAX's pure functional transforms (`grad`, `vmap`, `jit`), so most training scripts translate almost line-for-line.",
        table: {
          headers: ["Concept", "PyTorch (Python)", "JAX / Flax", "up.ml"],
          rows: [
            ["Create tensor", "torch.randn(2, 4, requires_grad=True)", "jax.random.normal(key, (2, 4))", "randn([2, 4], seed = 42, scale = 1.0, requiresGrad = true)"],
            ["No-grad context", "with torch.no_grad():", "jax.lax.stop_gradient(x)", "noGradScope { _ => ... }"],
            ["Mixed precision", "with torch.amp.autocast('cuda', bf16):", "jnp.bfloat16 casts", "autocastScope(\"bf16\") { _ => ... } + AmpGradScaler"],
            ["Linear / Norm", "nn.Linear(16, 8), nn.RMSNorm(8)", "nn.Dense(8), nn.RMSNorm()", "Linear(16, 8), RMSNorm(8)"],
            ["Inference shortcut", "model.eval(); with torch.inference_mode():", "model.apply(params, x, train=False)", "model.infer(x) (folds BatchNorm + O(1) scope)"],
            ["Optimizer + Clip", "AdamW + clip_grad_norm_(params, 1.0)", "optax.chain(clip_by_global_norm, adamw)", "AdamW(...) + clipGradNorm(params, 1.0)"],
            ["Functional grad/vmap", "torch.func.grad / torch.vmap", "jax.grad / jax.vmap", "grad / valueAndGrad / vmap / jacrev / jacfwd"],
            ["Serialization", "torch.save / safetensors", "orbax.checkpoint", "CheckpointManager / saveSafetensorsF32 / encodeUpGraph"],
          ],
        },
      },
      {
        id: "two-autograd-styles",
        heading: "Choosing Between Fluent Tensor Autograd and Explicit AutogradEngine",
        body: "Unlike PyTorch (which only exposes a global implicit graph), up.ml gives you two interoperable styles: fluent PyTorch-like `Tensor` operations (`nn_modules`, `optim_v2`) for ergonomic model authoring, and explicit `AutogradEngine` (`nn`, `optim`) when you want manual tape clearing and zero global state in multi-threaded servers.",
        steps: [
          { title: "Default choice: Fluent Tensor + Module API", text: "Use `randn`, `Linear`, `Conv2d`, `Sequential`, `CrossEntropyLoss`, and `AdamW` for 95% of training scripts — identical ergonomics to PyTorch." },
          { title: "Isolated multi-tenant serving: AutogradEngine", text: "Instantiate one `AutogradEngine(deviceCpu(), seed)` per request or worker thread and call `eng.clearTape()` or `eng.inference { ... }` for deterministic zero-leak isolation." },
          { title: "Pure scientific / HPO code: Functional Transforms", text: "Use `valueAndGrad`, `vmap`, and `prngKey(seed).split(n)` when you need higher-order Jacobians or side-effect-free batched differentiation." },
        ],
        codeTitle: "pytorch_style_train.up",
        codeLang: "up",
        runnable: true,
        liveKey: "seq-infer",
        code: `import { Sequential, Linear, LayerNorm, Dropout, AdamW, CrossEntropyLoss, randn, clipGradNorm } from up.ml

func main() {
    model = Sequential()
    _ = model.add(Linear(8, 16, true, 1).asModule())
        .add(LayerNorm(16).asModule())
        .add(Dropout(0.1, 2).asModule())
        .add(Linear(16, 3, true, 3).asModule())

    opt = AdamW(model.parameters(), 1e-2, 0.9, 0.999, 1e-8, 0.01)
    criterion = CrossEntropyLoss(0.05)
    x = randn([4, 8], 42, 0.6, false)
    targets = [0, 1, 2, 1]

    model.train()
    opt.zeroGrad()
    loss = criterion.forward(model.forward(x), targets)
    loss.backward()
    gnorm = clipGradNorm(model.parameters(), 1.0)
    opt.step()

    # Deterministic eval with folded BatchNorm & zero tape allocation:
    logits = model.infer(x)
    print("trainLoss=" + formatFloat(loss.item(), 4), "gradNorm=" + formatFloat(gnorm, 4), "inferOut0=" + formatFloat(logits.data[0], 4))
}`,
        pitfalls: [
          "Weight layout convention: In `up.ml` `Linear(inFeatures, outFeatures)`, `weight` has shape `[inFeatures, outFeatures]` (so forward computes `x.matmul(weight) + bias`), whereas PyTorch stores `[outFeatures, inFeatures]` and transposes on every forward pass. Transpose 2D linear weights when manually importing raw NumPy/PyTorch tensors (the built-in ONNX and Safetensors loaders handle this automatically).",
          "In-place mutation inside autograd: Always treat tensors as immutable functional values (`y = x.add(b)`) inside a forward pass so saved backward activations are never overwritten.",
          "Explicit seeds: `randn([B, D], seed)` takes an explicit seed instead of relying on hidden global RNG state, guaranteeing bitwise reproducibility across Linux, macOS, Windows, and Web.",
        ],
      },
    ],
  },
];
