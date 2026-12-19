// Group 3: Neural Networks & Architectures (6 single-concept chapters)
export const GROUP_3_CHAPTERS = [
  {
    slug: "core-layers",
    group: "Neural Networks & Architectures",
    title: "Core Layers (Linear, Conv, Norm, Dropout)",
    description: "Composable Module and Sequential pipelines: Linear, Conv1d/Conv2d/ConvTranspose2d, BatchNorm, LayerNorm, RMSNorm, GroupNorm, Dropout, and folded infer().",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/training_and_finetuning.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "attention-and-transformers", reason: "Compose Linear, RMSNorm, and FlashAttention into Transformer blocks." },
      { slug: "training-lifecycle", reason: "Toggle train() vs eval() vs folded infer() cleanly across epochs." },
      { slug: "parameter-initialization", reason: "Understand variance-preserving defaults inside Linear and Conv2d." },
      { slug: "upgraph-and-onnx", reason: "Export Sequential and Conv2d layers directly to .upgraph and ONNX." },
    ],
    sections: [
      {
        id: "conv-norm-sequential",
        heading: "Linear, Convolution, Normalization & Folded Sequential Inference",
        body: "Every neural layer implements `Module`, allowing clean composition inside `Sequential`. Calling `model.infer(x)` automatically disables Dropout, switches BatchNorm to running statistics, folds `Linear + BatchNorm1d` mathematically when possible, and executes inside an O(1) zero-tape inference scope.",
        shapeFlow: ["Image [B, C_in, H, W]", "Conv2d(k=3, p=1) → [B, C_out, H, W]", "MaxPool2d(2) → [B, C_out, H/2, W/2]", "AdaptiveAvgPool2d(1,1) → [B, C_out, 1, 1]", "Linear → Logits [B, K]"],
        math: {
          title: "2D Convolution Output Dimension & Normalization Families",
          formulas: [
            { label: "Conv2d Output Spatial Size", tex: "H_{\\text{out}} = \\left\\lfloor \\frac{H_{\\text{in}} + 2p - k}{s} \\right\\rfloor + 1" },
            { label: "LayerNorm vs RMSNorm", tex: "\\text{LN}(x) = \\gamma \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} + \\beta, \\qquad \\text{RMSNorm}(x) = \\gamma \\frac{x}{\\sqrt{\\frac{1}{d}\\sum_i x_i^2 + \\epsilon}}" },
          ],
          legend: [
            "p = padding, k = kernel size, s = stride; choosing p = (k - 1)/2 with s = 1 preserves H and W.",
            "RMSNorm omits mean centering and bias β, saving ~15% bandwidth in LLMs with equivalent stability.",
          ],
        },
        codeTitle: "core_layers_cnn_seq.up",
        codeLang: "up",
        runnable: true,
        liveKey: "seq-infer",
        code: `import { Conv2d, Conv1d, ConvTranspose2d, MaxPool2d, AdaptiveAvgPool2d, Sequential, Linear, LayerNorm, GroupNorm, Dropout, randn, mlFormatShape } from up.ml

func main() {
    # 1. Vision CNN block (Conv2d -> MaxPool2d -> AdaptiveAvgPool2d)
    conv = Conv2d(1, 8, 3, 1, 1, true, 42)
    gn = GroupNorm(4, 8, 1e-5)
    pool = MaxPool2d(2, 2)
    gap = AdaptiveAvgPool2d(1, 1)
    img = randn([2, 1, 16, 16], 7, 0.5, true)
    feat = gap.forward(pool.forward(gn.forward(conv.forward(img)).relu()))

    # 2. 1D sequence conv & 2D transposed upsampling
    c1d = Conv1d(8, 16, 3, 1, 1, true, 5).forward(randn([2, 8, 12], 3, 0.4, false))
    up2d = ConvTranspose2d(8, 4, 4, 2, 1, true, 9).forward(randn([1, 8, 6, 6], 4, 0.4, false))

    # 3. Composable Sequential with deterministic infer()
    head = Sequential()
    _ = head.add(Linear(8, 16, true, 1).asModule())
        .add(LayerNorm(16).asModule())
        .add(Dropout(0.2, 2).asModule())
        .add(Linear(16, 4, true, 3).asModule())
    logits = head.infer(randn([2, 8], 11, 0.5, false))

    print("cnnFeat=" + mlFormatShape(feat.shape), "c1d=" + mlFormatShape(c1d.shape), "up2d=" + mlFormatShape(up2d.shape))
    print("headLogits=" + mlFormatShape(logits.shape), "logit0=" + formatFloat(logits.data[0], 4))
}`,
        table: {
          headers: ["Norm Layer", "Normalization Axes", "Batch-Size Dependent?", "Best Use Case"],
          rows: [
            ["BatchNorm1d / 2d", "Batch + Spatial (per channel)", "Yes (unstable at B < 8)", "CNNs with moderate/large batches; folds into Conv/Linear at infer()"],
            ["GroupNorm(G, C)", "Channel groups + Spatial (per sample)", "No", "Small-batch vision, detection, diffusion U-Nets"],
            ["LayerNorm(D)", "Feature dim D (per token)", "No", "Encoders, BERT, ViT, MLP blocks"],
            ["RMSNorm(D)", "RMS over feature dim D (no mean)", "No", "Llama 3, Qwen 3, Gemma 3 modern LLMs"],
          ],
        },
        pitfalls: [
          "Leaving Dropout / BatchNorm in `train()` mode during evaluation: Stochastic dropout masks inject random noise into validation accuracy and make predictions non-deterministic. Always use `model.infer(x)` or `model.eval()` + `noGradScope`.",
          "GroupNorm divisibility: `numChannels` must be evenly divisible by `numGroups` (e.g., 8 channels with 4 groups); otherwise `GroupNorm` raises a descriptive shape error.",
        ],
      },
      {
        id: "interactive-conv-and-seq",
        heading: "Interactive Live Demos: Conv2d Feature Maps & Train vs Folded Infer",
        body: "Test real 2D convolution filters (Sobel, Laplacian, Gaussian, Sharpen, Emboss) on synthetic scenes or your own uploaded image, and inspect real `up.ml` `Sequential` `train()` vs deterministic `infer()` behavior live below.",
        demo: {
          light: "/demos/conv2d_features_light.webp",
          dark: "/demos/conv2d_features_dark.webp",
          alt: "Real up.ml Conv2d feature map extraction visualization",
          caption: "Real Conv2d kernel feature maps computed by up.ml (examples/02_cnn_and_rnn).",
        },
        liveDemo: {
          kind: "image-conv",
          title: "Interactive 2D Convolution & ReLU Feature Map Inspector",
          caption: "Switch kernels, toggle ReLU activation, or upload any local image to inspect spatial filtering live.",
        },
      },
      {
        id: "live-seq-infer-widget",
        heading: "Live Sequential Train vs Folded Infer Parity",
        body: "Vary the Dropout probability and resample stochastic training masks to verify that `train()` fluctuates while folded `infer()` stays 100% deterministic.",
        liveDemo: {
          kind: "live-sequential",
          title: "Live up.ml Sequential(Linear -> BatchNorm1d -> Dropout -> Linear)",
          caption: "Executes webDemoSequentialInferLive from src/web_demos.up directly in your browser.",
        },
      },
    ],
  },

  {
    slug: "attention-and-transformers",
    group: "Neural Networks & Architectures",
    title: "Attention & Transformer Blocks",
    description: "Scaled Dot-Product Attention, O(N) tiled FlashAttention-2 with causal/sliding-window/GQA support, RoPE, SwiGLU, and full Transformer encoder/decoder blocks.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/llm_architectures.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "llm-architectures", reason: "Assemble Attention, RoPE, and SwiGLU into Llama 3, Qwen 3, and Gemma 3." },
      { slug: "peft-lora-qlora", reason: "Adapt Q/K/V/O attention projections cheaply using LoRA, DoRA, and QLoRA." },
      { slug: "mixed-precision-amp", reason: "Combine FlashAttention with BF16 AMP and gradient checkpointing." },
    ],
    sections: [
      {
        id: "flash-sdpa-rope",
        heading: "FlashAttention-2 Online Softmax, RoPE & GQA",
        body: "Standard attention materializes the full `[B, H, T, T]` score matrix (`O(T²)` memory). `flashSdpa` tiles queries and keys into blocks using online LogSumExp rescaling (`O(T)` activation memory), supports Grouped-Query Attention (`H_q % H_kv == 0`), causal masking, sliding windows, and recomputes attention weights during backward for exact gradients.",
        shapeFlow: ["X [B, T, D]", "Q [B, H_q, T, d_h] + K,V [B, H_kv, T, d_h]", "RoPE(Q, K)", "flashSdpa → [B, H_q, T, d_h]", "OutProj → [B, T, D]"],
        math: {
          title: "Scaled Dot-Product Attention, Online Softmax & Rotary Position Embedding",
          formulas: [
            { label: "Scaled Dot-Product Attention (with Causal Mask M)", tex: "\\text{Attn}(Q, K, V) = \\text{softmax}\\!\\left(\\frac{Q K^{\\top}}{\\sqrt{d_h}} + M\\right) V" },
            { label: "Rotary Position Embedding (RoPE, Pairwise 2D Rotation)", tex: "\\text{RoPE}(x_{2k}, x_{2k+1}, m) = \\begin{pmatrix} \\cos(m\\theta_k) & -\\sin(m\\theta_k) \\\\ \\sin(m\\theta_k) & \\cos(m\\theta_k) \\end{pmatrix} \\begin{pmatrix} x_{2k} \\\\ x_{2k+1} \\end{pmatrix}, \\quad \\theta_k = \\text{base}^{-2k/d_h}" },
            { label: "SwiGLU Feed-Forward Network", tex: "\\text{SwiGLU}(x) = \\left(\\text{SiLU}(x W_{\\text{gate}}) \\odot (x W_{\\text{up}})\\right) W_{\\text{down}}" },
          ],
          legend: [
            "GQA shares each KV head across H_q / H_kv query heads, shrinking KV-cache memory by 4×–8× with minimal perplexity loss.",
            "RoPE encodes relative token distance (m - n) directly inside the dot product q_mᵀ k_n without additive positional tables.",
          ],
        },
        codeTitle: "flash_attention_transformer.up",
        codeLang: "up",
        runnable: true,
        liveKey: "attn-flash",
        code: `import { randn, flashSdpa, MultiheadAttention, TransformerEncoderLayer, mlFormatShape } from up.ml

func main() {
    # 1. Tiled FlashAttention-2 with GQA (4 Q heads, 2 KV heads), causal mask, block size 4
    q = randn([1, 4, 8, 16], 1, 0.4, true)
    k = randn([1, 2, 8, 16], 2, 0.4, true)
    v = randn([1, 2, 8, 16], 3, 0.4, true)
    sdpaOut = flashSdpa(q, k, v, true, 4, 0)
    sdpaOut.sum().backward()

    # 2. Full MultiheadAttention & TransformerEncoderLayer
    mha = MultiheadAttention(32, 4, 0.0, true, 42)
    enc = TransformerEncoderLayer(32, 4, 64, 0.0, 42)
    x = randn([2, 8, 32], 11, 0.4, true)
    yMha = mha.forward(x)
    yEnc = enc.forward(x)

    print("flashSdpa=" + mlFormatShape(sdpaOut.shape), "dqGradLen=" + str(len(q.grad)))
    print("mha=" + mlFormatShape(yMha.shape), "enc=" + mlFormatShape(yEnc.shape), "enc0=" + formatFloat(yEnc.data[0], 4))
}`,
        pitfalls: [
          "Missing `1/√d_h` scaling: Without dividing logits by `√d_h`, dot-product variance grows linearly with head dimension `d_h`, pushing Softmax into near-one-hot saturation with vanishing gradients.",
          "GQA head divisibility: `flashSdpa` requires `H_q % H_kv == 0` (e.g., 32 Q heads / 8 KV heads). Passing non-divisible head counts triggers an immediate shape diagnostic.",
        ],
      },
      {
        id: "interactive-attention-live",
        heading: "Interactive Live Demo: Causal Attention Heatmap & Next-Token Logits",
        body: "Type any 2–6 word prompt and adjust temperature to run real `up.ml` `MultiheadAttention` + Qwen 3 `LlmModel` live in the browser and inspect the causal attention weights.",
        demo: {
          light: "/demos/llm_attention_light.webp",
          dark: "/demos/llm_attention_dark.webp",
          alt: "Real up.ml causal multi-head attention heatmap",
          caption: "Lower-triangular causal attention weights captured from up.ml Transformer inference.",
        },
        liveDemo: {
          kind: "attention-prompt",
          title: "Live up.ml Causal Attention & Next-Token Probability Explorer",
          caption: "Powered live by webDemoTransformerAttention and webDemoLlmGenerate (uptrans ES2022).",
        },
      },
    ],
  },

  {
    slug: "llm-architectures",
    group: "Neural Networks & Architectures",
    title: "LLM Architectures (Llama 3, Qwen 3, Gemma 3)",
    description: "Native decoder-only LLM architectures with Paged/Sliding-Window KV-Cache, QK-Norm, Logit Soft-Capping, GGUF/Safetensors weight loading, and nucleus sampling.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/llm_architectures.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "attention-and-transformers", reason: "Deep-dive into FlashAttention-2, RoPE, GQA, and SwiGLU blocks." },
      { slug: "model-hub", reason: "Download Llama, Qwen, and Gemma weights directly from HuggingFace or Kaggle." },
      { slug: "quantization", reason: "Shrink LLM weight footprints 4×–8× with INT8 and Q4_0 block quantization." },
      { slug: "edge-serving", reason: "Serve LLM completions with continuous batching and OpenAI JSON responses." },
    ],
    sections: [
      {
        id: "family-architecture-matrix",
        heading: "Llama 3 vs Qwen 3 vs Gemma 3 Architectural Matrix",
        body: "up.ml implements a unified `LlmModel` engine driven by declarative configs (`llamaConfig`, `qwen3Config`, `gemma3Config`) that switch architectural refinements cleanly without duplicating decoder code.",
        shapeFlow: ["Prompt IDs [T_p]", "Token Embed [T_p, D]", "N × DecoderLayer (Prefill → PagedKvCache)", "Decode 1 tok/step [1, D]", "LM Head → Top-K/Top-P Sample"],
        demo: {
          light: "/diagrams/lora_kvcache_light.svg",
          dark: "/diagrams/lora_kvcache_dark.svg",
          alt: "KV-Cache autoregressive decode and LoRA adapter dataflow diagram",
          caption: "Autoregressive prefill + O(1)-per-step KV-Cache decode pipeline with optional frozen-base LoRA adapters.",
        },
        table: {
          headers: ["Model Family", "Norm & FFN", "Positional / Windowing", "Distinctive Architectural Features"],
          rows: [
            ["Llama 3", "Pre-RMSNorm + SwiGLU", "RoPE (base 500k) + GQA", "Untied/tied LM head, high-theta long-context RoPE"],
            ["Qwen 3", "Pre-RMSNorm + SwiGLU", "RoPE (base 1M) + GQA", "Per-head QK-Norm stabilizes deep attention logits"],
            ["Gemma 3", "Unit-offset RMSNorm + GeGLU", "Dual-base RoPE + Interleaved SWA (5:1)", "Attention & final logit soft-capping: c·tanh(z/c)"],
          ],
        },
        codeTitle: "llm_decode_paged_kv.up",
        codeLang: "up",
        runnable: true,
        liveKey: "llm-qwen",
        actionLabel: "Open Playground",
        code: `import { llamaConfig, qwenConfig, gemmaConfig, LlmModel, llmGenerateGreedy, PagedKvCache, deviceCpu } from up.ml

func main() {
    llama = LlmModel(llamaConfig(64, 32, 64, 1, 4, 2), deviceCpu(), 42)
    qwen = LlmModel(qwenConfig(64, 32, 64, 1, 4, 2, true), deviceCpu(), 43)
    gemma = LlmModel(gemmaConfig(64, 32, 64, 1, 4, 2), deviceCpu(), 44)

    outL = llmGenerateGreedy(llama, [1, 5, 9], 4)
    outQ = llmGenerateGreedy(qwen, [1, 5, 9], 4)
    outG = llmGenerateGreedy(gemma, [1, 5, 9], 4)

    # Paged KV-Cache with sliding window eviction (blockSize=4, window=8)
    cache = PagedKvCache(2, 16, 4, 16, 8)
    for t in range(10) {
        cache.appendToken(0, listFill(32, 0.1 * float(t + 1)), listFill(32, 0.05 * float(t + 1)))
    }
    print("llamaLen=" + str(len(outL)), "qwenLen=" + str(len(outQ)), "gemmaLen=" + str(len(outG)))
    print("pagedKvActiveTokens=" + str(cache.seqLen(0)), "freeBlocks=" + str(cache.freeBlockCount()))
}`,
        pitfalls: [
          "Re-feeding the full prompt on every decode token without KV-Cache: Turns generation from O(T) into O(T²) per token. Always reuse `PagedKvCache` or `llmGenerateGreedy`/`llmGenerateSampled`.",
          "Temperature = 0 division: Setting `temperature = 0.0` in stochastic sampling divides logits by zero unless greedy decoding is selected. Use `llmGenerateGreedy` for deterministic argmax decoding.",
        ],
      },
      {
        id: "live-llm-decoder",
        heading: "Interactive Live Demo: Llama 3 / Qwen 3 / Gemma 3 KV-Cache Decoder",
        body: "Switch between real Llama 3, Qwen 3, and Gemma 3 architectures, tweak sampling temperature and top-K, and run live KV-Cache autoregressive token generation right inside your browser.",
        demo: {
          light: "/examples/03_llm_architectures/llm_decode_light.svg",
          dark: "/examples/03_llm_architectures/llm_decode_dark.svg",
          alt: "Real up.ml Llama, Qwen, and Gemma decode latency comparison",
          caption: "Compiled LLVM -O3 decode throughput across Llama 3, Qwen 3, and Gemma 3 (examples/03_llm_architectures).",
        },
        liveDemo: {
          kind: "live-llm",
          title: "Live up.ml Multi-Family LLM KV-Cache Decoder",
          caption: "Executes webDemoLlmGenerate from src/web_demos.up directly in your browser.",
        },
      },
    ],
  },

  {
    slug: "classical-ml",
    group: "Neural Networks & Architectures",
    title: "Classical ML",
    description: "Fast, zero-dependency tabular ML algorithms: LinearRegression (Ridge), LogisticRegression, KMeans++, PCA dimensionality reduction, and KNN classifiers.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/training_and_finetuning.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "concurrency-and-dataloaders", reason: "Stream large tabular datasets cleanly with Dataset and BatchDataLoader." },
      { slug: "hpo", reason: "Tune regularization penalties, k neighbors, and cluster counts automatically." },
      { slug: "visualization-and-progress", reason: "Plot PCA embeddings and confusion matrices with up.plot." },
    ],
    sections: [
      {
        id: "tabular-models",
        heading: "Ridge Linear/Logistic Regression, KMeans & PCA",
        body: "Before reaching for deep neural networks on small or structured tabular datasets, classical models provide fast closed-form or convex baselines with interpretable parameters and sub-millisecond inference.",
        math: {
          title: "Ridge Regression & Principal Component Objective",
          formulas: [
            { label: "L2-Regularized Ridge Objective", tex: "\\min_{w, b} \\frac{1}{N} \\|X w + b - y\\|_2^2 + \\lambda \\|w\\|_2^2" },
            { label: "PCA Maximum-Variance Projection", tex: "Z = (X - \\bar{X}) V_k, \\qquad \\Sigma v_j = \\lambda_j v_j \\; (\\lambda_1 \\ge \\dots \\ge \\lambda_k)" },
          ],
          legend: [
            "λ > 0 shrinks correlated feature weights and prevents singular normal equations.",
            "Always standardize features (zero mean, unit variance) before KMeans, PCA, or KNN so large-scale columns do not dominate Euclidean distance.",
          ],
        },
        codeTitle: "classical_ml_suite.up",
        codeLang: "up",
        runnable: true,
        liveKey: "classical-linreg",
        code: `import { LinearRegression, LogisticRegression, KMeans, Pca, KnnClassifier } from up.ml

func main() {
    # 1. Ridge Linear Regression (y = 2x + 1)
    lr = LinearRegression(0.01, 0.0)
    lr.fit([[1.0], [2.0], [3.0], [4.0]], [3.0, 5.0, 7.0, 9.0], 0.05, 250)
    pred5 = lr.predict([[5.0]])[0]

    # 2. Binary Logistic Regression
    clf = LogisticRegression(0.01)
    clf.fit([[-2.0, -1.5], [-1.2, -1.8], [1.5, 1.8], [2.2, 1.4]], [0, 0, 1, 1], 0.2, 120)
    prob = clf.predictProba([[1.8, 1.5]])[0]

    # 3. KMeans clustering & KNN classification
    km = KMeans(2)
    labels = km.fit([[-2.0, -2.0], [-1.8, -1.9], [2.0, 2.1], [2.2, 1.8]], 20)
    knn = KnnClassifier(3)
    knn.fit([[0.0, 0.0], [0.2, 0.1], [3.0, 3.0], [3.2, 2.9]], [0, 0, 1, 1])
    knnCls = knn.predict([[3.1, 3.0]])[0]

    # 4. 2-component PCA
    pca = Pca(2)
    pts = [[1.0, 2.0, 0.5], [2.0, 3.9, 1.1], [3.1, 6.0, 1.5], [4.0, 8.1, 2.0]]
    pca.fit(pts, 30)
    proj = pca.transform(pts)

    print("linPred(5)=" + formatFloat(pred5, 3), "logProb=" + formatFloat(prob, 3))
    print("kmeansLabels=" + str(labels[0]) + "," + str(labels[3]), "knnClass=" + str(knnCls), "pcaDim=" + str(len(proj[0])))
}`,
        demo: {
          light: "/examples/05_classical_ml/pca_clusters_light.svg",
          dark: "/examples/05_classical_ml/pca_clusters_dark.svg",
          alt: "Real up.ml PCA projection and KMeans cluster assignments",
          caption: "PCA 2D projection and KMeans cluster centroids rendered by examples/05_classical_ml.",
        },
        liveDemo: {
          kind: "live-classical",
          title: "Live up.ml Classical ML Runner (Ridge / KMeans)",
          caption: "Runs real webDemoLinearRegression and webDemoKMeans from src/web_demos.up directly in your browser.",
        },
        pitfalls: [
          "Unscaled features in KMeans / PCA / KNN: If feature 0 is income (`0..100,000`) and feature 1 is age (`0..100`), Euclidean distance ignores age completely. Normalize features first.",
          "Too small `k` in KNN (`k = 1`): Memorizes label noise and produces jagged decision boundaries; cross-validate odd `k` values (3, 5, 7) to avoid tie votes.",
        ],
      },
    ],
  },

  {
    slug: "peft-lora-qlora",
    group: "Neural Networks & Architectures",
    title: "PEFT (LoRA, DoRA, QLoRA)",
    description: "Parameter-efficient fine-tuning with frozen base weights: low-rank LoRA adapters, weight-decomposed DoRA, 4-bit quantized QLoRA, and zero-overhead merge.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/training_and_finetuning.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "llm-architectures", reason: "Attach LoRA adapters onto Llama, Qwen, and Gemma attention/MLP projections." },
      { slug: "llm-alignment", reason: "Combine LoRA with SFT, DPO, ORPO, or SimPO preference tuning." },
      { slug: "quantization", reason: "Understand the 4-bit block quantization powering QLoRA base weights." },
    ],
    sections: [
      {
        id: "lora-dora-qlora",
        heading: "LoRA, DoRA & QLoRA Mathematics and Memory Savings",
        body: "Instead of updating all `d × k` parameters of a pretrained weight matrix `W₀`, PEFT freezes `W₀` and trains tiny rank-`r` matrices `A ∈ ℝ^{d×r}` and `B ∈ ℝ^{r×k}` (`r ≪ min(d, k)`). Initializing `B = 0` ensures the adapted layer starts identical to the pretrained checkpoint, and after training `W_merged = W₀ + (α/r) A B` adds **zero latency** at inference.",
        shapeFlow: ["Frozen W₀ [d, k] (FP16/INT4)", "x [B, d] → A [d, r] → B [r, k]", "Scale × (α / r)", "y = x·W₀ + (α/r)·x·A·B"],
        math: {
          title: "LoRA & Weight-Decomposed DoRA Formulations",
          formulas: [
            { label: "LoRA Low-Rank Update", tex: "W' = W_0 + \\frac{\\alpha}{r}\\, A B, \\qquad A \\sim \\mathcal{N}(0, \\sigma^2),\\; B = 0" },
            { label: "DoRA Magnitude-Direction Decomposition", tex: "W' = m \\odot \\frac{W_0 + \\frac{\\alpha}{r} A B}{\\left\\|W_0 + \\frac{\\alpha}{r} A B\\right\\|_{c}}" },
          ],
          legend: [
            "Only A and B (and magnitude vector m in DoRA) require gradients and AdamW states, cutting optimizer memory by 95–99%.",
            "QLoRA stores W₀ in 4-bit NormalFloat/INT4 blocks and dequantizes on the fly during matmul.",
          ],
        },
        codeTitle: "peft_lora_dora_qlora.up",
        codeLang: "up",
        runnable: true,
        liveKey: "peft-lora",
        code: `import { AutogradEngine, deviceCpu, LoRALinear, DoRALinear, QLoRALinear, AdamWOptimizer } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    baseW = eng.randnTensor([16, 16], 0.15, false)
    x = eng.randnTensor([2, 16], 0.5, false)
    target = eng.makeTensor([2, 16], listFill(32, 0.25), false)

    lora = LoRALinear(eng, baseW, 4, 8.0)
    dora = DoRALinear(eng, baseW, 4, 8.0)
    qlora = QLoRALinear(eng, baseW.data, 16, 16, 4, 8.0, 8)

    opt = AdamWOptimizer(lora.trainableParams(), 0.05, 0.9, 0.999, 1e-8, 0.0)
    initLoss = 0.0
    finalLoss = 0.0
    for step in range(15) {
        eng.clearTape()
        opt.zeroGrad()
        out = lora.forward(eng, x)
        loss = eng.mseLoss(out, target)
        if step == 0 { initLoss = loss.item() }
        finalLoss = loss.item()
        eng.backward(loss)
        opt.step()
    }
    print("loraInit=" + formatFloat(initLoss, 4), "loraFinal=" + formatFloat(finalLoss, 4))
    print("doraOut0=" + formatFloat(dora.forward(eng, x).data[0], 4), "qloraOut0=" + formatFloat(qlora.forward(eng, x).data[0], 4))
}`,
        table: {
          headers: ["Adapter Method", "Base Weight Storage", "Trainable Params", "When to Choose"],
          rows: [
            ["LoRA", "FP16 / BF16 / FP32", "A, B (rank r)", "Default choice: fastest training, clean lossless merge into W₀"],
            ["DoRA", "FP16 / BF16 / FP32", "A, B + column scale m", "Higher accuracy at low rank (r = 4..8) when fine-tuning instruction models"],
            ["QLoRA", "4-bit quantized blocks", "A, B (FP16/FP32)", "Fine-tuning 7B–70B models on a single consumer GPU or workstation"],
          ],
        },
        liveDemo: {
          kind: "live-peft",
          title: "Live up.ml LoRA vs DoRA vs QLoRA Adaptation Runner",
          caption: "Runs real multi-step AdamW adaptation on all three PEFT adapters via webDemoPeftAdaptersLive.",
        },
        pitfalls: [
          "Forgetting to freeze base weights: Verify `baseW.requiresGrad == false` so AdamW only allocates `m` and `v` buffers for the low-rank adapter parameters.",
          "Learning rate too low for LoRA: Because `A` and `B` start near zero, LoRA typically needs a 5×–10× higher learning rate (`1e-4` to `3e-4`) than full-parameter fine-tuning (`1e-5`).",
        ],
      },
    ],
  },

  {
    slug: "llm-alignment",
    group: "Neural Networks & Architectures",
    title: "LLM Alignment (SFT, DPO, ORPO, SimPO)",
    description: "Align language models to human preferences using supervised fine-tuning, Direct Preference Optimization (DPO), Odds-Ratio Preference Optimization (ORPO), and reference-free SimPO.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/training_and_finetuning.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "peft-lora-qlora", reason: "Run preference alignment cheaply on LoRA adapters instead of full weights." },
      { slug: "reinforcement-learning", reason: "Compare offline preference losses (DPO/SimPO) against online PPO and GRPO." },
      { slug: "loss-functions", reason: "Review standard CrossEntropy and KLDiv foundations." },
    ],
    sections: [
      {
        id: "preference-objectives",
        heading: "DPO, ORPO & SimPO Preference Objectives",
        body: "Preference alignment trains a policy `π_θ` to assign higher likelihood to chosen responses `y_w` than rejected responses `y_l` without unstable RLHF reward-model loops. `up.ml` provides scalar and differentiable objectives for standard/conservative DPO, single-stage ORPO, and reference-free length-normalized SimPO.",
        math: {
          title: "Direct Preference Optimization (DPO) & Reference-Free SimPO",
          formulas: [
            { label: "DPO Objective (with Reference Policy π_ref)", tex: "\\mathcal{L}_{\\text{DPO}} = -\\log \\sigma\\!\\left(\\beta \\left[\\log \\frac{\\pi_\\theta(y_w|x)}{\\pi_{\\text{ref}}(y_w|x)} - \\log \\frac{\\pi_\\theta(y_l|x)}{\\pi_{\\text{ref}}(y_l|x)}\\right]\\right)" },
            { label: "SimPO Objective (Length-Normalized, No Reference Model)", tex: "\\mathcal{L}_{\\text{SimPO}} = -\\log \\sigma\\!\\left(\\frac{\\beta}{|y_w|} \\log \\pi_\\theta(y_w|x) - \\frac{\\beta}{|y_l|} \\log \\pi_\\theta(y_l|x) - \\gamma\\right)" },
          ],
          legend: [
            "β controls KL divergence strength (typically 0.05–0.2 for DPO, 2.0–2.5 for SimPO).",
            "SimPO removes the frozen reference model from VRAM and divides log-probs by sequence length to eliminate verbosity bias.",
          ],
        },
        codeTitle: "alignment_objectives.up",
        codeLang: "up",
        runnable: true,
        liveKey: "llm-align",
        code: `import { dpoLossScalar, orpoLossScalar, simpoLossScalar, AutogradEngine, deviceCpu, RewardModelHead } from up.ml

func main() {
    # Policy vs reference sequence log-probabilities (chosen vs rejected)
    dpo = dpoLossScalar(-1.2, -3.4, -1.8, -2.6, 0.1)
    orpo = orpoLossScalar(0.85, -1.2, -3.4, 0.1)
    simpo = simpoLossScalar(-0.45, -1.15, 2.0, 0.5)

    eng = AutogradEngine(deviceCpu(), 42)
    rm = RewardModelHead(eng, 16)
    rChosen = rm.score(eng, eng.randnTensor([1, 16], 0.5, false)).item()
    rRejected = rm.score(eng, eng.randnTensor([1, 16], 0.5, false)).item()

    print("dpo=" + formatFloat(dpo, 4), "orpo=" + formatFloat(orpo, 4), "simpo=" + formatFloat(simpo, 4))
    print("rmChosen=" + formatFloat(rChosen, 4), "rmRejected=" + formatFloat(rRejected, 4))
}`,
        demo: {
          light: "/examples/09_rl_and_llm_alignment/alignment_rl_light.svg",
          dark: "/examples/09_rl_and_llm_alignment/alignment_rl_dark.svg",
          alt: "Real up.ml DPO, ORPO, SimPO, and GRPO alignment curves",
          caption: "Real alignment loss and reward margin trajectories produced by examples/09_rl_and_llm_alignment.",
        },
        table: {
          headers: ["Method", "Needs Ref Model?", "Stages", "Best Scenario"],
          rows: [
            ["SFT", "No", "1", "Teaching format, syntax, and domain knowledge before preference tuning"],
            ["DPO", "Yes (frozen copy)", "2 (SFT → DPO)", "Strong pairwise preference data with strict KL anchoring"],
            ["ORPO", "No", "1 (joint SFT+OR)", "Single-stage alignment on limited VRAM budgets"],
            ["SimPO", "No", "2 (SFT → SimPO)", "Eliminating length/verbosity bias without storing π_ref"],
          ],
        },
        pitfalls: [
          "Likelihood displacement in DPO: If β is too small or LR is too high, both chosen and rejected log-probabilities drop while their margin widens, degrading generation fluency. Monitor chosen log-prob alongside margin.",
          "Unmasked prompt tokens: Compute sequence log-probabilities exclusively over assistant response tokens (`y_w`, `y_l`), never over the shared user prompt `x`.",
        ],
      },
    ],
  },
];
