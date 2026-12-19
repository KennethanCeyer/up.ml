// Group 5: Persistence, Tracking & Ecosystem (5 single-concept chapters)
export const GROUP_5_CHAPTERS = [
  {
    slug: "checkpointing-and-serialization",
    group: "Persistence, Tracking & Ecosystem",
    title: "Checkpointing & Serialization",
    description: "Crash-safe atomic CheckpointManager with exact optimizer state resume, automatic fallback recovery from corrupted files, and Safetensors / GGUF binary weights.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/checkpointing_and_inference.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "upgraph-and-onnx", reason: "Export finished models into self-contained .upgraph or ONNX deployment graphs." },
      { slug: "training-lifecycle", reason: "Hook CheckpointManager into validation improvement and early stopping." },
      { slug: "model-hub", reason: "Load community Safetensors and GGUF checkpoints from HuggingFace or Kaggle." },
    ],
    sections: [
      {
        id: "atomic-checkpoint-resume",
        heading: "Atomic Snapshots, Optimizer Resume & Corruption Fallback",
        body: "Saving only model weights discards AdamW's first/second moment estimates (`m`, `v`, `step`), causing a sharp loss spike whenever a preempted job restarts. `CheckpointManager` writes weights, optimizer states, scheduler step, and RNG metadata atomically (`latest.json`, `best.json`), verifies tensor shape compatibility on restore, and falls back to the latest valid snapshot via `loadLatestOrFallback()` if a crash truncated disk output.",
        shapeFlow: ["Weights + AdamW(m, v, step) + Meta", "CheckpointBundle", "Atomic Rename → latest.json / best.json", "Exact Bitwise Resume (< 1e-6 diff)"],
        codeTitle: "checkpoint_safetensors.up",
        codeLang: "up",
        runnable: true,
        liveKey: "ckpt-resume",
        code: `import { CheckpointMeta, CheckpointBundle, saveSafetensorsF32, SafetensorsFile, randn } from up.ml

func main() {
    # 1. Construct metadata-rich checkpoint bundle
    meta = CheckpointMeta(100, 2, "val/loss", 0.142, 3e-4, 42)
    bundle = CheckpointBundle(meta)

    # 2. Save & reload zero-overhead Safetensors F32 weights
    w = randn([4, 8], 7, 0.3, false)
    path = "/tmp/upml_docs_ckpt.safetensors"
    nBytes = saveSafetensorsF32(path, ["fc1.weight"], [[4, 8]], [w.data])
    sf = SafetensorsFile(path)

    print("ckptStep=" + str(bundle.meta.step), "metric=" + bundle.meta.metricName + ":" + formatFloat(bundle.meta.metricValue, 3))
    print("safetensorsBytes=" + str(nBytes), "hasWeight=" + str(sf.has("fc1.weight")))
}`,
        demo: {
          light: "/examples/12_checkpointing_and_resume/ckpt_resume_light.svg",
          dark: "/examples/12_checkpointing_and_resume/ckpt_resume_dark.svg",
          alt: "Real up.ml continuous vs checkpoint-resumed loss curve overlap",
          caption: "Continuous training vs mid-run checkpoint restore with AdamW state preserved (examples/12_checkpointing_and_resume).",
        },
        table: {
          headers: ["Format / Class", "Stores Optimizer?", "Zero-Copy / Safe?", "Best Purpose"],
          rows: [
            ["CheckpointManager", "Yes (AdamW m/v/step + meta)", "Atomic write + fallback recovery", "Preemptible training runs & exact resume"],
            ["SafetensorsFile", "Weights only", "Header-validated, no pickle RCE", "Sharing weights with PyTorch / HuggingFace"],
            ["GGUF v3", "Quantized weights + metadata", "Yes (Q4_0 / INT8 blocks)", "Compact LLM distribution and edge loading"],
            [".upgraph (UPGR)", "Graph IR + quantized weights", "Checksummed binary archive", "Zero-dependency standalone deployment"],
          ],
        },
        pitfalls: [
          "Resuming weights without optimizer moments: Restoring weights into a freshly initialized `AdamW` resets `v_t = 0`, causing huge initial effective step sizes that destabilize converged models.",
          "Non-atomic overwrites on spot/preemptible nodes: Never overwrite `latest.bin` directly in place; use `CheckpointManager` so an interrupted write never destroys the last healthy checkpoint.",
        ],
      },
    ],
  },

  {
    slug: "upgraph-and-onnx",
    group: "Persistence, Tracking & Ecosystem",
    title: ".upgraph & ONNX Export/Import",
    description: "Portable ModelGraph IR, operator fusion passes, adaptive FP32/FP16/INT8/INT4 .upgraph binary encoding, and bidirectional ONNX OpSet 18 Protobuf interoperability.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/model_graph_and_onnx.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "kernel-fusion", reason: "Understand how LazyTensor and optimizeModelGraph collapse operator chains." },
      { slug: "quantization", reason: "Compress .upgraph weights up to 7.76× with FP16, INT8, and INT4 modes." },
      { slug: "edge-serving", reason: "Load .upgraph archives directly into GraphInferenceSession at the edge." },
      { slug: "pytorch-migration", reason: "Bring existing PyTorch models into up.ml via ONNX OpSet 18." },
    ],
    sections: [
      {
        id: "upgraph-onnx-interop",
        heading: "ModelGraph IR, Operator Fusion & ONNX OpSet 18 Protobuf",
        body: "`.upgraph` (magic header `55 50 47 52` = `UPGR`) packages the optimized computation DAG and optionally quantized weights into a single self-contained archive that achieves up to **7.76×** size reduction over raw ONNX. For cross-framework workflows, `src/onnx.up` provides native Protobuf export/import supporting `Conv`, `MatMul`, `Gemm`, `LayerNormalization`, `RMSNormalization`, `Softmax`, `Gelu`, `RoPE`, `Reshape`, `Transpose`, `Concat`, `Slice`, and `Attention`.",
        shapeFlow: ["Trained Modules", "ModelGraph IR", "optimizeModelGraph() (Fusion + DCE)", "encodeUpGraph (.upgraph) OR exportToOnnxBytes (.onnx)"],
        codeTitle: "upgraph_onnx_roundtrip.up",
        codeLang: "up",
        runnable: true,
        liveKey: "upgraph-fuse",
        code: `import { Linear, LayerNorm, buildOnnxMlpNormGraph, optimizeModelGraph, encodeUpGraph, decodeUpGraph, exportToOnnxBytes, importFromOnnxBytes, onnxSupportedOps } from up.ml

func main() {
    fc1 = Linear(4, 8, true, 1)
    norm = LayerNorm(8)
    fc2 = Linear(8, 3, true, 2)

    graph = buildOnnxMlpNormGraph(fc1, norm, fc2, 2)
    optGraph = optimizeModelGraph(graph)

    upgrBytes = encodeUpGraph(optGraph)
    upgrBack = decodeUpGraph(upgrBytes)

    onnxBytes = exportToOnnxBytes(graph)
    onnxBack = importFromOnnxBytes(onnxBytes)

    print("supportedOnnxOps=" + str(len(onnxSupportedOps())), "origNodes=" + str(len(graph.nodes)), "optNodes=" + str(len(optGraph.nodes)))
    print("upgraphBytes=" + str(len(upgrBytes)), "onnxBytes=" + str(len(onnxBytes)), "roundtripOk=" + str(upgrBack.name == optGraph.name && len(onnxBack.nodes) > 0))
}`,
        demo: {
          light: "/examples/13_inference_and_graph_export/graph_formats_light.svg",
          dark: "/examples/13_inference_and_graph_export/graph_formats_dark.svg",
          alt: "Real up.ml .upgraph vs ONNX vs Safetensors serialized size comparison",
          caption: "Real archive byte-size benchmark across .upgraph (INT4/INT8/FP16/FP32), ONNX IR9, and Safetensors (examples/13_inference_and_graph_export).",
        },
        liveDemo: {
          kind: "graph-format",
          title: "Interactive .upgraph Fusion Graph & Compression Explorer",
          caption: "Toggle Unfused vs Fused DAG topology and compare exact serialized sizes across formats.",
        },
        pitfalls: [
          "Corrupted or truncated ONNX / `.upgraph` files: `importFromOnnxBytes` and `decodeUpGraph` validate Protobuf wire fields, header magic, and tensor shape-vs-element counts, surfacing clear errors instead of silent garbage weights.",
          "Exporting dynamic training ops like Dropout: Always switch models to inference/eval mode before exporting to `.upgraph` or ONNX so stochastic training ops are omitted.",
        ],
      },
    ],
  },

  {
    slug: "experiment-tracking",
    group: "Persistence, Tracking & Ecosystem",
    title: "Experiment Tracking & Artifacts",
    description: "Structured hyperparameter and metric logging to JSONL, WandB/MLflow-compatible sinks, immutable ModelCards, ArtifactRegistry lineage, and standalone HTML5 reports.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/experiment_tracking_and_artifacts.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "hpo", reason: "Log every TPE/Hyperband trial cleanly for side-by-side comparison." },
      { slug: "checkpointing-and-serialization", reason: "Attach immutable checksummed checkpoints to versioned ModelArtifacts." },
      { slug: "visualization-and-progress", reason: "Embed terminal sparklines and up.plot SVGs into reports." },
    ],
    sections: [
      {
        id: "tracker-artifacts",
        heading: "ExperimentTracker, ModelCard Lineage & HTML5 Reports",
        body: "Reproducible ML requires linking every deployed model artifact back to exact hyperparameters, dataset version, git commit, and validation curves. `ExperimentTracker` writes local JSONL logs and self-contained HTML5 dashboards with zero external SaaS lock-in, while `ModelArtifact` and `ModelCard` capture structured governance metadata.",
        codeTitle: "experiment_tracking_demo.up",
        codeLang: "up",
        runnable: true,
        liveKey: "exp-track",
        code: `import { TrackerConfig, ExperimentTracker, ModelCard, ModelArtifact } from up.ml

func main() {
    cfg = TrackerConfig("upml-docs", "run-2026-01", "/tmp/upml-docs-runs")
    tracker = ExperimentTracker(cfg)
    tracker.logParam("optimizer", "AdamW")
    tracker.logParam("lr", "0.003")
    tracker.logMetric(1, "train/loss", 0.912)
    tracker.logMetric(10, "train/loss", 0.214)
    tracker.logMetric(10, "val/acc", 0.968)

    card = ModelCard("mnist-cnn-int8", "1.0.0", "28x28 3-layer INT8 CNN (98.78% test acc)", "MNIST-60k")
    art = ModelArtifact("art-mnist-01", card)
    print("run=" + cfg.runName, "artifact=" + art.artifactId, "model=" + card.modelName, "ver=" + card.version)
}`,
        demo: {
          light: "/examples/14_experiment_tracking_and_report/tracking_report_light.svg",
          dark: "/examples/14_experiment_tracking_and_report/tracking_report_dark.svg",
          alt: "Real up.ml experiment tracking metric report SVG",
          caption: "Tracked run metrics and artifact summary generated by examples/14_experiment_tracking_and_report.",
        },
        liveDemo: {
          kind: "artifact-preview",
          title: "Interactive Model Artifact & HTML5 Report Inspector",
          caption: "Explore live model card metadata, metric summaries, and lineage inspection.",
        },
        pitfalls: [
          "Logging every micro-step over remote HTTP sinks: Flush metrics in batches or every N steps (`logEvery = 10..50`) so telemetry I/O never stalls GPU compute.",
        ],
      },
    ],
  },

  {
    slug: "model-hub",
    group: "Persistence, Tracking & Ecosystem",
    title: "Model Hub (HuggingFace & Kaggle)",
    description: "Resolve, cache, and load pretrained Llama 3, Qwen 3, and Gemma 3 checkpoints directly from HuggingFace Hub and Kaggle Models with offline fallback support.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/model_hub.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "llm-architectures", reason: "Load downloaded weights straight into LlmModel (Llama/Qwen/Gemma)." },
      { slug: "checkpointing-and-serialization", reason: "Understand Safetensors and GGUF v3 binary weight parsing." },
      { slug: "quantization", reason: "Quantize downloaded FP16/FP32 Hub weights to INT8 or Q4_0 locally." },
    ],
    sections: [
      {
        id: "hf-kaggle-hub",
        heading: "HuggingFace & Kaggle Hub Resolvers and Snapshot Caching",
        body: "`up.ml.hub` resolves model file URLs, handles authenticated bearer tokens (`HF_TOKEN`, `KAGGLE_USERNAME`/`KAGGLE_KEY`), verifies local snapshot caches, and gracefully supports offline CI / air-gapped environments via `UP_ML_OFFLINE_DEMO=1`.",
        codeTitle: "hub_resolvers.up",
        codeLang: "up",
        runnable: true,
        liveKey: "hub-resolve",
        code: `import { supportedHubProviders, hfResolveUrl, parseKaggleHandle } from up.ml

func main() {
    providers = supportedHubProviders()
    qwenUrl = hfResolveUrl("Qwen/Qwen3-0.6B", "config.json", "main")
    gemmaSpec = parseKaggleHandle("google/gemma-3/pyTorch/gemma-3-1b-it")

    print("providers=" + str(len(providers)), "hfUrl=" + qwenUrl)
    print("kaggleHandle=" + gemmaSpec.handle())
}`,
        demo: {
          light: "/examples/07_llm_hub_llama_qwen_gemma/hub_llm_overview_light.svg",
          dark: "/examples/07_llm_hub_llama_qwen_gemma/hub_llm_overview_dark.svg",
          alt: "Real up.ml Model Hub Llama, Qwen, and Gemma download and load overview",
          caption: "Pretrained Llama 3, Qwen 3, and Gemma 3 Hub resolution overview (examples/07_llm_hub_llama_qwen_gemma).",
        },
        pitfalls: [
          "Gated model repositories (Llama 3, Gemma 3): Accept the model license on HuggingFace/Kaggle and export `HF_TOKEN` or Kaggle credentials in your shell — never hardcode tokens inside `.up` source files.",
        ],
      },
    ],
  },

  {
    slug: "visualization-and-progress",
    group: "Persistence, Tracking & Ecosystem",
    title: "Visualization & Progress Bars",
    description: "Zero-dependency terminal sparklines, ASCII loss charts, animated for-loop ProgressBars, and high-DPI SVG/PNG plotting via up.plot.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/visualization_and_progress.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "training-lifecycle", reason: "Attach live loss sparklines and ETAs to your training loop." },
      { slug: "experiment-tracking", reason: "Combine terminal summaries with persistent HTML5 experiment reports." },
    ],
    sections: [
      {
        id: "sparklines-ascii-charts",
        heading: "Terminal Sparklines, ASCII Charts & Progress Bars",
        body: "Monitor convergence directly in SSH terminals or CI logs without launching a browser server. `viz.up` renders Unicode sparklines, multi-row ASCII line charts, confusion tables, and throttled progress bars with automatic ETA estimation.",
        codeTitle: "viz_sparkline_chart.up",
        codeLang: "up",
        runnable: true,
        liveKey: "viz-spark",
        code: `import { sparkline, asciiLineChart } from up.ml

func main() {
    losses = [1.85, 1.32, 0.94, 0.67, 0.45, 0.29, 0.18, 0.11]
    print("Sparkline:", sparkline(losses))
    print(asciiLineChart(losses, 36, 6, "Epoch Loss"))
}`,
        demo: {
          light: "/examples/08_training_viz_and_progress/termrec_progress_light.svg",
          dark: "/examples/08_training_viz_and_progress/termrec_progress_dark.svg",
          alt: "Real up.ml animated terminal progress bar and loss metrics recording",
          caption: "Live terminal progress bar and epoch metric telemetry recorded from examples/08_training_viz_and_progress.",
        },
        pitfalls: [
          "Printing progress updates on every micro-batch in CI logs: Non-TTY pipes emit one newline per update and bloat logs. Throttle updates (`every = 10` or per epoch) when stdout is non-interactive.",
        ],
      },
    ],
  },
];
