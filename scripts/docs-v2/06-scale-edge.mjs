// Group 6: Scale, Hardware & Edge Deployment (4 single-concept chapters)
export const GROUP_6_CHAPTERS = [
  {
    slug: "distributed-training",
    group: "Scale, Hardware & Edge Deployment",
    title: "Distributed Training (DDP / FSDP / TP / PP)",
    description: "Scale from multi-core workstations to multi-node clusters with Ring-AllReduce DDP, ZeRO-1/2/3 (FSDP), Megatron Tensor Parallel, 1F1B Pipeline Parallel, Ring Context Parallel, and MoE Expert Parallel.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/distributed_training.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "concurrency-and-dataloaders", reason: "Shard datasets cleanly across ranks using DistributedSampler." },
      { slug: "mixed-precision-amp", reason: "Combine BF16 AMP and gradCheckpoint with ZeRO-3 / FSDP." },
      { slug: "hardware-backends", reason: "Map ranks onto CUDA NCCL, Metal, TPU PJRT, or CPU rings." },
    ],
    sections: [
      {
        id: "parallelism-5d",
        heading: "5D Parallelism: DDP, ZeRO-3 (FSDP), Megatron TP & 1F1B PP",
        body: "Choosing the right parallelism strategy depends on whether your bottleneck is batch throughput (DDP), optimizer/parameter memory (ZeRO-1/2/3 FSDP), single-layer matrix width (Megatron TP), layer depth (1F1B PP), or long sequence context (Ring CP). `DeviceMesh` composes all 5 axes declaratively while `ProcessGroup` implements ring collectives (`allReduceMean`, `allGather`, `reduceScatter`).",
        shapeFlow: ["DeviceMesh(dp, tp, pp, cp, ep)", "Shard Dataset (DP)", "Split Weight Cols/Rows (TP)", "1F1B Micro-Batches (PP)", "Ring AllReduce / ReduceScatter"],
        math: {
          title: "ZeRO-3 Memory Scaling, Megatron TP Identity & Pipeline Bubble",
          formulas: [
            { label: "AdamW Mixed-Precision Bytes per Param (N_d DP Ranks)", tex: "\\text{DDP}:\\; 16\\,\\Psi, \\qquad \\text{ZeRO-3 (FSDP)}:\\; \\frac{16\\,\\Psi}{N_d}" },
            { label: "Megatron Column → Row Parallel Identity (1 AllReduce)", tex: "Y = \\text{AllReduce}\\!\\left(\\sum_{p=1}^{P} \\text{GeLU}(X A_p)\\, B_p\\right)" },
            { label: "1F1B Pipeline Bubble Fraction", tex: "\\text{Bubble} = \\frac{P - 1}{M + P - 1} \\xrightarrow{M \\gg P} 0" },
          ],
          legend: [
            "Ψ is total parameter count; standard FP16+AdamW needs 2B params + 2B grads + 12B FP32 master/m/v = 16 bytes/param.",
            "Splitting the first MLP linear column-wise (A_p) and second row-wise (B_p) eliminates intermediate synchronization.",
            "Increasing micro-batches M relative to pipeline stages P shrinks idle bubble overhead.",
          ],
        },
        codeTitle: "distributed_mesh_collectives.up",
        codeLang: "up",
        runnable: true,
        liveKey: "dist-ddp",
        code: `import { ProcessGroup, DeviceMesh } from up.ml

func main() {
    pg = ProcessGroup(4, "cpu")
    # 5D DeviceMesh: dp=2, tp=2, pp=1, cp=1, ep=1 (worldSize = 4)
    mesh = DeviceMesh(2, 2, 1, 1, 1)

    # Ring AllReduce mean across 4 simulated worker gradients
    rankGrads = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
    synced = pg.allReduceMean(rankGrads)

    print("worldSize=" + str(mesh.worldSize()), "dp=" + str(mesh.dpSize), "tp=" + str(mesh.tpSize))
    print("allReduceMean=" + formatFloat(synced[0][0], 2) + "," + formatFloat(synced[0][1], 2))
}`,
        demo: {
          light: "/examples/10_distributed_parallelism/parallel_memory_light.svg",
          dark: "/examples/10_distributed_parallelism/parallel_memory_dark.svg",
          alt: "Real up.ml DDP vs ZeRO-1/2/3 vs Megatron TP memory footprint comparison",
          caption: "Per-rank memory scaling across DDP, ZeRO-1/2/3 (FSDP), and Megatron TP (examples/10_distributed_parallelism).",
        },
        table: {
          headers: ["Strategy", "Shards What?", "Comm Volume", "When to Use"],
          rows: [
            ["DDP", "Data batches only", "2Ψ AllReduce / step", "Model fits comfortably on 1 device; fastest scaling"],
            ["ZeRO-2 / FSDP", "Optimizer + Gradients (+ Params in ZeRO-3)", "3Ψ (ZeRO-3) with overlap", "Model + AdamW exceeds single-GPU VRAM"],
            ["Megatron TP", "Attention heads & MLP hidden dim", "2 AllReduces per layer", "Within a fast NVLink/NVSwitch node (TP ≤ 8)"],
            ["1F1B Pipeline (PP)", "Transformer layers across nodes", "Small P2P activations", "Cross-node scaling over slower Ethernet/IB"],
          ],
        },
        pitfalls: [
          "Scaling learning rate without warmup when increasing global batch size: Raising `dp` from 1 to 8 multiplies effective batch size by 8×; apply linear or √N LR scaling with warmup steps to preserve convergence.",
          "Running Tensor Parallel across slow PCIe/Ethernet links: TP synchronizes twice per Transformer layer — keep TP intra-node and use DDP/PP across nodes.",
        ],
      },
    ],
  },

  {
    slug: "hardware-backends",
    group: "Scale, Hardware & Edge Deployment",
    title: "Hardware Backends (CPU / CUDA / Metal / Web)",
    description: "Automatic hardware probing, lexical withDevice placement scopes, AVX2/NEON native SIMD C-kernels, CUDA cuBLAS, Apple Silicon Metal/MPS, Vulkan/ROCm/TPU, and uptrans ES2022 Web.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/distributed_training.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "installation", reason: "Build and enable optional native SIMD / CUDA / Metal libraries." },
      { slug: "mixed-precision-amp", reason: "Match FP16/BF16 precision capabilities to your active device." },
      { slug: "edge-serving", reason: "Deploy identical .up models on native edge CPUs and browsers." },
    ],
    sections: [
      {
        id: "backend-probing-scopes",
        heading: "Auto-Detection, Lexical Device Scopes & Cross-Runtime Parity",
        body: "`deviceAuto()` selects the fastest available backend in priority order (`Web → CUDA → MPS/Metal → TPU → ROCm → XPU → Vulkan → CPU LLVM-O3`) and gracefully falls back to CPU SIMD or pure-up when no accelerator is present. Every single model family is CI-verified for numerical parity between Native SIMD (`1.63e-6` max diff), Pure-up (`5.00e-9`), and Browser ES2022.",
        shapeFlow: ["deviceAuto()", "DeviceContext.push(dev)", "withDevice(ctx, dev) { ... }", "Auto-restore Previous Device on close()"],
        codeTitle: "hardware_backends_probe.up",
        codeLang: "up",
        runnable: true,
        liveKey: "verify-install",
        code: `import { DeviceContext, deviceAuto, deviceCpu, deviceActiveBackend, listAvailableDevices, withDevice, mlNativeIsAvailable } from up.ml

func main() {
    autoDev = deviceAuto()
    avail = listAvailableDevices()

    ctx = DeviceContext()
    scope = withDevice(ctx, deviceCpu())
    scopedId = ctx.current.deviceId()
    scope.close()

    print("autoDevice=" + autoDev.deviceId(), "activeKernel=" + deviceActiveBackend(), "nativeSimd=" + str(mlNativeIsAvailable()))
    print("availableCount=" + str(len(avail)), "scopedDevice=" + scopedId, "supportsBf16=" + str(autoDev.supportsBf16))
}`,
        table: {
          headers: ["Backend", "Identifier", "Kernel Acceleration", "FP16 / BF16 / INT8"],
          rows: [
            ["CPU Native", "cpu", "LLVM -O3 + AVX2 / NEON C-kernel (native-simd)", "Yes / Yes / Yes"],
            ["NVIDIA CUDA", "cuda:0", "cuBLAS / CUDA shared library auto-probe", "Yes / Yes / Yes"],
            ["Apple Metal / MPS", "mps:0", "Metal Performance Shaders + Accelerate AMX", "Yes / Yes / Yes"],
            ["Cloud TPU", "tpu:0", "PJRT / XLA runtime probe", "Yes / Yes / Yes"],
            ["AMD ROCm / Vulkan / XPU", "rocm:0 / vulkan:0 / xpu:0", "hipBLAS / Vulkan Compute / LevelZero probe", "Yes / Varies / Yes"],
            ["Web Browser", "web:0", "uptrans ES2022 (isomorphic browser inference)", "Yes / No / Yes"],
          ],
        },
        pitfalls: [
          "Forgetting `scope.close()` on manual `DeviceScope`: Always close lexical device scopes (or use `withDeviceScope { ... }`) so nested helper functions do not leave the context pointing at an unexpected device.",
          "Host-to-device thrashing inside inner loops: Keep entire training batches and parameters resident on the target device rather than moving scalar metrics back to CPU on every op.",
        ],
      },
    ],
  },

  {
    slug: "quantization",
    group: "Scale, Hardware & Edge Deployment",
    title: "Quantization (INT8 / INT4 / Q4_0)",
    description: "Post-training quantization with INT8 per-tensor & per-channel, 4-bit Q4_0 block packing (group size 32/128), dynamic W8A8/W4A8 layers, GGUF/Safetensors integration, and SQNR/cosine/perplexity evaluation.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/edge_serving.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "edge-serving", reason: "Serve quantized INT8/INT4 models with OpenAI JSON and latency telemetry." },
      { slug: "upgraph-and-onnx", reason: "Store quantized weights inside .upgraph archives for 7.76× smaller files." },
      { slug: "peft-lora-qlora", reason: "Fine-tune 4-bit quantized base weights without dequantizing the whole model." },
    ],
    sections: [
      {
        id: "ptq-int8-q4",
        heading: "INT8 Per-Channel, Q4_0 Block Packing & Accuracy Degradation Metrics",
        body: "Memory bandwidth dominates autoregressive LLM decoding and edge CNN inference. Quantizing FP32 weights to INT8 cuts memory 4× (`cosine sim > 0.9999`, `SQNR > 45 dB`), while 4-bit `Q4_0` block quantization packs two 4-bit signed nibbles per byte with a per-group scale (group size 32 or 128), cutting memory nearly **7–8×** while preserving `cosine sim > 0.994`.",
        shapeFlow: ["FP32 Weight [Out, In]", "Partition Blocks (g=32 or per-channel)", "Compute Scale s = max|w| / q_max", "Pack INT8 / 4-bit Nibbles (Bytes)", "Evaluate SQNR (dB) + Cosine Sim"],
        math: {
          title: "Symmetric Affine Quantization & Signal-to-Quantization-Noise Ratio (SQNR)",
          formulas: [
            { label: "Symmetric Quantize & Dequantize (b bits)", tex: "s = \\frac{\\max |w|}{2^{b-1} - 1}, \\qquad q = \\text{clamp}\\!\\left(\\text{round}(w / s),\\; -q_{\\max},\\; q_{\\max}\\right), \\qquad \\hat{w} = s \\cdot q" },
            { label: "SQNR (dB) & Cosine Similarity", tex: "\\text{SQNR}_{\\text{dB}} = 10 \\log_{10} \\frac{\\|w\\|_2^2}{\\|w - \\hat{w}\\|_2^2 + \\epsilon}, \\qquad \\cos(w, \\hat{w}) = \\frac{w \\cdot \\hat{w}}{\\|w\\|_2\\|\\hat{w}\\|_2}" },
          ],
          legend: [
            "Each extra bit of quantization adds roughly +6.02 dB of SQNR.",
            "Smaller group sizes (g = 32 vs g = 128) isolate weight outliers into smaller blocks, preserving higher cosine similarity at a slight scale-overhead cost.",
          ],
        },
        codeTitle: "ptq_int8_q4_eval.up",
        codeLang: "up",
        runnable: true,
        liveKey: "quant-int4",
        code: `import { randn, quantizeInt8PerChannel, quantizeQ40, int8LinearForward, cosineSimilarityVec, quantizationSqnrDb } from up.ml

func main() {
    w = randn([16, 64], 42, 0.5, false)
    x = listFill(64, 0.25)

    # 1. Per-channel INT8 quantization & matvec
    q8 = quantizeInt8PerChannel(w.data, 16, 64)
    w8 = q8.dequantize()
    y8 = int8LinearForward(q8, x)

    # 2. 4-bit Q4_0 packed block quantization (group size 32)
    q4 = quantizeQ40(w.data, [16, 64], 32)
    w4 = q4.dequantize()

    sim8 = cosineSimilarityVec(w.data, w8)
    sqnr8 = quantizationSqnrDb(w.data, w8)
    sim4 = cosineSimilarityVec(w.data, w4)
    sqnr4 = quantizationSqnrDb(w.data, w4)

    print("INT8 cosSim=" + formatFloat(sim8, 6), "sqnrDb=" + formatFloat(sqnr8, 2), "y8[0]=" + formatFloat(y8[0], 4))
    print("Q4_0 cosSim=" + formatFloat(sim4, 5), "sqnrDb=" + formatFloat(sqnr4, 2), "blocks=" + str(len(q4.scales)))
}`,
        demo: {
          light: "/examples/06_edge_serving/quant_compression_light.svg",
          dark: "/examples/06_edge_serving/quant_compression_dark.svg",
          alt: "Real up.ml FP32 vs INT8 vs INT4 quantization compression and error chart",
          caption: "Compression ratio and numerical error measured across FP32, INT8, and INT4 (examples/06_edge_serving).",
        },
        liveDemo: {
          kind: "live-quant",
          title: "Live up.ml FP64 vs INT8 vs INT4 Group-Size Quantization Inspector",
          caption: "Adjust INT4 group size and inputs to measure live quantization MSE and compression via webDemoQuantServingLive.",
        },
        pitfalls: [
          "Per-tensor quantization on outlier-heavy LLM weights: One huge activation/weight outlier inflates `max|w|` for the entire matrix, crushing normal weights to zero. Always use per-channel INT8 or small-group Q4_0 (`groupSize = 32`).",
          "Quantizing LayerNorm/RMSNorm scales or final LM-head bias: Norm weights are tiny in parameter count (`< 0.1%` of total bytes) yet very sensitive to rounding — keep norm parameters in FP32/FP16.",
        ],
      },
    ],
  },

  {
    slug: "edge-serving",
    group: "Scale, Hardware & Edge Deployment",
    title: "Edge Serving & Production Inference",
    description: "Zero-tape O(1) memory inference, EdgeServingEngine OpenAI-compatible JSON responses, dynamic batch telemetry, and isomorphic browser deployment via uptrans.",
    editUrl: "https://github.com/KennethanCeyer/up.ml/blob/main/docs/guides/edge_serving.md",
    issueUrl: "https://github.com/KennethanCeyer/up.ml/issues/new",
    related: [
      { slug: "quantization", reason: "Compress weights 4×–8× with INT8 and Q4_0 before deploying to edge targets." },
      { slug: "upgraph-and-onnx", reason: "Ship fused, checksummed .upgraph binaries for instant cold starts." },
      { slug: "llm-architectures", reason: "Attach PagedKvCache decoders behind EdgeServingEngine endpoints." },
    ],
    sections: [
      {
        id: "edge-engine-openai",
        heading: "EdgeServingEngine, OpenAI JSON Payloads & Zero-Tape Serving",
        body: "`EdgeServingEngine` combines quantized linear layers (`QuantizedLinearInt8` / `QuantizedLinearInt4`), zero-tape O(1) inference scopes, request batch telemetry, and native OpenAI-compatible `chat.completion` JSON formatting so edge binaries can plug straight into existing SDKs and frontends.",
        shapeFlow: ["HTTP / Local Prompt", "Tokenize + Quantized Forward (O(1) Tape)", "Sample + KV-Cache Step", "formatCompletionResponse() → OpenAI JSON"],
        codeTitle: "edge_serving_openai.up",
        codeLang: "up",
        runnable: true,
        liveKey: "edge-json",
        code: `import { randn, QuantizedLinearInt8, EdgeServingEngine } from up.ml

func main() {
    w = randn([8, 16], 42, 0.5, false)
    q = QuantizedLinearInt8(w.data, 8, 16)
    srv = EdgeServingEngine("upml-qwen3-int4", 256)
    payload = srv.formatCompletionResponse("chatcmpl-01", "up.ml serves quantized models natively at the edge.", 12, 9)

    print("model=" + srv.modelName, "int8WeightBytes=" + str(q.weightBytes()))
    print("jsonLen=" + str(len(payload)), "hasObject=" + str(payload.contains("chat.completion")))
}`,
        liveDemo: {
          kind: "live-edge-json",
          title: "Live up.ml EdgeServingEngine OpenAI JSON Payload Generator",
          caption: "Calls real webDemoEdgeCompletionJson from src/web_demos.up directly in your browser.",
        },
        pitfalls: [
          "Running serving requests with autograd tape active: Even a tiny leak per HTTP request exhausts RAM in hours. Always run serving inside `noGradScope` / `eng.inference` / `model.infer(x)` and verify with `UP_LEAK_STRICT=1`.",
          "Cold-start weight parsing on every request: Load `.upgraph` / `QuantizedLinearInt8` once at server startup and share immutable weights across concurrent requests.",
        ],
      },
      {
        id: "edge-mnist-live",
        heading: "Interactive Live Edge Demo: 28×28 INT8 CNN Handwritten Digit Recognition",
        body: "Draw any digit `0–9` below (or pick a preset) to test a real 26.9 KB 3-layer INT8 CNN trained on 60,000 official MNIST samples (**98.78% test accuracy**), running live in your browser with standard LeCun 20×20 + center-of-mass `(13.5, 13.5)` preprocessing.",
        liveDemo: {
          kind: "digit-draw",
          title: "Live 28×28 INT8 CNN Edge Inference (98.78% MNIST Accuracy)",
          caption: "Draw digits 0–9 directly on the canvas to observe live 28×28 normalized tensor extraction and sub-millisecond CNN inference.",
        },
      },
    ],
  },
];
