// Hand-crafted PyTorch-style reference groups, per-module quickstart demos (all verified with `up run`),
// featured API examples (all verified with `up run`), and signature-aware usage/param generators for up.ml.

export const REFERENCE_GROUPS = [
  {
    id: 'core',
    title: 'Core & Tensors',
    description: 'Device probing, N-D tensor storage, broadcasting, strided views, SIMD kernels, and runtime contexts.',
    modules: ['mod', 'device', 'native-backend', 'tensor-core', 'tensor-index', 'tensor-io', 'context'],
  },
  {
    id: 'autograd',
    title: 'Autograd & Transforms',
    description: 'Dynamic N-D reverse-mode differentiation, shape/reduction ops, functional transforms (grad/vmap/scan), lazy fusion, and tape engine.',
    modules: ['autograd-core', 'autograd-ops', 'autograd-reduce', 'autograd-bwd', 'autograd-bwd-nn', 'functional', 'lazy', 'tensor', 'tensor-bwd'],
  },
  {
    id: 'nn',
    title: 'Neural Networks (nn)',
    description: 'Composable Module/Sequential layers, 1D/2D convolutions, FlashAttention SDPA, Transformers, RNNs, and loss functions.',
    modules: ['nn-modules', 'nn-conv', 'nn-transformer', 'attention', 'losses-v2', 'nn'],
  },
  {
    id: 'training',
    title: 'Optimizers, AMP & Training',
    description: 'SGD/AdamW/Lion/Adafactor optimizers, LR schedulers, FP16/BF16 AMP, gradient checkpointing, checkpoint manager, DDP/FSDP, and HPO.',
    modules: ['optim-v2', 'optim', 'amp', 'training', 'checkpoint', 'distributed', 'parallel', 'reactive', 'hpo'],
  },
  {
    id: 'data',
    title: 'Data & Visualization',
    description: 'Dataset, IterableDataset, DistributedSampler, multi-worker BatchDataLoader, progress bars, experiment tracking, and model artifacts.',
    modules: ['dataloader', 'viz', 'tracking', 'artifacts'],
  },
  {
    id: 'llm',
    title: 'LLMs, Fine-Tuning & Quantization',
    description: 'Llama/Qwen/Gemma decoders, safetensors/GGUF loaders, HuggingFace & Kaggle hubs, LoRA/DPO alignment, INT8/Q4_0 PTQ, and edge serving.',
    modules: ['llm', 'weights', 'finetune', 'quant', 'serving', 'hub', 'hub-huggingface', 'hub-kaggle'],
  },
  {
    id: 'ml-rl',
    title: 'Classical ML & RL',
    description: 'Linear/Logistic regression, KMeans, PCA, KNN, RL environments, replay buffers, GAE, DQN, PPO, TD3, and SAC agents.',
    modules: ['regression', 'rl-envs', 'rl'],
  },
  {
    id: 'graph-web',
    title: 'Graph IR, ONNX & Web Runtime',
    description: 'Native .upgraph IR/codec/optimizer, bidirectional ONNX OpSet 18 Protobuf codec, and isomorphic browser inference demos.',
    modules: ['graph-ir', 'graph-codec', 'graph-opt', 'onnx', 'onnx-codec', 'web-demos', 'web-demos-classical', 'web-demos-nn', 'web-demos-llm'],
  },
];

export const MODULE_QUICKSTARTS = {
  'mod': `import { upMlVersion, randn, Linear } from up.ml

func main() {
    print("up.ml version:", upMlVersion())
    layer = Linear(4, 2)
    y = layer.forward(randn([3, 4], 42))
    print("output shape:", len(y.data))
}`,

  'device': `import { DeviceContext, deviceCpu, deviceAuto, listAvailableDevices, withDevice } from up.ml

func main() {
    dev = deviceAuto()
    ctx = DeviceContext()
    scope = withDevice(ctx, deviceCpu())
    print("Active backend:", dev.deviceId(), "scoped:", ctx.current.deviceId(), "available:", len(listAvailableDevices()))
    scope.close()
}`,

  'native-backend': `import { mlNativeIsAvailable, mlNativeBackend, mlPadeTanh } from up.ml

func main() {
    print("SIMD backend:", mlNativeBackend(), "enabled:", mlNativeIsAvailable())
    print("Padé tanh(0.5):", mlPadeTanh(0.5))
}`,

  'tensor-core': `import { Tensor, deviceCpu } from up.ml

func main() {
    x = Tensor(-1, [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], true, deviceCpu())
    print("numel:", x.numel(), "contiguous:", x.isContiguous())
}`,

  'tensor-index': `import { randn, tensorBroadcastShapes, tensorTransposeView, tensorContiguous } from up.ml

func main() {
    x = randn([2, 3], 7)
    t = tensorTransposeView(x, 0, 1)
    c = tensorContiguous(t)
    bc = tensorBroadcastShapes([2, 1], [1, 3])
    print("broadcast rank:", len(bc), "transposed numel:", c.numel())
}`,

  'tensor-io': `import { randn, mlFormatShape, tensorSerializeBytes, tensorDeserializeBytes } from up.ml

func main() {
    x = randn([2, 4], 11)
    raw = tensorSerializeBytes(x)
    restored = tensorDeserializeBytes(raw)
    print("shape:", mlFormatShape(restored.shape), "bytes:", len(raw))
}`,

  'tensor-bwd': `import { AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    x = eng.makeTensor([2, 2], [1.0, -2.0, 3.0, 0.5], true)
    loss = eng.mean(eng.relu(x))
    eng.backward(loss)
    print("dLoss/dx[0]:", x.grad[0])
}`,

  'tensor': `import { AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    w = eng.randnTensor([4, 2], 0.2, true)
    x = eng.makeTensor([2, 4], [1.0, 0.5, -0.2, 0.8, 0.3, -0.4, 0.9, 0.1], false)
    loss = eng.mean(eng.matmul(x, w))
    eng.backward(loss)
    print("loss:", loss.item(), "grad len:", len(w.grad))
}`,

  'autograd-core': `import { randn, noGradScope } from up.ml

func main() {
    x = randn([2, 2], 1, 0.5, true)
    w = randn([2, 2], 42, 0.5, true)
    loss = x.matmul(w).mul(x).sum()
    loss.backward()
    print("x.grad[0]:", x.grad[0])

    noGradScope { _ =>
        pred = x.matmul(w)
        print("inference requiresGrad:", pred.requiresGrad)
    }
}`,

  'autograd-ops': `import { randn, cat, stack } from up.ml

func main() {
    a = randn([2, 4], 1, 0.5, true)
    b = randn([2, 4], 2, 0.5, true)
    joined = cat([a, b], 0)
    stacked = stack([a, b], 0)
    act = joined.gelu()
    print("cat+gelu numel:", act.numel(), "stacked numel:", stacked.numel())
}`,

  'autograd-reduce': `import { randn, ones, zeros } from up.ml

func main() {
    x = randn([2, 6], 19, 0.5, true)
    probs = x.softmax(-1)
    normed = x.layerNorm(ones([6]), zeros([6]), 1e-5)
    print("row0 prob sum:", probs.sum(-1, false).data[0], "normed numel:", normed.numel())
}`,

  'autograd-bwd': `import { Tensor, randn, gradCheck } from up.ml

func main() {
    x = randn([2, 3], 7, 0.5, true)
    rep = gradCheck(func(t: Tensor) -> Tensor { return t.mul(t).sum() }, x, 1e-5, 1e-4, 1e-3)
    print("finite-diff gradcheck passed:", rep.passed, "maxAbsErr:", rep.maxAbsError)
}`,

  'autograd-bwd-nn': `import { randn, Conv2d } from up.ml

func main() {
    conv = Conv2d(1, 4, 3, 1, 1, true, 42)
    x = randn([1, 1, 8, 8], 9, 0.5, true)
    loss = conv.forward(x).sum()
    loss.backward()
    print("conv weight grad len:", len(conv.weight.grad))
}`,

  'attention': `import { randn, flashSdpa, PagedKvCache } from up.ml

func main() {
    q = randn([1, 4, 8, 16], 1, 0.4, true)
    k = randn([1, 2, 8, 16], 2, 0.4, true) # GQA: 4 Q heads, 2 KV heads
    v = randn([1, 2, 8, 16], 3, 0.4, true)
    out = flashSdpa(q, k, v, true, 4, 0)
    out.sum().backward()

    cache = PagedKvCache(2, 16, 4, 32, 16)
    print("FlashAttention numel:", out.numel(), "free KV blocks:", cache.freeBlockCount())
}`,

  'functional': `import { randn, fnLinear } from up.ml

func main() {
    x = randn([2, 4], 10, 0.5, true)
    w = randn([4, 3], 11, 0.5, true)
    b = randn([3], 12, 0.1, true)
    y = fnLinear(x, w, b, true)
    print("fnLinear numel:", y.numel())
}`,

  'lazy': `import { Tensor, randn, LazyTensor, jit } from up.ml

func main() {
    x = randn([4, 8], 5, 0.5, false)
    compiled = jit(func(t: Tensor) -> LazyTensor { return LazyTensor(t).fma(2.0, 0.5) })
    out = compiled.call(x)
    print("jit fused numel:", out.numel())
}`,

  'parallel': `import { randn, MlFlowPool } from up.ml

func main() {
    pool = MlFlowPool(2)
    a = randn([8, 16], 1, 0.5, false)
    b = randn([16, 8], 2, 0.5, false)
    c = pool.parallelMatmul(a, b)
    print("parallelMatmul numel:", c.numel())
}`,

  'reactive': `import { watchScalar, MetricStream } from up.ml

func main() {
    lossWatch = watchScalar(1.5)
    stream = MetricStream()
    lossWatch.set(0.82)
    stream.emit(0.82)
    print("latest loss:", lossWatch.get())
}`,

  'context': `import { MlRuntime, noGradBlock, randn } from up.ml

func main() {
    rt = MlRuntime()
    x = randn([2, 4], 3, 0.5, true)
    noGradBlock(rt) { r =>
        y = r.tensor(x.data, x.shape, false)
        print("inside noGradBlock requiresGrad:", y.requiresGrad)
    }
}`,

  'nn-modules': `import { Linear, LayerNorm, Dropout, Sequential, randn } from up.ml

func main() {
    model = Sequential()
    _ = model.add(Linear(16, 32, true, 1).asModule())
        .add(LayerNorm(32).asModule())
        .add(Dropout(0.1, 2).asModule())
        .add(Linear(32, 4, true, 3).asModule())

    x = randn([2, 16], 42)
    logits = model.infer(x)
    print("logits numel:", logits.numel())
}`,

  'nn-conv': `import { Conv2d, MaxPool2d, AdaptiveAvgPool2d, randn } from up.ml

func main() {
    conv = Conv2d(1, 8, 3, 1, 1, true, 42)
    pool = MaxPool2d(2, 2)
    gap = AdaptiveAvgPool2d(1, 1)
    x = randn([2, 1, 16, 16], 7, 0.5, true)
    y = gap.forward(pool.forward(conv.forward(x)))
    print("CNN feature numel:", y.numel())
}`,

  'nn-transformer': `import { TransformerEncoderLayer, randn } from up.ml

func main() {
    enc = TransformerEncoderLayer(32, 4, 64, 0.0, 42)
    x = randn([2, 8, 32], 11, 0.4, true)
    out = enc.forward(x)
    print("TransformerEncoderLayer numel:", out.numel())
}`,

  'losses-v2': `import { randn, CrossEntropyLoss, FocalLoss } from up.ml

func main() {
    logits = randn([4, 5], 12, 0.5, true)
    targets = [0, 2, 4, 1]
    ce = CrossEntropyLoss(0.05)
    focal = FocalLoss(2.0, 0.25)
    print("CE:", ce.forward(logits, targets).item(), "Focal:", focal.forward(logits, targets).item())
}`,

  'dataloader': `import { randn, datasetFromTensors, BatchDataLoader } from up.ml

func main() {
    ds = datasetFromTensors(randn([32, 8], 1), randn([32, 1], 2))
    loader = BatchDataLoader(ds, 8, true, false, 1, 42)
    loader.prepareEpoch()
    print("epoch batches:", loader.numBatches())
}`,

  'amp': `import { Tensor, randn, castTensorFp16, AmpGradScaler, gradCheckpoint, Linear } from up.ml

func main() {
    layer = Linear(8, 8, true, 1)
    x = randn([4, 8], 2, 0.5, true)
    y = gradCheckpoint(func(t: Tensor) -> Tensor { return layer.forward(t).relu() }, x)
    scaler = AmpGradScaler(1024.0, 2.0, 0.5, 100, true)
    scaler.scaleLoss(y.sum()).backward()
    print("fp16 numel:", castTensorFp16(y).numel(), "unscaled ok:", scaler.unscale(layer.parameters()))
}`,

  'quant': `import { randn, quantizeInt8PerChannel, quantizeQ40, cosineSimilarityVec } from up.ml

func main() {
    w = randn([16, 32], 42, 0.5, false)
    q8 = quantizeInt8PerChannel(w.data, 16, 32)
    q4 = quantizeQ40(w.data, [16, 32], 32)
    sim = cosineSimilarityVec(w.data, q8.dequantize())
    print("INT8 cosine sim:", sim, "Q4 blocks:", len(q4.scales))
}`,

  'optim-v2': `import { Linear, AdamW, OneCycleLR, randn } from up.ml

func main() {
    fc = Linear(8, 4, true, 1)
    opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
    sched = OneCycleLR(1e-2, 100, 0.3, 25.0, 1000.0)
    loss = fc.forward(randn([4, 8], 2)).sum()
    opt.zeroGrad()
    loss.backward()
    opt.setLr(sched.step())
    opt.step()
    print("stepped loss:", loss.item())
}`,

  'nn': `import { AutogradEngine, deviceCpu, SimpleCnn } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    cnn = SimpleCnn(eng, 1, 8, 8, 4)
    logits = cnn.forward(eng, eng.randnTensor([1, 8, 8], 0.5, false))
    print("SimpleCnn logits[0]:", logits.data[0])
}`,

  'optim': `import { AutogradEngine, deviceCpu, LinearLayer, AdamWOptimizer, clipGradNorm } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    fc = LinearLayer(eng, 4, 2)
    opt = AdamWOptimizer(fc.params(), 0.01, 0.9, 0.999, 1e-8, 0.01)
    loss = eng.mean(fc.forward(eng, eng.randnTensor([2, 4], 0.5, false)))
    eng.backward(loss)
    _ = clipGradNorm(fc.params(), 1.0)
    opt.step()
    print("loss:", loss.item())
}`,

  'training': `import { Linear, EarlyStopping, ModelEma } from up.ml

func main() {
    fc = Linear(8, 4, true, 1)
    ema = ModelEma(fc.parameters(), 0.999)
    es = EarlyStopping(5, 1e-4, true)
    ema.update(fc.parameters())
    print("should stop:", es.observe(0.42))
}`,

  'llm': `import { llamaConfig, LlmModel, llmGenerateGreedy, deviceCpu } from up.ml

func main() {
    cfg = llamaConfig(64, 32, 64, 1, 4, 2)
    model = LlmModel(cfg, deviceCpu(), 42)
    tokens = llmGenerateGreedy(model, [1, 5, 9], 4)
    print("Generated tokens:", len(tokens))
}`,

  'weights': `import { saveSafetensorsF32, SafetensorsFile } from up.ml

func main() {
    p = "/tmp/upml_ref_weights.safetensors"
    nBytes = saveSafetensorsF32(p, ["w"], [[2, 2]], [[1.0, 2.0, 3.0, 4.0]])
    sf = SafetensorsFile(p)
    print("Safetensors bytes:", nBytes, "has w:", sf.has("w"))
}`,

  'hub': `import { supportedHubProviders } from up.ml

func main() {
    providers = supportedHubProviders()
    print("Hub providers:", len(providers))
}`,

  'hub-huggingface': `import { hfResolveUrl } from up.ml

func main() {
    url = hfResolveUrl("Qwen/Qwen3-0.6B", "config.json", "main")
    print("HF URL:", url)
}`,

  'hub-kaggle': `import { parseKaggleHandle } from up.ml

func main() {
    spec = parseKaggleHandle("google/gemma-3/pyTorch/gemma-3-1b-it")
    print("Kaggle handle:", spec.handle())
}`,

  'finetune': `import { AutogradEngine, deviceCpu, LoRALinear, dpoLossScalar } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    baseW = eng.randnTensor([16, 16], 0.1, false)
    lora = LoRALinear(eng, baseW, 4, 8.0)
    out = lora.forward(eng, eng.randnTensor([2, 16], 0.5, false))
    print("LoRA numel:", out.numel(), "DPO loss:", dpoLossScalar(1.2, 0.4, 0.9, 0.5, 0.1))
}`,

  'regression': `import { LinearRegression } from up.ml

func main() {
    lr = LinearRegression(0.01, 0.0)
    lr.fit([[1.0], [2.0], [3.0], [4.0]], [3.0, 5.0, 7.0, 9.0], 0.05, 200)
    print("Predicted x=5:", lr.predict([[5.0]])[0])
}`,

  'rl-envs': `import { CartPoleEnv, computeGae } from up.ml

func main() {
    env = CartPoleEnv()
    obs = env.reset()
    step = env.step(1)
    adv = computeGae([1.0, 1.0, 0.0], [0.5, 0.6, 0.4, 0.0], [0.0, 0.0, 1.0], 0.99, 0.95)
    print("obs dim:", len(obs), "step len:", len(step), "GAE[0]:", adv[0])
}`,

  'rl': `import { AutogradEngine, deviceCpu, CartPoleEnv, Td3Agent } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 7)
    env = CartPoleEnv()
    agent = Td3Agent(eng, 4, 16, 2.0, 0.005, 2)
    obs = env.reset()
    act = agent.selectAction(obs)
    print("TD3 action:", act)
}`,

  'distributed': `import { ProcessGroup, DeviceMesh } from up.ml

func main() {
    pg = ProcessGroup(4, "cpu")
    mesh = DeviceMesh(2, 2, 1, 1, 1)
    reduced = pg.allReduceMean([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    print("AllReduce rank0[0]:", reduced[0][0], "mesh worldSize:", mesh.worldSize())
}`,

  'hpo': `import { SearchSpace, HpoStudy, TpeSampler } from up.ml

func main() {
    space = SearchSpace()
    space.addLogFloat("lr", 1e-4, 1e-1, 4)
    space.addInt("hidden", 16, 128, 4)
    study = HpoStudy("demo", space, true)
    sampler = TpeSampler(space, 42)
    trial = sampler.suggest(study)
    print("Suggested lr:", trial.getFloat("lr"), "hidden:", trial.getInt("hidden"))
}`,

  'viz': `import { sparkline, asciiLineChart } from up.ml

func main() {
    losses = [1.42, 0.95, 0.64, 0.41, 0.25, 0.14]
    print("Loss sparkline:", sparkline(losses))
    print(asciiLineChart(losses, 36, 6, "Training Loss"))
}`,

  'serving': `import { randn, QuantizedLinearInt8, EdgeServingEngine } from up.ml

func main() {
    w = randn([8, 16], 42, 0.5, false)
    q = QuantizedLinearInt8(w.data, 8, 16)
    srv = EdgeServingEngine("upml-tiny-int8", 128)
    print("INT8 weight bytes:", q.weightBytes(), "serving:", srv.modelName)
}`,

  'graph-ir': `import { ModelGraph, GraphDType } from up.ml

func main() {
    g = ModelGraph("tiny-mlp", 18)
    _ = g.addInput("x", GraphDType.F32, [1, 4]).addOutput("y", GraphDType.F32, [1, 2])
    print("Graph:", g.name, "inputs:", len(g.inputs))
}`,

  'graph-codec': `import { ModelGraph, GraphDType, encodeUpGraph, decodeUpGraph } from up.ml

func main() {
    g = ModelGraph("edge-net", 18)
    _ = g.addInput("x", GraphDType.F32, [1, 8]).addOutput("y", GraphDType.F32, [1, 4])
    raw = encodeUpGraph(g)
    restored = decodeUpGraph(raw)
    print("UPGR bytes:", len(raw), "restored:", restored.name)
}`,

  'graph-opt': `import { ModelGraph, GraphDType, optimizeModelGraph } from up.ml

func main() {
    g = ModelGraph("opt-net", 18)
    _ = g.addInput("x", GraphDType.F32, [1, 4]).addOutput("y", GraphDType.F32, [1, 4])
    opt = optimizeModelGraph(g)
    print("Optimized nodes:", len(opt.nodes))
}`,

  'onnx': `import { Linear, LayerNorm, buildOnnxMlpNormGraph, exportToOnnxBytes, importFromOnnxBytes, onnxSupportedOps } from up.ml

func main() {
    fc1 = Linear(4, 8, true, 1)
    norm = LayerNorm(8)
    fc2 = Linear(8, 2, true, 2)
    graph = buildOnnxMlpNormGraph(fc1, norm, fc2, 2)
    raw = exportToOnnxBytes(graph)
    imported = importFromOnnxBytes(raw)
    print("ONNX ops:", len(onnxSupportedOps()), "protobuf bytes:", len(raw), "nodes:", len(imported.nodes))
}`,

  'onnx-codec': `import { ModelGraph, GraphDType, exportToOnnxBytes, importFromOnnxBytes } from up.ml

func main() {
    g = ModelGraph("onnx-demo", 18)
    _ = g.addInput("x", GraphDType.F32, [1, 4]).addOutput("y", GraphDType.F32, [1, 4])
    proto = exportToOnnxBytes(g)
    back = importFromOnnxBytes(proto)
    print("ONNX IR round-trip bytes:", len(proto), "name:", back.name)
}`,

  'checkpoint': `import { CheckpointMeta, CheckpointBundle } from up.ml

func main() {
    meta = CheckpointMeta(10, 1, "val/loss", 0.12, 1e-3, 42)
    bundle = CheckpointBundle(meta)
    print("Checkpoint step:", bundle.meta.step, "loss:", bundle.meta.metricValue)
}`,

  'tracking': `import { TrackerConfig, ExperimentTracker } from up.ml

func main() {
    cfg = TrackerConfig("demo-proj", "run-001", "/tmp/upml-ref-runs")
    tracker = ExperimentTracker(cfg)
    tracker.logParam("lr", "0.001")
    tracker.logMetric(10, "loss", 0.24)
    print("Logged metrics for run-001")
}`,

  'artifacts': `import { ModelCard, ModelArtifact } from up.ml

func main() {
    card = ModelCard("mnist-cnn", "1.0.0", "INT8 3-layer CNN", "MNIST-60k")
    art = ModelArtifact("art-001", card)
    print("Artifact:", art.artifactId, card.modelName, card.version)
}`,

  'web-demos-classical': `import { mlDemoLinearRegression, mlDemoKMeans } from up.ml

func main() {
    lr = mlDemoLinearRegression(2.5, 0.15, 40)
    km = mlDemoKMeans(3, 12, 0.5, 0.5)
    print("LR pred:", lr[0], "KMeans inertia:", km[0])
}`,

  'web-demos-nn': `import { mlDemoMlpXor, mlDemoSimpleCnn, mlDemoCnnPreset } from up.ml

func main() {
    xorRes = mlDemoMlpXor(30, 0.08, -0.8, 0.8)
    cnnRes = mlDemoSimpleCnn(mlDemoCnnPreset(2))
    print("XOR prob:", xorRes[0], "CNN class:", cnnRes[0])
}`,

  'web-demos-llm': `import { mlDemoLlmGenerate, mlDemoPeftAdaptersLive } from up.ml

func main() {
    llm = mlDemoLlmGenerate(0, [1, 4, 9], 4, 0.7, 8, 0.9, 42)
    peft = mlDemoPeftAdaptersLive(4, 8.0, 10, 1.0, 0.5)
    print("LLM outputs:", len(llm), "PEFT metrics:", len(peft))
}`,

  'web-demos': `import { webDemoCatalog, webDemoCnnPreset, WebCnnSession } from up.ml

func main() {
    print("Web demos:", len(webDemoCatalog()))
    sess = WebCnnSession(101)
    _ = sess.train(8)
    pred = sess.predict(webDemoCnnPreset(0))
    print("Predicted class:", pred[0])
}`,
};

export const FEATURED_EXAMPLES = {
  'tensor-core.Tensor': `import { Tensor, deviceCpu } from up.ml

func main() {
    x = Tensor(-1, [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], true, deviceCpu())
    print("numel:", x.numel(), "contiguous:", x.isContiguous())
}`,

  'tensor.AutogradEngine': `import { AutogradEngine, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    a = eng.makeTensor([2, 2], [1.0, 2.0, 3.0, 4.0], true)
    b = eng.makeTensor([2, 2], [0.5, -0.5, 1.0, 2.0], true)
    loss = eng.mean(eng.matmul(a, b))
    eng.backward(loss)
    print("loss:", loss.item(), "da[0]:", a.grad[0])
}`,

  'autograd-core.randn': `import { randn } from up.ml

func main() {
    x = randn([4, 8], 42, 0.5, true)
    print("numel:", x.numel(), "requiresGrad:", x.requiresGrad)
}`,

  'attention.flashSdpa': `import { randn, flashSdpa } from up.ml

func main() {
    q = randn([1, 4, 8, 16], 1, 0.4, true)
    k = randn([1, 2, 8, 16], 2, 0.4, true) # Grouped-Query Attention (2:1)
    v = randn([1, 2, 8, 16], 3, 0.4, true)
    out = flashSdpa(q, k, v, true, 4, 0)
    out.sum().backward()
    print("out numel:", out.numel(), "dq len:", len(q.grad))
}`,

  'attention.PagedKvCache': `import { PagedKvCache } from up.ml

func main() {
    cache = PagedKvCache(2, 16, 4, 16, 8)
    cache.appendToken(0, listFill(32, 0.1), listFill(32, 0.2))
    print("seq tokens:", cache.seqLen(0), "free blocks:", cache.freeBlockCount())
}`,

  'nn-modules.Linear': `import { Linear, randn } from up.ml

func main() {
    fc = Linear(16, 8, true, 42)
    x = randn([4, 16], 1, 0.5, true)
    y = fc.forward(x)
    y.sum().backward()
    print("y numel:", y.numel(), "weight grad len:", len(fc.weight.grad))
}`,

  'nn-modules.Sequential': `import { Sequential, Linear, LayerNorm, Dropout, randn } from up.ml

func main() {
    net = Sequential()
    _ = net.add(Linear(8, 16, true, 1).asModule())
        .add(LayerNorm(16).asModule())
        .add(Dropout(0.1, 2).asModule())
        .add(Linear(16, 2, true, 3).asModule())

    logits = net.infer(randn([3, 8], 9))
    print("logits numel:", logits.numel())
}`,

  'nn-modules.ModuleList': `import { ModuleList, Linear, randn } from up.ml

func main() {
    layers = ModuleList()
    _ = layers.append(Linear(8, 8, true, 1).asModule())
    _ = layers.append(Linear(8, 4, true, 2).asModule())
    h = layers.at(0).forward(randn([2, 8], 5))
    y = layers.at(1).forward(h)
    print("layers:", layers.len(), "out numel:", y.numel())
}`,

  'nn-modules.LayerNorm': `import { LayerNorm, randn } from up.ml

func main() {
    ln = LayerNorm(8)
    x = randn([2, 8], 13, 1.0, true)
    y = ln.forward(x)
    y.sum().backward()
    print("LayerNorm numel:", y.numel(), "weight grad len:", len(ln.weight.grad))
}`,

  'nn-modules.RMSNorm': `import { RMSNorm, randn } from up.ml

func main() {
    rn = RMSNorm(8)
    x = randn([2, 8], 17, 1.0, true)
    y = rn.forward(x)
    y.sum().backward()
    print("RMSNorm numel:", y.numel(), "weight grad len:", len(rn.weight.grad))
}`,

  'nn-modules.GroupNorm': `import { GroupNorm, randn } from up.ml

func main() {
    gn = GroupNorm(2, 4)
    x = randn([1, 4, 4, 4], 19, 1.0, true)
    y = gn.forward(x)
    print("GroupNorm numel:", y.numel())
}`,

  'nn-modules.BatchNorm1d': `import { BatchNorm1d, randn } from up.ml

func main() {
    bn = BatchNorm1d(8)
    x = randn([4, 8], 23, 1.0, true)
    yTrain = bn.forward(x)
    bn.training = false
    yEval = bn.forward(x)
    print("BN1d train:", yTrain.numel(), "eval:", yEval.numel())
}`,

  'nn-modules.BatchNorm2d': `import { BatchNorm2d, randn } from up.ml

func main() {
    bn = BatchNorm2d(4)
    x = randn([2, 4, 4, 4], 29, 1.0, true)
    y = bn.forward(x)
    print("BN2d numel:", y.numel())
}`,

  'nn-modules.Dropout': `import { Dropout, randn } from up.ml

func main() {
    dp = Dropout(0.25, 42)
    x = randn([2, 8], 31, 0.5, false)
    yTrain = dp.forward(x)
    dp.training = false
    yEval = dp.forward(x)
    print("Dropout train numel:", yTrain.numel(), "eval diff:", abs(yEval.data[0] - x.data[0]))
}`,

  'nn-modules.Embedding': `import { Embedding } from up.ml

func main() {
    emb = Embedding(32, 8, 42)
    out = emb.forwardIds([1, 5, 9, 12])
    out.sum().backward()
    print("Embedding numel:", out.numel(), "grad len:", len(emb.weight.grad))
}`,

  'nn-modules.Flatten': `import { Flatten, randn } from up.ml

func main() {
    flat = Flatten(1)
    x = randn([2, 4, 3, 3], 37)
    y = flat.forward(x)
    print("Flatten shape:", y.shape[0], "x", y.shape[1])
}`,

  'nn-modules.Residual': `import { Residual, Linear, randn } from up.ml

func main() {
    block = Residual(Linear(8, 8, true, 41).asModule())
    x = randn([2, 8], 43, 0.5, true)
    y = block.forward(x)
    y.sum().backward()
    print("Residual numel:", y.numel(), "x grad len:", len(x.grad))
}`,

  'nn-conv.Conv2d': `import { Conv2d, randn } from up.ml

func main() {
    conv = Conv2d(3, 8, 3, 1, 1, true, 42)
    img = randn([1, 3, 12, 12], 7, 0.5, true)
    feat = conv.forward(img)
    print("feature map numel:", feat.numel())
}`,

  'nn-conv.Conv1d': `import { Conv1d, randn } from up.ml

func main() {
    conv = Conv1d(8, 16, 3, 1, 1, true, 42)
    seq = randn([2, 8, 16], 5, 0.5, true)
    out = conv.forward(seq)
    print("Conv1d out numel:", out.numel())
}`,

  'nn-conv.ConvTranspose2d': `import { ConvTranspose2d, randn } from up.ml

func main() {
    deconv = ConvTranspose2d(8, 4, 4, 2, 1, true, 42)
    feat = randn([1, 8, 6, 6], 3, 0.5, true)
    out = deconv.forward(feat)
    print("upsampled numel:", out.numel())
}`,

  'nn-transformer.MultiheadAttention': `import { MultiheadAttention, randn } from up.ml

func main() {
    mha = MultiheadAttention(32, 4, 0.0, true, 42)
    x = randn([2, 8, 32], 1, 0.4, true)
    out = mha.forward(x)
    print("MHA out numel:", out.numel())
}`,

  'losses-v2.CrossEntropyLoss': `import { CrossEntropyLoss, randn } from up.ml

func main() {
    criterion = CrossEntropyLoss(0.1)
    logits = randn([4, 10], 7, 0.5, true)
    loss = criterion.forward(logits, [3, 0, 9, 2])
    loss.backward()
    print("CE loss:", loss.item())
}`,

  'losses-v2.FocalLoss': `import { FocalLoss, randn } from up.ml

func main() {
    criterion = FocalLoss(2.0, 0.25)
    logits = randn([4, 5], 11, 0.5, true)
    loss = criterion.forward(logits, [0, 1, 4, 2])
    loss.backward()
    print("Focal loss:", loss.item())
}`,

  'losses-v2.CTCLoss': `import { CTCLoss, randn } from up.ml

func main() {
    ctc = CTCLoss(0)
    logProbs = randn([6, 1, 5], 4, 0.5, true).logSoftmax(-1)
    loss = ctc.forward(logProbs, [[1, 2, 3]])
    loss.backward()
    print("CTC loss:", loss.item())
}`,

  'dataloader.BatchDataLoader': `import { randn, datasetFromTensors, BatchDataLoader } from up.ml

func main() {
    ds = datasetFromTensors(randn([40, 12], 1), randn([40, 2], 2))
    loader = BatchDataLoader(ds, 8, true, true, 1, 42)
    loader.prepareEpoch()
    print("batches:", loader.numBatches(), "hasNext:", loader.hasNext())
}`,

  'amp.AmpGradScaler': `import { Linear, AdamW, AmpGradScaler, randn } from up.ml

func main() {
    fc = Linear(8, 4, true, 1)
    opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
    scaler = AmpGradScaler(512.0, 2.0, 0.5, 50, true)
    loss = fc.forward(randn([4, 8], 2)).sum()
    opt.zeroGrad()
    scaler.scaleLoss(loss).backward()
    stepped = scaler.step(fc.parameters(), func() { opt.step() })
    scaler.update(stepped)
    print("stepped:", stepped)
}`,

  'amp.gradCheckpoint': `import { Tensor, Linear, gradCheckpoint, randn } from up.ml

func main() {
    fc = Linear(8, 8, true, 1)
    x = randn([4, 8], 2, 0.5, true)
    y = gradCheckpoint(func(t: Tensor) -> Tensor { return fc.forward(t).relu() }, x)
    y.sum().backward()
    print("recomputed grad len:", len(x.grad))
}`,

  'quant.quantizeInt8PerChannel': `import { randn, quantizeInt8PerChannel, int8LinearForward } from up.ml

func main() {
    w = randn([16, 32], 42, 0.5, false)
    x = listFill(32, 0.25)
    qw = quantizeInt8PerChannel(w.data, 16, 32)
    y = int8LinearForward(qw, x)
    print("INT8 output len:", len(y))
}`,

  'quant.quantizeQ40': `import { randn, quantizeQ40 } from up.ml

func main() {
    w = randn([16, 64], 42, 0.5, false)
    q4 = quantizeQ40(w.data, [16, 64], 32)
    approx = q4.dequantize()
    print("Q4_0 scales:", len(q4.scales), "restored len:", len(approx))
}`,

  'optim-v2.AdamW': `import { Linear, AdamW, randn } from up.ml

func main() {
    fc = Linear(8, 4, true, 1)
    opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
    for _ in range(3) {
        opt.zeroGrad()
        loss = fc.forward(randn([4, 8], 2)).sum()
        loss.backward()
        opt.step()
    }
    print("AdamW updated 3 steps")
}`,

  'optim-v2.OneCycleLR': `import { OneCycleLR } from up.ml

func main() {
    sched = OneCycleLR(0.01, 100, 0.3, 25.0, 1000.0)
    print("step 0 lr:", sched.step(), "step 1 lr:", sched.step())
}`,

  'llm.LlmModel': `import { llamaConfig, LlmModel, llmGenerateGreedy, deviceCpu } from up.ml

func main() {
    cfg = llamaConfig(64, 32, 64, 1, 4, 2)
    model = LlmModel(cfg, deviceCpu(), 42)
    outIds = llmGenerateGreedy(model, [1, 12, 34], 4)
    print("generated len:", len(outIds))
}`,

  'onnx.buildOnnxMlpNormGraph': `import { Linear, LayerNorm, buildOnnxMlpNormGraph, exportToOnnxBytes } from up.ml

func main() {
    fc1 = Linear(4, 8, true, 1)
    norm = LayerNorm(8)
    fc2 = Linear(8, 3, true, 2)
    g = buildOnnxMlpNormGraph(fc1, norm, fc2, 2)
    onnxBytes = exportToOnnxBytes(g)
    print("Exported ONNX OpSet 18 bytes:", len(onnxBytes))
}`,
};

/**
 * Parse a `func name(a: Type = def, b: Type2) -> RetType` signature into structured params & returnType.
 */
export function parseSignatureTypes(signature) {
  const openIdx = signature.indexOf('(');
  if (openIdx < 0) return { parsedParams: [], returnType: '' };

  let depth = 0;
  let closeIdx = -1;
  for (let i = openIdx; i < signature.length; i++) {
    const ch = signature[i];
    if (ch === '(' || ch === '[' || ch === '<') depth++;
    else if (ch === ')' || ch === ']' || ch === '>') {
      depth--;
      if (depth === 0 && ch === ')') {
        closeIdx = i;
        break;
      }
    }
  }
  if (closeIdx < 0) return { parsedParams: [], returnType: '' };

  const paramsStr = signature.slice(openIdx + 1, closeIdx).trim();
  const tail = signature.slice(closeIdx + 1).trim();
  let returnType = '';
  const rm = tail.match(/^->\s*([^\s{]+)/);
  if (rm) returnType = rm[1].trim();

  if (!paramsStr) return { parsedParams: [], returnType };

  const parts = [];
  let cur = '';
  let d = 0;
  for (let i = 0; i < paramsStr.length; i++) {
    const ch = paramsStr[i];
    if (ch === '(' || ch === '[' || ch === '<') d++;
    else if (ch === ')' || ch === ']' || ch === '>') d--;
    if (ch === ',' && d === 0) {
      parts.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) parts.push(cur.trim());

  const parsedParams = parts
    .filter((p) => p && !p.startsWith('self'))
    .map((p) => {
      let defaultVal = '';
      let main = p;
      const eqIdx = p.indexOf('=');
      if (eqIdx >= 0) {
        defaultVal = p.slice(eqIdx + 1).trim();
        main = p.slice(0, eqIdx).trim();
      }
      const colonIdx = main.indexOf(':');
      if (colonIdx >= 0) {
        return {
          name: main.slice(0, colonIdx).trim(),
          type: main.slice(colonIdx + 1).trim(),
          defaultVal,
        };
      }
      return { name: main.trim(), type: '', defaultVal };
    });

  return { parsedParams, returnType };
}

/**
 * Merge parsed signature params with @param doc descriptions so every parameter has name, type, defaultVal, and desc.
 */
export function mergeParams(parsedParams, docParams) {
  const docMap = new Map((docParams || []).map((p) => [p.name, p.desc]));
  if (parsedParams.length === 0) {
    return (docParams || []).map((p) => ({ name: p.name, type: '', defaultVal: '', desc: p.desc }));
  }
  return parsedParams.map((p) => {
    const explicit = docMap.get(p.name);
    const fallbackDesc = p.type
      ? `Input parameter of type \`${p.type}\`${p.defaultVal ? ` (default: \`${p.defaultVal}\`)` : ''}.`
      : 'Input parameter.';
    return {
      name: p.name,
      type: p.type,
      defaultVal: p.defaultVal,
      desc: explicit || fallbackDesc,
    };
  });
}

function sampleArgValue(p) {
  if (p.defaultVal) return p.defaultVal;
  const n = (p.name || '').toLowerCase();
  const t = (p.type || '').trim();
  if (t === 'AutogradEngine') return 'eng';
  if (t === 'Device') return 'deviceCpu()';
  if (t === 'Tensor') return n.includes('w') ? 'weight' : n.includes('b') ? 'bias' : 'x';
  if (t === 'ModelGraph') return 'graph';
  if (t === 'Bytes') return 'rawBytes';
  if (t === 'bool') return n.includes('causal') || n.includes('bias') || n.includes('grad') ? 'true' : 'false';
  if (t === 'str') {
    if (n.includes('path') || n.includes('file') || n.includes('dir')) return '"/tmp/model.upgraph"';
    if (n.includes('name') || n.includes('id')) return '"demo"';
    if (n.includes('url')) return '"https://huggingface.co"';
    return '"sample"';
  }
  if (t === 'int' || t === 'int32' || t === 'int64') {
    if (n.includes('seed')) return '42';
    if (n.includes('epoch')) return '10';
    if (n.includes('batch')) return '8';
    if (n.includes('dim') || n.includes('hidden') || n.includes('out') || n.includes('in')) return '8';
    if (n.includes('head')) return '4';
    if (n.includes('rank') || n === 'r') return '4';
    if (n.includes('group')) return '32';
    if (n.includes('axis')) return '-1';
    if (n.includes('k') || n.includes('kernel')) return '3';
    if (n.includes('stride')) return '1';
    if (n.includes('pad')) return '0';
    return '4';
  }
  if (t === 'float' || t === 'float32' || t === 'float64') {
    if (n.includes('lr')) return '0.001';
    if (n.includes('eps')) return '1e-5';
    if (n.includes('drop') || n.includes('prob') || n.includes('beta')) return '0.1';
    if (n.includes('temp')) return '0.8';
    if (n.includes('alpha') || n.includes('gamma') || n.includes('scale')) return '1.0';
    return '0.5';
  }
  if (t === 'List<int>') {
    if (n.includes('shape')) return '[2, 4]';
    if (n.includes('target') || n.includes('label') || n.includes('idx') || n.includes('token')) return '[0, 1]';
    return '[1, 2, 3, 4]';
  }
  if (t === 'List<float>') return '[0.1, 0.2, 0.3, 0.4]';
  if (t === 'List<str>') return '["a", "b"]';
  if (t === 'List<Tensor>') return '[x]';
  if (t.startsWith('List<')) return '[]';
  if (t.startsWith('Map<')) return '{}';
  if (t === 'Ptr') return 'bufPtr';
  return p.name || 'arg';
}

function formatMainBlock(importLine, bodyLines) {
  return `${importLine}\n\nfunc main() {\n${bodyLines.map((l) => `    ${l}`).join('\n')}\n}`;
}

/**
 * Generate a clean, idiomatic, signature-matched `up` usage snippet for any symbol lacking an explicit @example.
 */
export function buildSymbolExample(mod, sym) {
  if (sym.example && sym.example.trim()) return sym.example.trim();
  if (FEATURED_EXAMPLES[sym.id]) return FEATURED_EXAMPLES[sym.id];

  const isExt = sym.name.includes('.');
  const isNativeExt = sym.name.startsWith('extUpml');

  if (sym.kind === 'enum') {
    const variants = (sym.members || []).slice(0, 3).map((m) => `${sym.name}.${m.name}`);
    const first = variants[0] || `${sym.name}.Default`;
    const listComment = variants.length > 1 ? ` # also: ${variants.slice(1).join(', ')}` : '';
    return formatMainBlock(`import { ${sym.name} } from up.ml`, [
      `mode = ${first}${listComment}`,
      `print("selected:", mode)`,
    ]);
  }

  if (sym.kind === 'const') {
    return formatMainBlock(`import { ${sym.name} } from up.ml`, [`print("${sym.name} =", ${sym.name})`]);
  }

  if (sym.kind === 'class' || sym.kind === 'struct') {
    const initM = (sym.members || []).find((m) => m.name === 'init');
    const initParsed = initM ? parseSignatureTypes(initM.signature).parsedParams : [];
    const args = initParsed.map(sampleArgValue);
    const imports = new Set([sym.name]);
    const body = [];
    if (initParsed.some((p) => p.type === 'AutogradEngine')) {
      imports.add('AutogradEngine');
      imports.add('deviceCpu');
      body.push('eng = AutogradEngine(deviceCpu(), 42)');
    } else if (initParsed.some((p) => p.type === 'Device')) {
      imports.add('deviceCpu');
    }
    if (initParsed.some((p) => p.type === 'Tensor')) {
      imports.add('randn');
      if (args.includes('x')) body.push('x = randn([2, 4], 1)');
      if (args.includes('weight')) body.push('weight = randn([4, 4], 2, 0.5, true)');
      if (args.includes('bias')) body.push('bias = randn([4], 3, 0.1, true)');
    }
    if (initParsed.some((p) => p.type === 'ModelGraph')) {
      imports.add('ModelGraph');
      body.push('graph = ModelGraph("demo", 18)');
    }
    body.push(`obj = ${sym.name}(${args.join(', ')})`);
    const firstMethod = (sym.members || []).find(
      (m) => m.kind === 'method' && m.name !== 'init' && !m.name.startsWith('_')
    );
    if (firstMethod) {
      const mp = parseSignatureTypes(firstMethod.signature);
      const mArgs = mp.parsedParams.map(sampleArgValue);
      if (mp.parsedParams.some((p) => p.type === 'Tensor') && !body.some((s) => s.startsWith('x ='))) {
        imports.add('randn');
        body.unshift('x = randn([2, 4], 1)');
      }
      if (mp.parsedParams.some((p) => p.type === 'AutogradEngine') && !body.some((s) => s.startsWith('eng ='))) {
        imports.add('AutogradEngine');
        imports.add('deviceCpu');
        body.unshift('eng = AutogradEngine(deviceCpu(), 42)');
      }
      if (mp.returnType && mp.returnType !== 'nil') {
        body.push(`res = obj.${firstMethod.name}(${mArgs.join(', ')})`);
        body.push('print(res)');
      } else {
        body.push(`obj.${firstMethod.name}(${mArgs.join(', ')})`);
      }
    } else {
      body.push('print(obj)');
    }
    return formatMainBlock(`import { ${Array.from(imports).join(', ')} } from up.ml`, body);
  }

  if (isExt) {
    const dotIdx = sym.name.lastIndexOf('.');
    const recv = sym.name.slice(0, dotIdx);
    const meth = sym.name.slice(dotIdx + 1);
    const parsed = parseSignatureTypes(sym.signature);
    const args = parsed.parsedParams.map(sampleArgValue);
    if (recv === 'Tensor') {
      const body = ['x = randn([2, 4], 42, 0.5, true)'];
      if (args.includes('weight')) body.push('weight = randn([4, 4], 2, 0.5, true)');
      if (args.includes('bias')) body.push('bias = randn([4], 3, 0.1, true)');
      if (parsed.returnType && parsed.returnType !== 'nil') {
        body.push(`y = x.${meth}(${args.join(', ')})`);
        body.push('print(y.numel())');
      } else {
        body.push(`x.${meth}(${args.join(', ')})`);
      }
      return formatMainBlock('import { randn } from up.ml', body);
    }
    if (recv.startsWith('[')) {
      return formatMainBlock('import { Tensor } from up.ml', [
        'vals = [1.0, 2.0, 3.0, 4.0]',
        `t = vals.${meth}(${args.join(', ')})`,
        'print(t.numel())',
      ]);
    }
    return formatMainBlock(`import { ${recv} } from up.ml`, [
      `res = obj.${meth}(${args.join(', ')})`,
      'print(res)',
    ]);
  }

  const parsed = parseSignatureTypes(sym.signature);
  const args = parsed.parsedParams.map(sampleArgValue);
  if (isNativeExt) {
    return `# Low-level FFI binding invoked automatically by up.ml SIMD kernels\n# Signature: ${sym.signature}`;
  }
  const imports = new Set([sym.name]);
  const body = [];
  if (parsed.parsedParams.some((p) => p.type === 'AutogradEngine')) {
    imports.add('AutogradEngine');
    imports.add('deviceCpu');
    body.push('eng = AutogradEngine(deviceCpu(), 42)');
  } else if (parsed.parsedParams.some((p) => p.type === 'Device')) {
    imports.add('deviceCpu');
  }
  if (parsed.parsedParams.some((p) => p.type === 'Tensor')) {
    imports.add('randn');
    if (args.includes('x')) body.push('x = randn([2, 4], 1, 0.5, true)');
    if (args.includes('weight')) body.push('weight = randn([4, 4], 2, 0.5, true)');
    if (args.includes('bias')) body.push('bias = randn([4], 3, 0.1, true)');
  }
  if (parsed.parsedParams.some((p) => p.type === 'ModelGraph')) {
    imports.add('ModelGraph');
    body.push('graph = ModelGraph("demo", 18)');
  }
  if (parsed.returnType && parsed.returnType !== 'nil') {
    body.push(`out = ${sym.name}(${args.join(', ')})`);
    body.push('print(out)');
  } else {
    body.push(`${sym.name}(${args.join(', ')})`);
  }
  return formatMainBlock(`import { ${Array.from(imports).join(', ')} } from up.ml`, body);
}
