// Hand-crafted PyTorch-style reference groups, per-module quickstart demos,
// featured API examples, and signature-aware example/param generators for up.ml.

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
  'mod': `import { upMlVersion, deviceCpu, randn, Linear } from up.ml

print("up.ml version:", upMlVersion())
layer = Linear(4, 2)
y = layer.forward(randn([3, 4], 42))
print("output shape:", y.shape)`,

  'device': `import { deviceCpu, bestDevice, availableDevices, withDevice } from up.ml

dev = bestDevice()
print("Active backend:", dev.name(), "available:", len(availableDevices()))
withDevice(deviceCpu()) {
    print("Running inside CPU scope")
}`,

  'native-backend': `import { mlNativeAvailable, mlNativeBackendName, mlNativeMatmulF64 } from up.ml

print("SIMD backend:", mlNativeBackendName(), "enabled:", mlNativeAvailable())
a = [1.0, 2.0, 3.0, 4.0]
b = [5.0, 6.0, 7.0, 8.0]
c = mlNativeMatmulF64(a, b, 2, 2, 2)
print("2x2 matmul:", c)`,

  'tensor-core': `import { Tensor, deviceCpu } from up.ml

x = Tensor(-1, [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], true, deviceCpu())
print("shape:", x.shape, "numel:", x.numel(), "contiguous:", x.isContiguous)`,

  'tensor-index': `import { randn, tensorBroadcastShape, tensorTransposeView, tensorContiguous } from up.ml

x = randn([2, 3], 7)
t = tensorTransposeView(x, 0, 1)
c = tensorContiguous(t)
print("broadcast [2,1] + [1,3]:", tensorBroadcastShape([2, 1], [1, 3]))
print("transposed contiguous shape:", c.shape)`,

  'tensor-io': `import { randn, mlFormatShape, tensorToBytes, tensorFromBytes } from up.ml

x = randn([2, 4], 11)
raw = tensorToBytes(x)
restored = tensorFromBytes(raw)
print("shape:", mlFormatShape(restored.shape), "bytes:", len(raw))`,

  'tensor-bwd': `import { AutogradEngine, deviceCpu } from up.ml

eng = AutogradEngine(deviceCpu(), 42)
x = eng.makeTensor([2, 2], [1.0, -2.0, 3.0, 0.5], true)
y = eng.relu(x)
loss = eng.mean(y)
eng.backward(loss)
print("dLoss/dx:", x.grad)`,

  'tensor': `import { AutogradEngine, deviceCpu } from up.ml

eng = AutogradEngine(deviceCpu(), 42)
w = eng.randnTensor([4, 2], 0.2, true)
x = eng.makeTensor([2, 4], [1.0, 0.5, -0.2, 0.8, 0.3, -0.4, 0.9, 0.1], false)
loss = eng.mean(eng.matmul(x, w))
eng.backward(loss)
print("loss:", loss.item(), "grad len:", len(w.grad))`,

  'autograd-core': `import { randn, tensorFromList, noGradScope } from up.ml

x = tensorFromList([1.0, 2.0, 3.0, 4.0], [2, 2], true)
w = randn([2, 2], 42, true)
loss = x.matmul(w).mul(x).sum()
loss.backward()
print("x.grad:", x.grad)

noGradScope {
    pred = x.matmul(w)
    print("inference requiresGrad:", pred.requiresGrad)
}`,

  'autograd-ops': `import { randn, catTensors, stackTensors, geluTensor } from up.ml

a = randn([2, 4], 1, true)
b = randn([2, 4], 2, true)
joined = catTensors([a, b], 0)
act = geluTensor(joined)
print("cat + gelu shape:", act.shape)`,

  'autograd-reduce': `import { randn, softmaxTensor, layerNormTensor, sumTensor } from up.ml

x = randn([2, 6], 19, true)
probs = softmaxTensor(x, -1)
normed = layerNormTensor(x, 1e-5)
print("row0 sum:", sumTensor(probs, -1, false).data[0], "normed shape:", normed.shape)`,

  'autograd-bwd': `import { randn, gradCheck } from up.ml

x = randn([2, 3], 7, true)
ok = gradCheck(x, 1e-5, 1e-4) { t => t.mul(t).sum() }
print("finite-diff gradcheck passed:", ok)`,

  'autograd-bwd-nn': `import { randn, Conv2d } from up.ml

conv = Conv2d(1, 4, 3, 1, 1, true, 42)
x = randn([1, 1, 8, 8], 9, true)
loss = conv.forward(x).sum()
loss.backward()
print("conv weight grad len:", len(conv.weight.grad))`,

  'attention': `import { randn, flashSdpa, PagedKvCache } from up.ml

q = randn([1, 4, 8, 16], 1, true)
k = randn([1, 2, 8, 16], 2, true)   # GQA: 4 query heads, 2 KV heads
v = randn([1, 2, 8, 16], 3, true)
out = flashSdpa(q, k, v, true, 4, 0) # causal + block size 4
out.sum().backward()

cache = PagedKvCache(2, 16, 4, 32, 16)
print("FlashAttention out:", out.shape, "free KV blocks:", cache.freeBlockCount())`,

  'functional': `import { randn, fnLinear, fnLayerNorm, valueAndGrad } from up.ml

x = randn([2, 4], 10, true)
w = randn([3, 4], 11, true)
b = randn([3], 12, true)
y = fnLinear(x, w, b, true)
print("fnLinear shape:", y.shape)`,

  'lazy': `import { randn, LazyTensor, jitCompile } from up.ml

x = randn([4, 8], 5)
w = randn([8, 4], 6)
b = randn([4], 7)
fused = LazyTensor.fromTensor(x).matmul(LazyTensor.fromTensor(w)).addBiasRelu(LazyTensor.fromTensor(b))
out = fused.eval()
print("fused shape:", out.shape)`,

  'parallel': `import { randn, MlFlowPool } from up.ml

pool = MlFlowPool(4)
a = randn([16, 32], 1)
b = randn([32, 16], 2)
c = pool.parallelMatmul(a, b)
print("parallelMatmul shape:", c.shape)`,

  'reactive': `import { WatchScalar, MetricStream } from up.ml

lossWatch = WatchScalar("train/loss", 1.5)
stream = MetricStream("train/loss").ema(0.3)
lossWatch.update(0.82)
stream.push(1, 0.82)
print("latest:", lossWatch.get())`,

  'context': `import { MlRuntime, randn } from up.ml

rt = MlRuntime()
x = randn([2, 4], 3, true)
rt.noGradBlock {
    y = x.mul(x)
    print("inside noGradBlock requiresGrad:", y.requiresGrad)
}`,

  'nn-modules': `import { Linear, LayerNorm, Dropout, Sequential, randn } from up.ml

model = Sequential()
_ = model.add(Linear(16, 32, true, 1).asModule())
    .add(LayerNorm(32).asModule())
    .add(Dropout(0.1, 2).asModule())
    .add(Linear(32, 4, true, 3).asModule())

x = randn([2, 16], 42)
logits = model.infer(x) # zero-overhead eval + inferenceScope
print("logits shape:", logits.shape)`,

  'nn-conv': `import { Conv2d, MaxPool2d, AdaptiveAvgPool2d, randn } from up.ml

conv = Conv2d(1, 8, 3, 1, 1, true, 42)
pool = MaxPool2d(2, 2, 0)
gap = AdaptiveAvgPool2d(1, 1)
x = randn([2, 1, 16, 16], 7, true)
y = gap.forward(pool.forward(conv.forward(x)))
print("CNN feature shape:", y.shape)`,

  'nn-transformer': `import { MultiheadAttention, SwiGLU, TransformerEncoderLayer, randn } from up.ml

enc = TransformerEncoderLayer(32, 4, 64, 0.0, 42)
x = randn([2, 8, 32], 11, true)
out = enc.forward(x)
print("TransformerEncoderLayer out:", out.shape)`,

  'losses-v2': `import { randn, CrossEntropyLoss, FocalLoss, HuberLoss } from up.ml

logits = randn([4, 5], 12, true)
targets = [0, 2, 4, 1]
ce = CrossEntropyLoss(0.05)
focal = FocalLoss(2.0, 0.25)
print("CE:", ce.forward(logits, targets).item(), "Focal:", focal.forward(logits, targets).item())`,

  'dataloader': `import { randn, datasetFromTensors, BatchDataLoader, DistributedSampler } from up.ml

x = randn([32, 8], 1)
y = randn([32, 1], 2)
ds = datasetFromTensors(x, y)
loader = BatchDataLoader(ds, 8, true, false, 42, 2)
batches = loader.collectEpoch(0)
print("epoch batches:", len(batches), "batch0 x:", batches[0].inputs.shape)`,

  'amp': `import { randn, castTensorFp16, AmpGradScaler, gradCheckpoint, Linear } from up.ml

layer = Linear(8, 8, true, 1)
x = randn([4, 8], 2, true)
y = gradCheckpoint([x]) { ins => layer.forward(ins[0]).relu() }
scaler = AmpGradScaler(1024.0, 2.0, 0.5, 100)
scaledLoss = scaler.scale(y.sum())
scaledLoss.backward()
print("fp16 cast shape:", castTensorFp16(y).shape, "scaler:", scaler.getScale())`,

  'quant': `import { randn, quantizeInt8PerChannel, quantizeQ40, evaluateQuantizationQuality } from up.ml

w = randn([16, 32], 42)
x = randn([4, 32], 7)
q8 = quantizeInt8PerChannel(w)
q4 = quantizeQ40(w, 32)
report = evaluateQuantizationQuality(w, q8.dequantize())
print("INT8 cosine sim:", report.cosineSimilarity, "SQNR dB:", report.sqnrDb, "Q4 blocks:", len(q4.scales))`,

  'optim-v2': `import { Linear, AdamW, OneCycleLR, randn } from up.ml

fc = Linear(8, 4, true, 1)
opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
sched = OneCycleLR(1e-2, 100, 0.3, 25.0, 1000.0)
loss = fc.forward(randn([4, 8], 2)).sum()
opt.zeroGrad()
loss.backward()
opt.setLr(sched.lrAt(0))
opt.step()`,

  'nn': `import { AutogradEngine, deviceCpu, LinearLayer, SimpleCnn } from up.ml

eng = AutogradEngine(deviceCpu(), 42)
cnn = SimpleCnn(eng, 1, 8, 8, 4)
logits = cnn.forward(eng, eng.randnTensor([1, 8, 8], 0.5, false))
print("SimpleCnn logits:", logits.data)`,

  'optim': `import { AutogradEngine, deviceCpu, LinearLayer, AdamWOptimizer, clipGradNorm } from up.ml

eng = AutogradEngine(deviceCpu(), 42)
fc = LinearLayer(eng, 4, 2)
opt = AdamWOptimizer(fc.params(), 0.01, 0.9, 0.999, 1e-8, 0.01)
loss = eng.mean(fc.forward(eng, eng.randnTensor([2, 4], 0.5, false)))
eng.backward(loss)
_ = clipGradNorm(fc.params(), 1.0)
opt.step()`,

  'training': `import { Linear, EarlyStopping, ModelEma } from up.ml

fc = Linear(8, 4, true, 1)
ema = ModelEma(fc.parameters(), 0.999)
es = EarlyStopping(5, 1e-4)
ema.update(fc.parameters())
print("should stop:", es.step(0.42))`,

  'llm': `import { llamaTinyConfig, LlamaModel } from up.ml

cfg = llamaTinyConfig(256)
model = LlamaModel(cfg, 42)
tokens = model.generate([1, 42, 17], 6, 0.7, 16, 42)
print("Generated tokens:", tokens)`,

  'weights': `import { randn, encodeSafetensors, decodeSafetensors } from up.ml

tensors = {"fc.weight": randn([4, 8], 1)}
raw = encodeSafetensors(tensors)
loaded = decodeSafetensors(raw)
print("Safetensors bytes:", len(raw), "keys:", len(loaded))`,

  'hub': `import { hubResolveSource } from up.ml

src = hubResolveSource("hf://Qwen/Qwen3-0.6B")
print("Hub source:", src)`,

  'hub-huggingface': `import { hfRepoUrl, hfResolveFileUrl } from up.ml

url = hfResolveFileUrl("Qwen/Qwen3-0.6B", "config.json", "main")
print("HF URL:", url)`,

  'hub-kaggle': `import { kaggleParseHandle } from up.ml

parsed = kaggleParseHandle("google/gemma-3/pyTorch/gemma-3-1b-it")
print("Kaggle model:", parsed.owner, parsed.modelSlug)`,

  'finetune': `import { AutogradEngine, deviceCpu, LoRALinear, dpoLoss } from up.ml

eng = AutogradEngine(deviceCpu(), 42)
baseW = eng.randnTensor([16, 16], 0.1, false)
lora = LoRALinear(eng, baseW, 4, 8.0)
out = lora.forward(eng, eng.randnTensor([2, 16], 0.5, false))
print("LoRA out:", out.shape, "DPO loss:", dpoLoss(1.2, 0.4, 0.9, 0.5, 0.1))`,

  'regression': `import { LinearRegression, KMeans, PCA } from up.ml

lr = LinearRegression(0.01, 0.0)
lr.fit([[1.0], [2.0], [3.0], [4.0]], [3.0, 5.0, 7.0, 9.0], 0.05, 200)
print("Predicted x=5:", lr.predict([[5.0]])[0])`,

  'rl-envs': `import { CartPoleEnv, ReplayBuffer, computeGae } from up.ml

env = CartPoleEnv(42)
obs = env.reset()
step = env.step(1)
adv = computeGae([1.0, 1.0, 0.0], [0.5, 0.6, 0.4, 0.0], [false, false, true], 0.99, 0.95)
print("obs dim:", len(obs), "reward:", step.reward, "GAE:", adv)`,

  'rl': `import { CartPoleEnv, PpoAgent } from up.ml

env = CartPoleEnv(7)
agent = PpoAgent(4, 2, 16, 0.003, 0.2, 0.99, 7)
obs = env.reset()
action = agent.selectAction(obs)
print("PPO selected action:", action)`,

  'distributed': `import { ProcessGroup, DeviceMesh3D } from up.ml

pg = ProcessGroup(4, 0)
mesh = DeviceMesh3D(2, 2, 2)
reduced = pg.allReduceMean([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
print("AllReduce mean:", reduced, "mesh worldSize:", mesh.worldSize())`,

  'hpo': `import { SearchSpace, TpeSampler, MedianPruner } from up.ml

space = SearchSpace()
_ = space.addFloat("lr", 1e-4, 1e-1, true).addInt("hidden", 16, 128)
sampler = TpeSampler(42)
trial = sampler.suggest(space, [])
print("Suggested hyperparams:", trial)`,

  'viz': `import { sparkline, asciiLineChart, confusionMatrix } from up.ml

losses = [1.42, 0.95, 0.64, 0.41, 0.25, 0.14]
print("Loss sparkline:", sparkline(losses))
print(asciiLineChart(losses, 36, 6, "Training Loss"))`,

  'serving': `import { randn, quantizeLinearInt8, EdgeServingEngine } from up.ml

w = randn([8, 16], 42)
q = quantizeLinearInt8(w)
srv = EdgeServingEngine("upml-tiny-int8", 4)
print("INT8 scale:", q.scale, "serving model:", srv.modelName)`,

  'graph-ir': `import { ModelGraph, GraphOp } from up.ml

g = ModelGraph("tiny-mlp", 1)
_ = g.addInput("x", [1, 4]).addOutput("y", [1, 2])
print("Graph:", g.name, "inputs:", len(g.inputs))`,

  'graph-codec': `import { ModelGraph, encodeUpGraph, decodeUpGraph } from up.ml

g = ModelGraph("edge-net", 1)
_ = g.addInput("x", [1, 8]).addOutput("y", [1, 4])
bytes = encodeUpGraph(g)
restored = decodeUpGraph(bytes)
print("UPGR bytes:", len(bytes), "restored:", restored.name)`,

  'graph-opt': `import { ModelGraph, optimizeModelGraph, GraphInferenceSession } from up.ml

g = ModelGraph("opt-net", 1)
_ = g.addInput("x", [1, 4]).addOutput("y", [1, 4])
opt = optimizeModelGraph(g)
print("Optimized nodes:", len(opt.nodes))`,

  'onnx': `import { Linear, buildOnnxMlpNormGraph, exportToOnnxBytes, importFromOnnxBytes, onnxSupportedOps } from up.ml

fc1 = Linear(4, 8, true, 1)
fc2 = Linear(8, 2, true, 2)
graph = buildOnnxMlpNormGraph(fc1, fc2, 2)
raw = exportToOnnxBytes(graph)
imported = importFromOnnxBytes(raw)
print("ONNX ops:", len(onnxSupportedOps()), "protobuf bytes:", len(raw), "nodes:", len(imported.nodes))`,

  'onnx-codec': `import { ModelGraph, exportToOnnxBytes, importFromOnnxBytes } from up.ml

g = ModelGraph("onnx-demo", 1)
_ = g.addInput("x", [1, 4]).addOutput("y", [1, 4])
proto = exportToOnnxBytes(g)
back = importFromOnnxBytes(proto)
print("ONNX IR round-trip bytes:", len(proto), "name:", back.name)`,

  'checkpoint': `import { Linear, AdamW, CheckpointBundle, CheckpointManager } from up.ml

fc = Linear(4, 2, true, 1)
opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
bundle = CheckpointBundle(10, 0.12, 1e-3, 42)
print("Checkpoint step:", bundle.step, "loss:", bundle.loss)`,

  'tracking': `import { ExperimentTracker } from up.ml

tracker = ExperimentTracker("run-001", "/tmp/upml-runs")
tracker.logParam("lr", "0.001")
tracker.logMetric("loss", 0.24, 10)
print("Logged metrics for run-001")`,

  'artifacts': `import { ModelCard, ModelArtifact } from up.ml

card = ModelCard("mnist-cnn", "1.0.0", "Apache-2.0", "28x28 INT8 digit classifier")
print("Artifact card:", card.name, card.version)`,

  'web-demos-classical': `import { mlDemoLinearRegression, mlDemoKMeans } from up.ml

lr = mlDemoLinearRegression(0.15, 2.5)
km = mlDemoKMeans(3, 1.0)
print("LR pred:", lr[0], "KMeans inertia:", km[0])`,

  'web-demos-nn': `import { mlDemoMlpXor, mlDemoSimpleCnn, mlDemoCnnPreset } from up.ml

xorRes = mlDemoMlpXor(60, 0.08, -0.8, 0.8)
cnnRes = mlDemoSimpleCnn(mlDemoCnnPreset(2))
print("XOR prob:", xorRes[0], "CNN class:", cnnRes[0])`,

  'web-demos-llm': `import { mlDemoLlmGenerate, mlDemoPeftAdaptersLive } from up.ml

llm = mlDemoLlmGenerate(0, 4, 0.7, 1)
peft = mlDemoPeftAdaptersLive(4, 15, 1.0)
print("LLM tokens:", len(llm), "PEFT metrics:", len(peft))`,

  'web-demos': `import { webDemoInfo, webDemoMlpXor, WebCnnSession } from up.ml

print("Runtime:", webDemoInfo())
sess = WebCnnSession(101)
_ = sess.trainEpochs(12)
pred = sess.predict(webDemoCnnPreset(0))
print("Predicted class:", pred[0])`,
};

export const FEATURED_EXAMPLES = {
  'tensor-core.Tensor': `import { Tensor, deviceCpu } from up.ml

x = Tensor(-1, [2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], true, deviceCpu())
print("shape:", x.shape, "numel:", x.numel())`,

  'tensor.AutogradEngine': `import { AutogradEngine, deviceCpu } from up.ml

eng = AutogradEngine(deviceCpu(), 42)
a = eng.makeTensor([2, 2], [1.0, 2.0, 3.0, 4.0], true)
b = eng.makeTensor([2, 2], [0.5, -0.5, 1.0, 2.0], true)
loss = eng.mean(eng.matmul(a, b))
eng.backward(loss)
print("loss:", loss.item(), "da:", a.grad)`,

  'autograd-core.randn': `import { randn } from up.ml

x = randn([4, 8], 42, true)
print("shape:", x.shape, "requiresGrad:", x.requiresGrad)`,

  'autograd-core.noGradScope': `import { randn, noGradScope } from up.ml

w = randn([4, 4], 1, true)
noGradScope {
    y = w.matmul(w)
    print("tracked:", y.requiresGrad) # false
}`,

  'attention.flashSdpa': `import { randn, flashSdpa } from up.ml

q = randn([1, 4, 16, 32], 1, true)
k = randn([1, 2, 16, 32], 2, true)  # Grouped-Query Attention (2:1)
v = randn([1, 2, 16, 32], 3, true)
out = flashSdpa(q, k, v, true, 8, 0) # causal, blockSize=8
out.sum().backward()
print("out:", out.shape, "dq len:", len(q.grad))`,

  'attention.PagedKvCache': `import { PagedKvCache } from up.ml

cache = PagedKvCache(2, 16, 4, 16, 8)
seqId = cache.createSequence()
cache.appendToken(seqId, listFill(32, 0.1), listFill(32, 0.2))
print("seq tokens:", cache.seqLength(seqId), "free blocks:", cache.freeBlockCount())`,

  'nn-modules.Linear': `import { Linear, randn } from up.ml

fc = Linear(16, 8, true, 42)
x = randn([4, 16], 1, true)
y = fc.forward(x)
y.sum().backward()
print("y shape:", y.shape, "weight grad len:", len(fc.weight.grad))`,

  'nn-modules.Sequential': `import { Sequential, Linear, LayerNorm, Dropout, randn } from up.ml

net = Sequential()
_ = net.add(Linear(8, 16, true, 1).asModule())
    .add(LayerNorm(16).asModule())
    .add(Dropout(0.1, 2).asModule())
    .add(Linear(16, 2, true, 3).asModule())

logits = net.infer(randn([3, 8], 9))
print("logits shape:", logits.shape)`,

  'nn-conv.Conv2d': `import { Conv2d, randn } from up.ml

conv = Conv2d(3, 16, 3, 1, 1, true, 42)
img = randn([2, 3, 28, 28], 7, true)
feat = conv.forward(img)
print("feature map shape:", feat.shape) # [2, 16, 28, 28]`,

  'nn-conv.Conv1d': `import { Conv1d, randn } from up.ml

conv = Conv1d(8, 16, 3, 1, 1, true, 42)
seq = randn([2, 8, 32], 5, true)
out = conv.forward(seq)
print("Conv1d out:", out.shape) # [2, 16, 32]`,

  'nn-conv.ConvTranspose2d': `import { ConvTranspose2d, randn } from up.ml

up = ConvTranspose2d(16, 8, 4, 2, 1, true, 42)
feat = randn([1, 16, 7, 7], 3, true)
out = up.forward(feat)
print("upsampled shape:", out.shape) # [1, 8, 14, 14]`,

  'nn-transformer.MultiheadAttention': `import { MultiheadAttention, randn } from up.ml

mha = MultiheadAttention(32, 4, 42)
x = randn([2, 8, 32], 1, true)
out = mha.forward(x, x, x, true)
print("MHA out:", out.shape)`,

  'losses-v2.CrossEntropyLoss': `import { CrossEntropyLoss, randn } from up.ml

criterion = CrossEntropyLoss(0.1) # label smoothing = 0.1
logits = randn([4, 10], 7, true)
loss = criterion.forward(logits, [3, 0, 9, 2])
loss.backward()
print("CE loss:", loss.item())`,

  'losses-v2.FocalLoss': `import { FocalLoss, randn } from up.ml

criterion = FocalLoss(2.0, 0.25)
logits = randn([4, 5], 11, true)
loss = criterion.forward(logits, [0, 1, 4, 2])
loss.backward()
print("Focal loss:", loss.item())`,

  'losses-v2.CTCLoss': `import { CTCLoss, randn } from up.ml

ctc = CTCLoss(0) # blank index = 0
logProbs = randn([6, 1, 5], 4, true).logSoftmax(-1)
loss = ctc.forward(logProbs, [1, 2, 3], [6], [3])
loss.backward()
print("CTC loss:", loss.item())`,

  'dataloader.BatchDataLoader': `import { randn, datasetFromTensors, BatchDataLoader } from up.ml

ds = datasetFromTensors(randn([40, 12], 1), randn([40, 2], 2))
loader = BatchDataLoader(ds, 8, true, true, 42, 2)
for batch in loader.collectEpoch(0) {
    print("batch X:", batch.inputs.shape, "Y:", batch.targets.shape)
}`,

  'amp.AmpGradScaler': `import { Linear, AdamW, AmpGradScaler, randn } from up.ml

fc = Linear(8, 4, true, 1)
opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
scaler = AmpGradScaler(512.0, 2.0, 0.5, 50)
loss = fc.forward(randn([4, 8], 2)).sum()
opt.zeroGrad()
scaler.scale(loss).backward()
stepped = scaler.stepAdamW(opt, fc.parameters())
scaler.update()
print("stepped:", stepped, "new scale:", scaler.getScale())`,

  'amp.gradCheckpoint': `import { Linear, gradCheckpoint, randn } from up.ml

fc = Linear(8, 8, true, 1)
x = randn([4, 8], 2, true)
y = gradCheckpoint([x]) { ins => fc.forward(ins[0]).relu() }
y.sum().backward()
print("recomputed grad norm:", len(x.grad))`,

  'quant.quantizeInt8PerChannel': `import { randn, quantizeInt8PerChannel, int8LinearForward } from up.ml

w = randn([16, 32], 42)
x = randn([4, 32], 7)
qw = quantizeInt8PerChannel(w)
y = int8LinearForward(x, qw, listFill(16, 0.0), false)
print("INT8 output shape:", y.shape)`,

  'quant.quantizeQ40': `import { randn, quantizeQ40 } from up.ml

w = randn([16, 64], 42)
q4 = quantizeQ40(w, 32)
approx = q4.dequantize()
print("Q4_0 packed bytes:", len(q4.packed), "restored shape:", approx.shape)`,

  'optim-v2.AdamW': `import { Linear, AdamW, randn } from up.ml

fc = Linear(8, 4, true, 1)
opt = AdamW(fc.parameters(), 1e-3, 0.9, 0.999, 1e-8, 0.01)
for _ in range(5) {
    opt.zeroGrad()
    loss = fc.forward(randn([4, 8], 2)).sum()
    loss.backward()
    opt.step()
}`,

  'optim-v2.OneCycleLR': `import { OneCycleLR } from up.ml

sched = OneCycleLR(0.01, 100, 0.3, 25.0, 1000.0)
print("step 0:", sched.lrAt(0), "peak step 30:", sched.lrAt(30), "end:", sched.lrAt(99))`,

  'llm.LlamaModel': `import { llamaTinyConfig, LlamaModel } from up.ml

cfg = llamaTinyConfig(256)
model = LlamaModel(cfg, 42)
outIds = model.generate([1, 12, 34], 8, 0.8, 20, 42)
print("generated:", outIds)`,

  'onnx.buildOnnxMlpNormGraph': `import { Linear, buildOnnxMlpNormGraph, exportToOnnxBytes } from up.ml

fc1 = Linear(4, 8, true, 1)
fc2 = Linear(8, 3, true, 2)
g = buildOnnxMlpNormGraph(fc1, fc2, 2)
onnxBytes = exportToOnnxBytes(g)
print("Exported ONNX OpSet 18 bytes:", len(onnxBytes))`,
};

/**
 * Parse a `func name(a: Type = def, b: Type2) -> RetType` signature into structured params & returnType.
 */
export function parseSignatureTypes(signature) {
  const openIdx = signature.indexOf('(');
  if (openIdx < 0) return { parsedParams: [], returnType: '' };

  // Find matching closing paren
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

  // Split params at top-level commas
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
    return `import { ${sym.name} } from up.ml\n\nmode = ${first}${listComment}\nprint("selected:", mode)`;
  }

  if (sym.kind === 'const') {
    return `import { ${sym.name} } from up.ml\n\nprint("${sym.name} =", ${sym.name})`;
  }

  if (sym.kind === 'class' || sym.kind === 'struct') {
    const initM = (sym.members || []).find((m) => m.name === 'init');
    const initParsed = initM ? parseSignatureTypes(initM.signature).parsedParams : [];
    const args = initParsed.map(sampleArgValue);
    const imports = new Set([sym.name]);
    const setup = [];
    if (initParsed.some((p) => p.type === 'AutogradEngine')) {
      imports.add('AutogradEngine');
      imports.add('deviceCpu');
      setup.push('eng = AutogradEngine(deviceCpu(), 42)');
    } else if (initParsed.some((p) => p.type === 'Device')) {
      imports.add('deviceCpu');
    }
    if (initParsed.some((p) => p.type === 'Tensor')) {
      imports.add('randn');
      if (args.includes('x')) setup.push('x = randn([2, 4], 1)');
      if (args.includes('weight')) setup.push('weight = randn([4, 4], 2, true)');
      if (args.includes('bias')) setup.push('bias = randn([4], 3, true)');
    }
    if (initParsed.some((p) => p.type === 'ModelGraph')) {
      imports.add('ModelGraph');
      setup.push('graph = ModelGraph("demo", 1)');
    }
    const instLine = `obj = ${sym.name}(${args.join(', ')})`;
    const firstMethod = (sym.members || []).find(
      (m) => m.kind === 'method' && m.name !== 'init' && !m.name.startsWith('_')
    );
    const lines = [`import { ${Array.from(imports).join(', ')} } from up.ml`, ''];
    if (setup.length) lines.push(...setup);
    lines.push(instLine);
    if (firstMethod) {
      const mp = parseSignatureTypes(firstMethod.signature);
      const mArgs = mp.parsedParams.map(sampleArgValue);
      if (mp.parsedParams.some((p) => p.type === 'Tensor') && !setup.some((s) => s.startsWith('x ='))) {
        lines.splice(2, 0, 'x = randn([2, 4], 1)');
        if (!imports.has('randn')) lines[0] = `import { ${Array.from(imports).join(', ')}, randn } from up.ml`;
      }
      if (mp.parsedParams.some((p) => p.type === 'AutogradEngine') && !setup.some((s) => s.startsWith('eng ='))) {
        lines.splice(2, 0, 'eng = AutogradEngine(deviceCpu(), 42)');
        if (!imports.has('AutogradEngine')) lines[0] = `import { ${Array.from(imports).join(', ')}, AutogradEngine, deviceCpu } from up.ml`;
      }
      if (mp.returnType && mp.returnType !== 'nil') {
        lines.push(`res = obj.${firstMethod.name}(${mArgs.join(', ')})`);
        lines.push('print(res)');
      } else {
        lines.push(`obj.${firstMethod.name}(${mArgs.join(', ')})`);
      }
    } else {
      lines.push('print(obj)');
    }
    return lines.join('\n');
  }

  // Extension method (e.g. Tensor.matmul or [float].toTensor)
  if (isExt) {
    const dotIdx = sym.name.lastIndexOf('.');
    const recv = sym.name.slice(0, dotIdx);
    const meth = sym.name.slice(dotIdx + 1);
    const parsed = parseSignatureTypes(sym.signature);
    const args = parsed.parsedParams.map(sampleArgValue);
    if (recv === 'Tensor') {
      const setup = ['x = randn([2, 4], 42, true)'];
      if (args.includes('weight')) setup.push('weight = randn([4, 4], 2, true)');
      if (args.includes('bias')) setup.push('bias = randn([4], 3, true)');
      const call = parsed.returnType && parsed.returnType !== 'nil'
        ? `y = x.${meth}(${args.join(', ')})\nprint(y)`
        : `x.${meth}(${args.join(', ')})`;
      return `import { randn } from up.ml\n\n${setup.join('\n')}\n${call}`;
    }
    if (recv.startsWith('[')) {
      return `import { Tensor } from up.ml\n\nvals = [1.0, 2.0, 3.0, 4.0]\nt = vals.${meth}(${args.join(', ')})\nprint(t.shape)`;
    }
    return `import { ${recv} } from up.ml\n\nres = obj.${meth}(${args.join(', ')})\nprint(res)`;
  }

  // Regular top-level function
  const parsed = parseSignatureTypes(sym.signature);
  const args = parsed.parsedParams.map(sampleArgValue);
  if (isNativeExt) {
    return `# Low-level FFI binding invoked automatically by up.ml SIMD kernels\n# Signature: ${sym.signature}`;
  }
  const imports = new Set([sym.name]);
  const setup = [];
  if (parsed.parsedParams.some((p) => p.type === 'AutogradEngine')) {
    imports.add('AutogradEngine');
    imports.add('deviceCpu');
    setup.push('eng = AutogradEngine(deviceCpu(), 42)');
  } else if (parsed.parsedParams.some((p) => p.type === 'Device')) {
    imports.add('deviceCpu');
  }
  if (parsed.parsedParams.some((p) => p.type === 'Tensor')) {
    imports.add('randn');
    if (args.includes('x')) setup.push('x = randn([2, 4], 1, true)');
    if (args.includes('weight')) setup.push('weight = randn([4, 4], 2, true)');
    if (args.includes('bias')) setup.push('bias = randn([4], 3, true)');
  }
  if (parsed.parsedParams.some((p) => p.type === 'ModelGraph')) {
    imports.add('ModelGraph');
    setup.push('graph = ModelGraph("demo", 1)');
  }
  const lines = [`import { ${Array.from(imports).join(', ')} } from up.ml`, ''];
  if (setup.length) lines.push(...setup);
  if (parsed.returnType && parsed.returnType !== 'nil') {
    lines.push(`out = ${sym.name}(${args.join(', ')})`);
    lines.push('print(out)');
  } else {
    lines.push(`${sym.name}(${args.join(', ')})`);
  }
  return lines.join('\n');
}
