# 13: Native .upgraph Fusion, Compression & ONNX Export

Fuses a 6-node graph into 3 FusedLinearBiasAct/RMSNorm ops, exports .upgraph (up to 7.76x smaller than ONNX) and ONNX IR v9, and runs zero-tape GraphInferenceSession.

## Core Code

```up
import file
import { GraphDType, GraphInferenceSession, GraphNode, ModelGraph, loadInferenceSession, loadOnnx, optimizeModelGraph, saveOnnx, saveUpGraph } from up.ml

func main() {
    g = ModelGraph("edge_mlp", 18)
    _ = g.addInput("x", GraphDType.F32, [-1, 4], ["batch", ""])
    _ = g.addOutput("logits", GraphDType.F32, [-1, 2], ["batch", ""])
    _ = g.addWeight("w", [4, 2], [0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3])
    _ = g.addWeight("b", [2], [0.05, -0.05])
    _ = g.addNode(GraphNode("mm", "MatMul", ["x", "w"], ["h"]))
    _ = g.addNode(GraphNode("ad", "Add", ["h", "b"], ["hb"]))
    _ = g.addNode(GraphNode("ac", "Gelu", ["hb"], ["logits"]))

    gOpt = optimizeModelGraph(g, "fp16")
    upPath = file.tempDir() + "/snip13.upgraph"
    onnxPath = file.tempDir() + "/snip13.onnx"
    _ = saveUpGraph(upPath, gOpt)
    _ = saveOnnx(onnxPath, gOpt)

    feed = Map<str, List<float>>()
    feed["x"] = [0.5, -0.2, 0.8, 0.1]
    yUp   = loadInferenceSession(upPath).run(feed)["logits"]
    yOnnx = GraphInferenceSession(loadOnnx(onnxPath)).run(feed)["logits"]
    print("fused=" + str(len(gOpt.nodes)) + " up0=" + formatFloat(yUp[0], 4) + " onnx0=" + formatFloat(yOnnx[0], 4))
}
```

## Run

```bash
up run -O3 examples/13_inference_and_graph_export/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_light.svg">
  <img src="./termrec_dark.svg" width="680" alt="Native .upgraph Fusion, Compression & ONNX Export terminal recording">
</picture>

## Execution & Inference Output

Zero-tape .upgraph session and ONNX round-trip both predict class 0 (ONNX parity max_diff=0.000001, 7.76x INT4 compression).

```text
nodes_before_opt=6 nodes_after_fusion=3
onnx_bytes=75239 safetensors_json_bytes=76192
upgraph_lossless_bytes=74048 (1.02x vs ONNX)
upgraph_fp16_bytes=37713 (2.00x vs ONNX)
upgraph_int8_bytes=19029 (3.95x vs ONNX)
upgraph_int4_bytes=9697 (7.76x vs ONNX)
infer x[0..2]=[0.00, 0.10, 0.19] -> upgraph_class=0 (logit=0.0233) onnx_class=0 (logit=0.0228)
parity_max_diff_upgraph=0.002816 parity_max_diff_onnx=0.000001
expressivity_score_upgraph=76 vs_onnx=52
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./graph_formats_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./graph_formats_light.svg">
  <img src="./graph_formats_dark.svg" width="640" alt="Native .upgraph Fusion, Compression & ONNX Export up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
