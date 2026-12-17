# Native Model Graph (.upgraph) and Bidirectional ONNX Conversion

This guide explains how to define, optimize, compress, export, and execute standalone computation graphs in `up.ml`. It covers the native `.upgraph` (`UPGR v1`) binary container, operator fusion passes, adaptive weight compression, and bidirectional ONNX Protobuf (IR v9, Opset 18) conversion.

## Format Capabilities

Standard interchange formats such as ONNX Protobuf and Safetensors with external JSON store uncompressed FP32 inference snapshots. The `.upgraph` container extends both storage efficiency and graph expressivity in a single verified binary file.

| Capability | `.upgraph` (`UPGR v1`) | ONNX Protobuf (IR v9) | Safetensors + JSON |
| --- | --- | --- | --- |
| String and symbol interning (varint IDs) | Yes | No | No |
| Adaptive FP16, BF16, INT8, INT4, Sparse CSR, and Delta RLE | Yes (up to 7.76x smaller) | Manual QDQ nodes | F32, F16, and BF16 only |
| Symbolic dynamic dimensions (`batch`, `seq_len`) | Yes | Yes | No |
| Structured control-flow subgraphs (`If`, `Loop`, `Scan`) | Yes | Limited | No |
| Native fused operators (`FusedLinearBiasAct`, `FusedResidualRMSNorm`) | Yes | Custom domains required | No |
| Embedded training metadata (loss, optimizer, LR, LoRA rank) | Yes | No | External string map |
| Built-in FNV-64a integrity checksum trailer | Yes | No | No |

## Measured Compression and Expressivity

Running `up run -O3 examples/13_inference_and_graph_export/main.up` on a 3 layer classifier produces the following chart and measurements:

<p align="center">
  <img src="../../examples/13_inference_and_graph_export/graph_formats_dark.svg#gh-dark-mode-only" width="640" alt=".upgraph vs ONNX vs Safetensors compression chart" />
  <img src="../../examples/13_inference_and_graph_export/graph_formats_light.svg#gh-light-mode-only" width="640" alt=".upgraph vs ONNX vs Safetensors compression chart" />
</p>

```text
nodes_before_opt=6 nodes_after_fusion=3
onnx_bytes=75239 safetensors_json_bytes=76192
upgraph_lossless_bytes=74048 (1.02x vs ONNX)
upgraph_fp16_bytes=37713 (2.00x vs ONNX)
upgraph_int8_bytes=19029 (3.95x vs ONNX)
upgraph_int4_bytes=9697 (7.76x vs ONNX)
parity_max_diff_upgraph=0.002816 parity_max_diff_onnx=0.000001
expressivity_score_upgraph=76 vs_onnx=52
```

## Building, Fusing, Exporting, and Running Inference

The snippet below constructs a symbolic-shape graph, fuses `MatMul`, `Add`, and `Gelu` into a single `FusedLinearBiasAct` operator, writes both `.upgraph` (FP16) and standard `.onnx`, reloads the `.upgraph` archive into `GraphInferenceSession`, and executes a zero-tape forward pass.

```up
import { GraphDType, GraphNode, ModelGraph, loadInferenceSession, optimizeModelGraph, saveOnnx, saveUpGraph } from up.ml
import file

func main() {
    g = ModelGraph("edge_classifier", 18)
    _ = g.addInput("x", GraphDType.F32, [-1, 4], ["batch", ""])
    _ = g.addOutput("y", GraphDType.F32, [-1, 2], ["batch", ""])
    _ = g.addWeight("w", [4, 2], [0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3])
    _ = g.addWeight("b", [2], [0.05, -0.05])
    _ = g.addNode(GraphNode("mm", "MatMul", ["x", "w"], ["h"]))
    _ = g.addNode(GraphNode("ad", "Add", ["h", "b"], ["hb"]))
    _ = g.addNode(GraphNode("ac", "Gelu", ["hb"], ["y"]))

    gOpt = optimizeModelGraph(g, "fp16")
    upPath = file.tempDir() + "/edge_classifier.upgraph"
    onnxPath = file.tempDir() + "/edge_classifier.onnx"
    nUp = saveUpGraph(upPath, gOpt)
    nOnnx = saveOnnx(onnxPath, gOpt)

    sess = loadInferenceSession(upPath)
    feed = Map<str, List<float>>()
    feed["x"] = [0.5, -0.2, 0.8, 0.1]
    out = sess.run(feed)["y"]
    print("fused_nodes=" + str(len(gOpt.nodes)) + " upgraph_bytes=" + str(nUp) + " onnx_bytes=" + str(nOnnx) + " y0=" + formatFloat(out[0], 4))
    _ = file.remove(upPath)
    _ = file.remove(onnxPath)
}
```

Expected output:

```text
fused_nodes=1 upgraph_bytes=168 onnx_bytes=395 y0=0.2586
```

## Automatic ONNX Lowering and Round-Trip Import

When `saveOnnx()` writes an optimized `ModelGraph`, `lowerNodeToStandardOnnx()` expands fused `up.ml` operators back into standard ONNX Opset 18 nodes (`Gemm`, `Gelu`, `Sigmoid` + `Mul` for SiLU, and `Add` + `RMSNormalization`) so standard ONNX engines can execute the file directly. Calling `loadOnnx()` parses external `.onnx` binaries back into a `ModelGraph` ready for re-optimization or `.upgraph` compression.
