# Native Model Graph (.upgraph) and Bidirectional ONNX Conversion

`up.ml` ships a first-class computation graph format (`.upgraph`, binary container `UPGR v1`) alongside a pure-`up` bidirectional ONNX Protobuf codec (IR v9, Opset 18). You can optimize, quantize, export, reload, and run standalone inference without Python or external C libraries.

## Why `.upgraph` Beats Static Formats

Standard model exchange formats like ONNX Protobuf and Safetensors + JSON were designed primarily for flat, uncompressed FP32 inference snapshots. `.upgraph` improves on both **compression efficiency** and **graph expressivity**:

| Capability | `.upgraph` (`UPGR v1`) | ONNX Protobuf (IR v9) | Safetensors + JSON |
| --- | --- | --- | --- |
| String/symbol interning (varint IDs) | Yes | No (repeated UTF-8) | No |
| Adaptive FP16 / BF16 / INT8 / INT4 / Sparse CSR / RLE | Yes (up to 7.76x smaller) | Manual QDQ nodes | F32/F16/BF16 only |
| Symbolic dynamic dimensions (`batch`, `seq_len`) | Yes | Yes | No |
| Structured control-flow subgraphs (`If`, `Loop`, `Scan`) | Yes | Limited | No |
| Native fused LLM ops (`FusedLinearBiasAct`, `RMSNorm`, `SwiGLU`) | Yes | Requires custom domains | No |
| Embedded training metadata (loss, optimizer, LR, LoRA rank) | Yes | No | Custom string KV |
| Built-in FNV-64a integrity checksum trailer | Yes | No | No |

### Measured Compression on a 3 Layer Classifier Graph

Measured by running `up run -O3 examples/13_inference_and_graph_export/main.up`:

- Safetensors + JSON: `76,192 B`
- ONNX Protobuf (IR v9): `75,239 B`
- `.upgraph` (Lossless FP32 + interning): `74,048 B` (**1.02x** smaller than ONNX)
- `.upgraph` (FP16 packed): `37,713 B` (**2.00x** smaller than ONNX)
- `.upgraph` (INT8 symmetric): `19,029 B` (**3.95x** smaller than ONNX)
- `.upgraph` (INT4 nibble-packed): `9,697 B` (**7.76x** smaller than ONNX)

## Building, Optimizing, and Running a Graph

```up
import up.ml

func main() {
    g = ModelGraph("edge_classifier", 18)
    _ = g.addInput("x", GraphDType.F32, [-1, 4], ["batch", ""])
    _ = g.addOutput("y", GraphDType.F32, [-1, 2], ["batch", ""])
    _ = g.addWeight("w", [4, 2], [0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3])
    _ = g.addWeight("b", [2], [0.05, -0.05])
    _ = g.addNode(GraphNode("mm", "MatMul", ["x", "w"], ["h"]))
    _ = g.addNode(GraphNode("ad", "Add", ["h", "b"], ["hb"]))
    _ = g.addNode(GraphNode("ac", "Gelu", ["hb"], ["y"]))

    # Fuse MatMul + Add + Gelu into a single FusedLinearBiasAct node and pack FP16 weights
    gOpt = optimizeModelGraph(g, "fp16")
    _ = saveUpGraph("/tmp/edge_classifier.upgraph", gOpt)

    # Export to standard ONNX (automatically lowers FusedLinearBiasAct -> Gemm + Gelu)
    _ = saveOnnx("/tmp/edge_classifier.onnx", gOpt)

    # Standalone zero-tape inference
    sess = loadInferenceSession("/tmp/edge_classifier.upgraph")
    feed = Map<str, List<float>>()
    feed["x"] = [0.5, -0.2, 0.8, 0.1]
    out = sess.run(feed)["y"]
    print(len(out))
}
```

## Automatic ONNX Lowering and Import

When `saveOnnx()` exports an optimized `ModelGraph`, `lowerNodeToStandardOnnx()` decomposes `up.ml` fused nodes back into standard ONNX Opset 18 operators (`Gemm`, `Gelu`, `Sigmoid` + `Mul` for SiLU, `Add` + `RMSNormalization`) so ONNX Runtime and other external engines load the file without custom plugins. Conversely, `loadOnnx()` parses external `.onnx` ModelProto binaries back into a native `ModelGraph` ready for further optimization or `.upgraph` compression.
