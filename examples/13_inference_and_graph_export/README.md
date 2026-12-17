# 13: Native .upgraph Fusion, Compression & ONNX Export

Fuses a 6-node graph into 3 FusedLinearBiasAct/RMSNorm ops, exports .upgraph (up to 7.76x smaller than ONNX) and ONNX IR v9, and runs zero-tape GraphInferenceSession.

## Core Code

```up
gOpt = optimizeModelGraph(g, "fp16")  # 6 nodes -> 3 fused ops
_ = saveUpGraph(upPath, gOpt)
_ = saveOnnx(onnxPath, gOpt)          # ONNX Protobuf IR v9, Opset 18

# Standalone zero-tape inference on both formats
sUp   = loadInferenceSession(upPath)
sOnnx = GraphInferenceSession(loadOnnx(onnxPath))
yUp   = sUp.run(feed)["logits"]       # class 0 (logit=0.0233)
yOnnx = sOnnx.run(feed)["logits"]     # class 0 (logit=0.0228)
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

Zero-tape .upgraph session and ONNX round-trip both predict class 0 (parity max_diff=0.000001 for ONNX, 7.76x INT4 compression).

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
