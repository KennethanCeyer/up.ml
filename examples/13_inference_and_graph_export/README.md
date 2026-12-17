# 13 Standalone Inference, .upgraph Optimization, and ONNX Export

Builds a 3 layer neural network graph with symbolic batch dimensions, runs Dead Node Elimination and operator fusion (`FusedLinearBiasAct`), exports to both native `.upgraph` and standard ONNX Protobuf (IR v9, Opset 18), verifies numerical parity, and benchmarks serialized format compression.

```bash
up run -O3 examples/13_inference_and_graph_export/main.up
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./graph_formats_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./graph_formats_light.svg">
  <img alt=".upgraph vs ONNX vs Safetensors Size Comparison" src="./graph_formats_dark.svg">
</picture>
