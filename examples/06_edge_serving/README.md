# 06: INT8/INT4 Quantized Inference & OpenAI SSE

Quantizes a 128x128 layer to INT8 (3.88x) and group-32 INT4 (6.40x), compares FP32/INT8/INT4 matvec inference error, and streams OpenAI SSE deltas.

## Core Code

```up
q8 = QuantizedLinearInt8(w, 128, 128)
q4 = QuantizedLinearInt4(w, 128, 128, 32)
yQ8 = q8.matvec(xIn)
yQ4 = q4.matvec(xIn)

with withDevice(DeviceContext(), deviceAuto()) as dev {
    srv = EdgeServingEngine("llama-3.2-1b-int4", 8192)
    queue = BatchInferenceQueue(4)
    queue.enqueue("req-1", "Summarize KV-Cache decoding")
    resps = queue.flushBatch(srv, 118.4)
    sse = srv.formatSseDelta("req-1", "KV-Cache reuses past keys.")
}
```

## Run

```bash
up run -O3 examples/06_edge_serving/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_light.svg">
  <img src="./termrec_dark.svg" width="680" alt="INT8/INT4 Quantized Inference & OpenAI SSE terminal recording">
</picture>

## Execution & Inference Output

y[0]: FP32=-1.4001, INT8=-1.4036 (max_err=0.0064), INT4=-1.4319 (max_err=0.0652) + SSE chunk stream.

```text
device=vulkan:0 flushed=2 p95_us=118.4
infer y[0]: fp32=-1.4001 int8=-1.4036 (max_err=0.0064) int4=-1.4319 (max_err=0.0652)
sse_chunk=data: {"id":"req-1","object":"chat.completion.chunk","model":"llama-3.2-...
compression: int8=3.88x int4=6.40x
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./quant_compression_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./quant_compression_light.svg">
  <img src="./quant_compression_dark.svg" width="640" alt="INT8/INT4 Quantized Inference & OpenAI SSE up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
