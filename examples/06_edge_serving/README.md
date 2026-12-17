# 06: INT8/INT4 Quantized Inference & OpenAI SSE

Quantizes a 128x128 layer to INT8 (3.88x) and group-32 INT4 (6.40x), compares FP32/INT8/INT4 matvec error, measures real matvec latency, and streams OpenAI SSE deltas.

## Core Code

```up
import math
import time
import { BatchInferenceQueue, EdgeServingEngine, QuantizedLinearInt4, QuantizedLinearInt8 } from up.ml

func main() {
    w = listFill(128 * 128, 0.0)
    for i in range(128 * 128) { w[i] = math.sin(float(i) * 0.017) * 0.25 }
    xIn = listFill(128, 0.25)

    q8 = QuantizedLinearInt8(w, 128, 128)
    q4 = QuantizedLinearInt4(w, 128, 128, 32)
    t0 = time.nowUs()
    yQ4 = q4.matvec(xIn)
    measuredUs = float(max(1, time.nowUs() - t0))

    srv = EdgeServingEngine("smollm2-135m-int4", 8192)
    queue = BatchInferenceQueue(4)
    queue.enqueue("req-1", "Summarize KV-Cache decoding")
    _ = queue.flushBatch(srv, measuredUs)
    print("y0=" + formatFloat(yQ4[0], 4) + " int8=" + formatFloat(q8.compressionRatio(), 2) + "x int4=" + formatFloat(q4.compressionRatio(), 2) + "x")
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

y[0]: FP32=-1.4001, INT8=-1.4036 (max_err=0.0064), INT4=-1.4319 (max_err=0.0652); queue records measured CPU matvec latency.

```text
compute=cpu flushed=2 measured_matvec_p95_us=1078.2
infer y[0]: fp32=-1.4001 int8=-1.4036 (max_err=0.0064) int4=-1.4319 (max_err=0.0652)
sse_chunk=data: {"id":"req-1","object":"chat.completion.chunk","model":"smollm2-13...
compression: int8=3.88x int4=6.40x
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./quant_compression_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./quant_compression_light.svg">
  <img src="./quant_compression_dark.svg" width="640" alt="INT8/INT4 Quantized Inference & OpenAI SSE up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
