# Edge Serving & Quantization

`up.ml` compiles ahead-of-time to small standalone executables (5 to 10 MB RSS for inference harnesses, no Python interpreter) and includes post-training quantization plus OpenAI-compatible HTTP/SSE payload formatters.

## INT8 & INT4 Post-Training Quantization

- `QuantizedLinearInt8(weights, outDim, inDim)`: per-channel symmetric INT8 quantization (`~4x` weight memory reduction).
- `QuantizedLinearInt4(weights, outDim, inDim, groupSize)`: group-wise symmetric INT4 quantization (`~8x` weight memory reduction) for edge devices and mobile NPU/CPU targets.

```up
import { QuantizedLinearInt8, llmInitWeights } from up.ml

func main() {
    fp32Weights = llmInitWeights(64 * 64, 33)
    hiddenState = listFill(64, 0.25)
    q8 = QuantizedLinearInt8(fp32Weights, 64, 64)
    out = q8.matvec(hiddenState)
    print("out_len:", len(out), "compression ratio:", formatFloat(q8.compressionRatio(), 2))
}
```

## OpenAI-Compatible Serving & SSE Streaming

Combine `EdgeServingEngine` with `up`'s built-in `http` / `tcp` stdlib or `uplift` to serve `/v1/chat/completions` and Server-Sent Events (`text/event-stream`) token streams:

```up
import { EdgeServingEngine } from up.ml

func main() {
    srv = EdgeServingEngine("smollm2-135m", 8192)
    jsonBody = srv.formatCompletionResponse("chatcmpl-01", "Paris", 8, 1)
    sseEvent = srv.formatSseDelta("chatcmpl-01", "Paris")
    print("json_len:", len(jsonBody), "sse_len:", len(sseEvent))
}
```

## Deployment Targets

- **Linux / macOS / Windows executables**: `up build -O3 -o ml-server server.up`
- **Alpine / musl static containers**: `up build -O3 --target x86_64-linux-musl`
- **WebAssembly (`wasm32-wasi`)**: `up build -O3 --target wasm32-wasi`
- **Mobile (Android JNI / iOS Mach-O)**: cross-compile via `up build --target aarch64-linux-android` or `--target aarch64-apple-ios`
