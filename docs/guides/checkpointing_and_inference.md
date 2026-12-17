# Production Checkpointing and Standalone Inference

Training long-running models requires crash-safe checkpoints that capture more than raw weights. `CheckpointManager` persists model parameters, optimizer states, learning rate, step/epoch counters, and RNG seed atomically with FNV-64a integrity verification, best-metric tracking, and keep-last-K rotation.

## Atomic Save, Rotation, and Exact Resume

Every `save()` call writes weights to a `.tmp` safetensors file first, computes an FNV-64a integrity digest over the final bytes, writes the verified `.safetensors` + `.json` manifest pair, updates `latest.json` and `best.json`, and prunes older step files beyond `keepLastK` while always protecting the best checkpoint.

```up
import up.ml
import file

func main() {
    dir = file.tempDir() + "/upml_ckpt_guide"
    mgr = CheckpointManager(dir, 2, true)
    eng = AutogradEngine(deviceCpu(), 42)
    fc = LinearLayer(eng, 4, 2)
    ps = fc.params()

    meta = CheckpointMeta(25, 1, "val/loss", 0.018, 0.002, 67)
    bundle = CheckpointBundle(meta)
    bundle.addModelTensor("fc.weight", ps[0])
    bundle.addModelTensor("fc.bias", ps[1])
    bundle.addOptimState("adamw.step", [1], [25.0])
    _ = mgr.save(bundle)

    # Verify checksum and resume in a fresh process
    if mgr.verify(dir + "/best.json") {
        restored = mgr.loadBest()
        _ = restored.restoreModelTensor("fc.weight", ps[0])
        _ = restored.restoreModelTensor("fc.bias", ps[1])
        print("resumed_step=" + str(restored.meta.step))
    }
}
```

## End-to-End Inference Pipeline

For production serving, separate training graphs from inference execution:

1. Train and checkpoint with `CheckpointManager`.
2. Build or export the converged weights into a `ModelGraph`.
3. Optimize with `optimizeModelGraph(g, "fp16")` or `"int8"`.
4. Persist as `.upgraph` (and `.onnx` when external runtimes need it).
5. Serve with `GraphInferenceSession` (zero autograd tape overhead) or `EdgeServingEngine` for OpenAI-compatible SSE streaming.

See full runnable examples in `examples/12_checkpointing_and_resume/main.up` and `examples/13_inference_and_graph_export/main.up`.
