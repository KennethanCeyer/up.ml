# Checkpointing and Standalone Inference

This guide shows how to save crash-safe training checkpoints, resume interrupted runs with exact numerical continuity, and deploy converged weights in a zero-tape inference session.

## Atomic Checkpointing and Exact Resume

`CheckpointManager` writes model weights and optimizer states into a temporary `.safetensors` buffer first, computes an FNV-64a digest over the serialized bytes, atomically commits the `.safetensors` and `.json` manifest pair, updates `latest.json` and `best.json`, and rotates snapshots beyond `keepLastK` while keeping the best checkpoint intact.

Running `up run -O3 examples/12_checkpointing_and_resume/main.up` trains for 25 steps, verifies the saved checkpoint digest, restores the model and optimizer into a fresh engine, and continues through step 50:

<p align="center">
  <img src="../../examples/12_checkpointing_and_resume/ckpt_resume_dark.svg#gh-dark-mode-only" width="640" alt="Checkpointing and training resume curve" />
  <img src="../../examples/12_checkpointing_and_resume/ckpt_resume_light.svg#gh-light-mode-only" width="640" alt="Checkpointing and training resume curve" />
</p>

```text
checkpoint_verified=true
resumed_step=25
best_step=25
phase1_loss=0.401340 -> 0.018045
phase2_resumed_loss=0.017787 -> 0.001013
```

## Runnable Checkpoint and Restore Example

```up
import { AutogradEngine, CheckpointBundle, CheckpointManager, CheckpointMeta, LinearLayer, deviceCpu } from up.ml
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

    if mgr.verify(dir + "/best.json") {
        restored = mgr.loadBest()
        _ = restored.restoreModelTensor("fc.weight", ps[0])
        _ = restored.restoreModelTensor("fc.bias", ps[1])
        print("verified=true resumed_step=" + str(restored.meta.step) + " best_metric=" + formatFloat(restored.meta.metricValue, 4))
    }
}
```

Expected output:

```text
verified=true resumed_step=25 best_metric=0.0180
```

## Deploying Converged Weights for Inference

Separate training state from production inference in 4 steps:

1. Persist converged weights and optimizer states with `CheckpointManager`.
2. Populate a `ModelGraph` from the trained parameters.
3. Run `optimizeModelGraph(g, "fp16")` or `"int8"` to fuse layers and compress weights.
4. Load the `.upgraph` file with `loadInferenceSession(path)` for zero-tape execution, or serve quantized LLM weights with `EdgeServingEngine`.

Complete runnable programs live in [examples/12_checkpointing_and_resume/main.up](../../examples/12_checkpointing_and_resume/main.up) and [examples/13_inference_and_graph_export/main.up](../../examples/13_inference_and_graph_export/main.up).
