# 12: Atomic Checkpoints, Best-K Rotation & Exact Resume

Persists weights, optimizer step, LR, and RNG seed with FNV-64a integrity checks and best-K rotation, then verifies bit-exact inference after reload and phase-2 resume.

## Core Code

```up
import file
import { AutogradEngine, CheckpointBundle, CheckpointManager, CheckpointMeta, LinearLayer, deviceCpu } from up.ml

func main() {
    ckptDir = file.tempDir() + "/upml_snip12_ckpts"
    mgr = CheckpointManager(ckptDir, 2, true)
    eng = AutogradEngine(deviceCpu(), 42)
    fc1 = LinearLayer(eng, 4, 8)

    meta = CheckpointMeta(25, 1, "train/loss", 0.018, 0.025, 67)
    bd = CheckpointBundle(meta)
    bd.addModelTensor("fc1.w", fc1.params()[0])
    _ = mgr.save(bd)

    verified = mgr.verify(ckptDir + "/latest.json")
    resumed = mgr.loadLatest()
    restored = LinearLayer(AutogradEngine(deviceCpu(), 99), 4, 8)
    _ = resumed.restoreModelTensor("fc1.w", restored.params()[0])
    print("verified=" + str(verified) + " step=" + str(resumed.meta.step))
}
```

## Run

```bash
up run -O3 examples/12_checkpointing_and_resume/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_light.svg">
  <img src="./termrec_dark.svg" width="680" alt="Atomic Checkpoints, Best-K Rotation & Exact Resume terminal recording">
</picture>

## Execution & Inference Output

Inference on [0.2, 0.5, -0.3, 0.8] matches before/after reload (0.46020, diff=0.000000) and converges at step 50.

```text
checkpoint_verified=true resumed_step=25 best_step=25
phase1_loss=0.401340 -> 0.018045
phase2_resumed_loss=0.017787 -> 0.001013
infer [0.2, 0.5, -0.3, 0.8] @step25: pre_save=0.46020 post_load=0.46020 diff=0.000000
infer [0.2, 0.5, -0.3, 0.8] @step50: pred=0.70184 (target=0.65000)
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./ckpt_resume_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./ckpt_resume_light.svg">
  <img src="./ckpt_resume_dark.svg" width="640" alt="Atomic Checkpoints, Best-K Rotation & Exact Resume up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
