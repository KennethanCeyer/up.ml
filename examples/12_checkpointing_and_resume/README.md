# 12 Checkpointing and Bit-Identical Resume

Demonstrates production training checkpointing with `CheckpointManager`, atomic safetensors+JSON persistence, FNV-64a integrity verification, best-K rotation, and exact phase-2 training resumption.

```bash
up run -O3 examples/12_checkpointing_and_resume/main.up
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./ckpt_resume_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./ckpt_resume_light.svg">
  <img alt="Checkpoint and Resume Loss Curve" src="./ckpt_resume_dark.svg">
</picture>
