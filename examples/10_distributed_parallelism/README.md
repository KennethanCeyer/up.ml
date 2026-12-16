# 10 — Distributed & Parallel Training (DDP, ZeRO-1/2/3 FSDP, Megatron TP, PP GPipe/1F1B, Ring CP, MoE EP, 3D DeviceMesh)

Verifies numerical equivalence of Megatron-LM `ColumnParallelLinear -> RowParallelLinear` against an unsharded MLP (`max_diff = 0.000000000`), runs ZeRO-3 / FSDP sharded AdamW with `reduceScatterMean` and `allGather`, compares GPipe vs 1F1B pipeline schedules, demonstrates Ring Attention Context Parallelism (`ringAttentionStep`), MoE `ExpertParallelRouter`, 3D/5D `DeviceMesh`, and compares per-GPU memory across a 7B LLM on 8 GPUs.

## Run

```bash
up run -O3 examples/10_distributed_parallelism/main.up
```

## Live Terminal Recording (`termrec`)

<img src="./termrec_distributed_dark.svg#gh-dark-mode-only" width="680" alt="Distributed parallelism termrec recording" />
<img src="./termrec_distributed_light.svg#gh-light-mode-only" width="680" alt="Distributed parallelism termrec recording" />

## Per-GPU Memory Comparison Chart

<img src="./parallel_memory_dark.svg#gh-dark-mode-only" width="560" alt="Per-GPU memory across parallel strategies" />
<img src="./parallel_memory_light.svg#gh-light-mode-only" width="560" alt="Per-GPU memory across parallel strategies" />
