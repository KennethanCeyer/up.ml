# 10: DDP, ZeRO-3 FSDP, Megatron TP, 1F1B PP & MoE EP

Verifies exact Megatron Column/Row TP equivalence (max_diff=0.000000000), ZeRO-3 sharded AdamW, 1F1B pipeline scheduling, Ring CP, MoE EP, and 7B per-GPU memory.

## Core Code

```up
colTp = ColumnParallelLinear(w1, 2)
rowTp = RowParallelLinear(w2, 2)
ySharded = rowTp.forwardAllReduce(colTp.forwardSharded(x))  # max_diff == 0.000000000

bubble = pipelineBubbleRatio(4, 16)
sched  = pipelineSchedule1f1b(0, 4, 8)
mesh   = DeviceMesh(2, 4, 2, 2, 1)  # 32 ranks
fsdpGb = estimateParallelMemoryMb(7000.0, 8, 1, 1, 3, true) / 1024.0
```

## Run

```bash
up run -O3 examples/10_distributed_parallelism/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_distributed_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_distributed_light.svg">
  <img src="./termrec_distributed_dark.svg" width="680" alt="DDP, ZeRO-3 FSDP, Megatron TP, 1F1B PP & MoE EP terminal recording">
</picture>

## Execution & Inference Output

Sharded 2-way Megatron TP forward matches unsharded MLP exactly (max_diff=0.000000000); FSDP cuts 7B RAM 104.3 -> 13.0 GB/GPU.

```text
tp_max_diff=0.000000000 zero3_w0=0.9899
pp_bubble_4x16=0.158 1f1b_steps=16 ring_attn0=2.538
moe_balance_loss=2.083 mesh_world=32
mem_7b_gb ddp=104.3 zero1=35.9 zero2=24.4 fsdp=13.0
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./parallel_memory_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./parallel_memory_light.svg">
  <img src="./parallel_memory_dark.svg" width="640" alt="DDP, ZeRO-3 FSDP, Megatron TP, 1F1B PP & MoE EP up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
