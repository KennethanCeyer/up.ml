# 10: In-Process TP/FSDP Collective Verification & 7B Memory Model

Verifies exact Megatron Column/Row TP math (max_diff=0.000000000), ZeRO-3 sharded AdamW, 1F1B pipeline schedules, Ring CP, MoE EP in-process on CPU, plus analytical 7B per-GPU memory.

## Core Code

```up
import { ColumnParallelLinear, DeviceMesh, ProcessGroup, RowParallelLinear, estimateParallelMemoryMb, llmInitWeights, pipelineBubbleRatio } from up.ml

func main() {
    pg = ProcessGroup(4, "in-process")
    w1 = llmInitWeights(8 * 16, 11)
    w2 = llmInitWeights(16 * 8, 17)
    x = [0.5, -0.2, 0.8, -0.4, 0.1, 0.7, -0.3, 0.6]

    colTp = ColumnParallelLinear(w1, 8, 16, 4)
    rowTp = RowParallelLinear(w2, 16, 8, 4)
    yTp = rowTp.forward(pg, colTp.forwardSharded(x))

    bubble = pipelineBubbleRatio(4, 16)
    mesh   = DeviceMesh(2, 4, 2, 2, 1)
    fsdpGb = estimateParallelMemoryMb(7000.0, 8, 1, 1, 3, true) / 1024.0
    print("tp_y0=" + formatFloat(yTp[0], 4) + " bubble=" + formatFloat(bubble, 3) + " world=" + str(mesh.worldSize()) + " fsdp_gb=" + formatFloat(fsdpGb, 1))
}
```

## Run

```bash
up run -O3 examples/10_distributed_parallelism/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_distributed_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_distributed_light.svg">
  <img src="./termrec_distributed_dark.svg" width="680" alt="In-Process TP/FSDP Collective Verification & 7B Memory Model terminal recording">
</picture>

## Execution & Inference Output

In-process 4-rank Megatron TP matches unsharded matmul exactly (max_diff=0.000000000); analytical FSDP cuts 7B static RAM 104.3 -> 13.0 GB/GPU.

```text
mode=in_process_4_ranks tp_max_diff=0.000000000 zero3_w0=0.9899
pp_bubble_4x16=0.158 1f1b_steps=16 ring_attn0=2.538
moe_balance_loss=2.083 mesh_world=32
est_mem_7b_gb ddp=104.3 zero1=35.9 zero2=24.4 fsdp=13.0
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./parallel_memory_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./parallel_memory_light.svg">
  <img src="./parallel_memory_dark.svg" width="640" alt="In-Process TP/FSDP Collective Verification & 7B Memory Model up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
