# Distributed & Parallel Training (DDP, ZeRO-1/2/3 FSDP, Megatron TP, PP GPipe/1F1B, Ring CP, MoE EP, 3D DeviceMesh)

Modern foundation models routinely exceed single-device memory and compute budgets. `up.ml` implements every major distributed parallelism paradigm in `src/distributed.up` so you can combine **Data**, **Sharded Data (ZeRO/FSDP)**, **Tensor**, **Pipeline**, **Context/Sequence**, and **Expert** parallelism on a unified `DeviceMesh`.

## 1. Collective Communication Primitives (`ProcessGroup`)

Every parallel training algorithm is built on seven collective operations in `ProcessGroup(worldSize, backend)` (`"nccl"`, `"gloo"`, `"xla"`, or `"ring"`):

| Collective | Method | Semantics | Primary Users |
| --- | --- | --- | --- |
| **AllReduce (Mean)** | `allReduceMean(gradsByRank)` | Averages buffers across all ranks and returns identical copies | DDP |
| **AllReduce (Sum)** | `allReduceSum(buffersByRank)` | Sums partial results across all ranks | Megatron `RowParallelLinear` |
| **ReduceScatter** | `reduceScatterMean(gradsByRank)` | Averages across ranks and keeps only rank `r`'s disjoint slice | ZeRO-2, ZeRO-3 / FSDP |
| **AllGather** | `allGather(shards)` | Reconstructs full parameter or activation vector from per-rank shards | ZeRO-3 / FSDP, `ColumnParallelLinear` |
| **Broadcast** | `broadcast(srcData)` | Replicates rank 0 weights to all ranks at initialization | DDP / Checkpoint restore |
| **AllToAll** | `allToAll(sendChunks)` | Transposes an `R x R` matrix of token chunks across ranks | MoE Expert Parallel, Ulysses CP |
| **Send / Recv (P2P)** | `sendRecv(payload)` | Transfers activations forward and gradients backward between stages | Pipeline Parallelism |

## 2. Parallelism Strategies Compared

| Strategy | What Is Sharded | Per-Device Memory Scaling | Communication Pattern | Ideal Topology |
| --- | --- | --- | --- | --- |
| **DDP** (`ddpSyncGrads`) | Data batches only | `1x` (full weights + grads + opt states) | Ring `AllReduceMean` on grads | Models fitting on 1 GPU |
| **ZeRO-1** (`ZeroOptimizerShard`, `stage=1`) | Optimizer states (`m`, `v`, master FP32) | Weights + grads `1x`, Opt `1/DP` (~3x reduction) | `ReduceScatter` + `AllGather` | Multi-GPU single/multi-node |
| **ZeRO-2** (`stage=2`) | Optimizer states + Gradients | Weights `1x`, Grads + Opt `1/DP` (~4x reduction) | `ReduceScatterMean` grads | 3B–13B models |
| **ZeRO-3 / FSDP** (`stage=3`) | Optimizer states + Gradients + Weights | Everything `1/DP` (~8x on 8 GPUs) | `AllGather` weights before fwd/bwd + `ReduceScatter` grads | 7B–70B+ models |
| **Tensor Parallel (TP)** (`ColumnParallelLinear`, `RowParallelLinear`) | Intra-layer weight matrices | `1/TP` weights + activations | 1 `AllReduceSum` per MLP / Attention block | Intra-node high-BW NVLink / TPU ICI |
| **Pipeline Parallel (PP)** (`GPipe`, `1F1B`) | Consecutive Transformer layers | `1/PP` layers (`O(M)` acts for GPipe, `O(P)` for 1F1B) | Point-to-point `sendRecv` between stages | Inter-node InfiniBand / Ethernet |
| **Context Parallel (CP)** (`ringAttentionStep`) | Sequence length tokens | `1/CP` KV-cache & attention activations | Ring K/V pass overlapped with online softmax | Ultra-long context (32k–1M tokens) |
| **Expert Parallel (EP)** (`ExpertParallelRouter`) | Sparse MoE FFN experts | `1/EP` expert weights | `AllToAll` token dispatch & combine | Mixtral / DeepSeek-MoE / Qwen-MoE |

## 3. Data Parallelism, Micro-Batch Gradient Accumulation, and ZeRO-3 / FSDP

When batch size exceeds GPU memory, combine `GradAccumulator` (micro-batching) with `ddpSyncGrads` or `ZeroOptimizerShard` (`ReduceScatterMean` -> local sharded AdamW -> `AllGather`):

```up
import up.ml

func main() {
    pg = ProcessGroup(4, "nccl")
    fullW = listFill(16, 1.0)
    # ZeRO-2/3 ReduceScatter averages gradients and hands each rank its disjoint 1/4 slice
    gradShards = pg.reduceScatterMean([
        listFill(16, 0.4), listFill(16, 0.6), listFill(16, 0.2), listFill(16, 0.8)
    ])
    # Each rank updates only its own 1/4 optimizer moments & parameters
    updated = List<List<float>>()
    for r in range(4) {
        optShard = ZeroOptimizerShard(fullW, r, 4, 3, 0.01, 0.01)
        updated.push(optShard.stepLocal(gradShards[r]))
    }
    # AllGather materializes synchronized weights for the next forward pass
    nextW = pg.allGather(updated)
    print("zero3_len=" + str(len(nextW)) + " w0=" + formatFloat(nextW[0], 4))
}
```

## 4. Megatron-LM Tensor Parallelism (Column + Row Parallel)

In a Transformer MLP (`Y = (X @ W1) @ W2`), splitting `W1` **by columns** (`ColumnParallelLinear`) and `W2` **by rows** (`RowParallelLinear`) keeps intermediate activations sharded across ranks with **zero communication between `W1` and `W2`** — requiring only a single `AllReduceSum` at the output of `W2`:

```up
import up.ml

func main() {
    pg = ProcessGroup(2, "nccl")
    w1 = [0.2, -0.3, 0.4, 0.1, -0.1, 0.5, 0.2, -0.2] # [2, 4]
    w2 = [0.3, -0.4, 0.2, 0.5, -0.2, 0.1, 0.6, -0.3] # [4, 2]
    x = [1.5, -0.5]

    col = ColumnParallelLinear(w1, 2, 4, 2)
    row = RowParallelLinear(w2, 4, 2, 2)
    yTp = row.forward(pg, col.forwardSharded(x))
    print("tp_out=" + formatFloat(yTp[0], 4) + "," + formatFloat(yTp[1], 4))
}
```

## 5. Pipeline Parallelism (GPipe vs 1F1B), Ring Attention CP, MoE EP, and 3D `DeviceMesh`

- **GPipe** runs all `M` micro-batch forwards (`F0..F_{M-1}`) before any backward pass, requiring `O(M)` activation memory.
- **1F1B (One-Forward-One-Backward)** enters a steady state after `P - stageId` warmup forwards, alternating `B` and `F` so peak activation memory is bounded by `O(P)` independent of `M`.
- Both share the analytical bubble overhead `pipelineBubbleRatio(P, M) = (P - 1) / (M + P - 1)` — use `M >= 4 * P` to keep idle bubbles under 20%.
- **Context Parallelism (`ringAttentionStep`)** shards long sequences across ranks and circulates K/V chunks in a ring using online numerically stable softmax.
- **Expert Parallelism (`ExpertParallelRouter`)** routes each token to top-K sparse experts and computes Switch Transformer load-balancing auxiliary loss.
- **`DeviceMesh(dp, tp, pp, cp, ep)` & `estimateParallelMemoryMb`** plan full 3D/5D clusters before launching training:

```up
import up.ml

func main() {
    mesh = DeviceMesh(2, 4, 2, 2, 1)
    bubble = pipelineBubbleRatio(4, 16)
    sched = pipelineSchedule1f1b(0, 4, 8)
    ra = ringAttentionStep([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [[2.0, 4.0], [6.0, 8.0]])
    router = ExpertParallelRouter(4, 2)
    bal = router.loadBalanceLoss([[2.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 1.0]])

    memDdp = estimateParallelMemoryMb(7000.0, 8, 1, 1, 0, true) / 1024.0
    memFsdp = estimateParallelMemoryMb(7000.0, 8, 1, 1, 3, true) / 1024.0
    print("world=" + str(mesh.worldSize()) + " bubble=" + formatFloat(bubble, 3) + " 1f1b=" + str(len(sched)))
    print("ring0=" + formatFloat(ra[0], 3) + " moe_bal=" + formatFloat(bal, 3))
    print("7B_mem_gb ddp=" + formatFloat(memDdp, 1) + " fsdp=" + formatFloat(memFsdp, 1))
}
```

See the full runnable demo and `termrec` recording in [`examples/10_distributed_parallelism/`](../../examples/10_distributed_parallelism/).
