# Distributed & Parallel Training (LaTeX Theory & Step-by-Step Guide)

Large models often exceed single-device memory and compute budgets. `up.ml` provides **Data (DDP)**, **Sharded Data (ZeRO-1/2/3 FSDP)**, **Tensor (Megatron TP)**, **Pipeline (GPipe and 1F1B)**, **Context (Ring Attention CP)**, and **Expert (MoE EP)** parallelism in `src/distributed.up` on a unified 5D `DeviceMesh`.

---

## 1. Collective Communication Primitives (`ProcessGroup`)

Every parallel training algorithm is built on 7 collective operations in `ProcessGroup(worldSize, backend)` (`"nccl"`, `"gloo"`, `"xla"`, or `"ring"`):

| Collective | Method | Mathematical Action | Primary Users |
| --- | --- | --- | --- |
| **AllReduce (Mean)** | `allReduceMean(gradsByRank)` | $g \leftarrow \frac{1}{N}\sum_{r=0}^{N-1} g^{(r)}$ broadcast to all ranks | DDP |
| **AllReduce (Sum)** | `allReduceSum(buffersByRank)` | $y \leftarrow \sum_{r=0}^{N-1} y^{(r)}$ broadcast to all ranks | Megatron `RowParallelLinear` |
| **ReduceScatter** | `reduceScatterMean(gradsByRank)` | Averages across ranks and keeps only rank $r$'s disjoint slice $g_{[r]}$ | ZeRO-2, ZeRO-3 / FSDP |
| **AllGather** | `allGather(shards)` | Concatenates disjoint per-rank slices $[w_{[0]}, \dots, w_{[N-1]}]$ | ZeRO-3 / FSDP, `ColumnParallelLinear` |
| **Broadcast** | `broadcast(srcData)` | Replicates rank $0$ weights to all $N$ ranks | DDP / Checkpoint restore |
| **AllToAll** | `allToAll(sendChunks)` | Transposes an $N \times N$ chunk matrix: rank $i$ sends chunk $j$ to rank $j$ | MoE Expert Parallel, Ulysses CP |
| **Send / Recv (P2P)** | `sendRecv(payload)` | Point-to-point activation forward / gradient backward transfer | Pipeline Parallelism |

---

## 2. ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP) Memory Equation

### Mathematical Formulation

Training a model with $\Psi$ parameters in mixed precision (FP16/BF16 weights $2\Psi$, FP16/BF16 gradients $2\Psi$, plus FP32 Adam master weights + momentum + variance $12\Psi$) requires **$16\Psi$ bytes** of static state per GPU under standard DDP.

Sharding across $N_{\text{DP}}$ data-parallel ranks reduces static per-GPU bytes according to the ZeRO stage $s \in \{0, 1, 2, 3\}$:

$$M_{\text{static}}(\Psi, N_{\text{DP}}, s) = \begin{cases} 2\Psi + 2\Psi + 12\Psi = 16\Psi & s = 0 \text{ (DDP)} \\ 2\Psi + 2\Psi + \dfrac{12\Psi}{N_{\text{DP}}} & s = 1 \text{ (ZeRO-1: Opt)} \\ 2\Psi + \dfrac{14\Psi}{N_{\text{DP}}} & s = 2 \text{ (ZeRO-2: Opt + Grad)} \\ \dfrac{16\Psi}{N_{\text{DP}}} & s = 3 \text{ (ZeRO-3 / FSDP: Full)} \end{cases}$$

### Step-by-Step ZeRO-3 / FSDP Update

1. **Step 1**: Call `pg.reduceScatterMean(rankGrads)` so each rank $r$ receives only its averaged $\frac{1}{N}$ gradient shard.
2. **Step 2**: Run local sharded AdamW (`ZeroOptimizerShard.stepLocal`) on that $\frac{1}{N}$ slice.
3. **Step 3**: Materialize synchronized full weights for the next forward pass with `pg.allGather(updated)`.

```up
import { ProcessGroup, ZeroOptimizerShard } from up.ml

func main() {
    pg = ProcessGroup(4, "nccl")
    fullW = listFill(16, 1.0)
    gradShards = pg.reduceScatterMean([
        listFill(16, 0.4), listFill(16, 0.6), listFill(16, 0.2), listFill(16, 0.8)
    ])
    updated = List<List<float>>()
    for r in range(4) {
        optShard = ZeroOptimizerShard(fullW, r, 4, 3, 0.01, 0.01)
        updated.push(optShard.stepLocal(gradShards[r]))
    }
    nextW = pg.allGather(updated)
    print("zero3_len=" + str(len(nextW)) + " w0=" + formatFloat(nextW[0], 4))
}
```

---

## 3. Megatron-LM Tensor Parallelism (Column + Row Parallel)

### Mathematical Derivation

Consider a 2 layer MLP block $Y = \sigma(X A) B$. Partition $A$ **by columns** across $T$ ranks as $A = [A_1, \dots, A_T]$ (`ColumnParallelLinear`) and partition $B$ **by rows** as $B = [B_1^{\top}, \dots, B_T^{\top}]^{\top}$ (`RowParallelLinear`). Because elementwise $\sigma(\cdot)$ acts independently on each shard:

$Y = \sigma(X [A_1, \dots, A_T]) \begin{bmatrix} B_1 \\ \vdots \\ B_T \end{bmatrix} = \sum_{k=1}^{T} \underbrace{\sigma(X A_k) B_k}_{\text{computed locally on rank } k}$

This identity is **mathematically exact** (zero approximation error) and requires **zero communication between $A$ and $B$**, needing only 1 `AllReduceSum` after $B$.

### Step-by-Step Megatron TP Implementation

```up
import { ColumnParallelLinear, ProcessGroup, RowParallelLinear } from up.ml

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

---

## 4. Pipeline Parallelism (GPipe vs 1F1B), Ring Attention CP, MoE EP & 5D `DeviceMesh`

### Mathematical Formulas

1. **Pipeline Bubble Overhead (`pipelineBubbleRatio`)**: With $P$ pipeline stages and $M$ micro-batches, both GPipe and 1F1B incur an analytical idle fraction:

$$\text{Bubble}(P, M) = \frac{P - 1}{M + P - 1}$$

Setting $M \ge 4 P$ keeps bubbles below $20\%$. While GPipe stores $O(M)$ activation micro-batches simultaneously, **1F1B (`pipelineSchedule1f1b`)** alternates backward and forward steps in steady state, bounding peak activation memory to **$O(P)$** independent of $M$.

2. **Ring Attention Online Softmax (`ringAttentionStep`)**: Streams K/V blocks $b = 1, \dots, C$ around a ring, updating running row maximum $m^{(b)} = \max(m^{(b-1)}, \tilde{m}^{(b)})$ and running normalizer $\ell^{(b)}$ without ever materializing the full $N \times N$ attention matrix.

3. **Switch Transformer MoE Load-Balancing Loss (`ExpertParallelRouter.loadBalanceLoss`)**: Prevents routing collapse onto a single expert by minimizing the dot product of routed token fraction $f_i$ and mean gate probability $P_i$ across $E$ experts:

$$\mathcal{L}_{\text{aux}} = E \sum_{i=1}^{E} f_i P_i$$

($\mathcal{L}_{\text{aux}} = 1.0$ under perfectly uniform routing across all $E$ experts.)

### Step-by-Step 5D Parallelism Planning

```up
import { DeviceMesh, ExpertParallelRouter, estimateParallelMemoryMb, pipelineBubbleRatio, pipelineSchedule1f1b, ringAttentionStep } from up.ml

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
