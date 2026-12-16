# Distributed Training (DDP, ZeRO/FSDP, Tensor & Pipeline Parallelism)

`up.ml` provides collective communication and sharding abstractions (`src/distributed.up`) designed to compose cleanly with multi-device and multi-host training topologies.

## Collectives (`ProcessGroup`)

- `ProcessGroup(worldSize, backend)` — supports `"nccl"` (CUDA), `"gloo"` (CPU/Ethernet), and `"xla"` (TPU ICI/DCN) topologies.
- `allReduceMean(gradsByRank)` — synchronizes and averages gradient buffers across all ranks.
- `broadcast(srcData)` — replicates rank-0 weights across all workers at initialization.
- `allGather(shards)` — reconstructs full parameter tensors from sharded partitions.

## Data Parallelism (DDP) & ZeRO/FSDP Sharding

```up
import up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    p0 = eng.makeTensor([4], [1.0, 2.0, 3.0, 4.0], true)
    p1 = eng.makeTensor([4], [1.0, 2.0, 3.0, 4.0], true)
    p0.grad = [1.0, 2.0, 3.0, 4.0]
    p1.grad = [3.0, 4.0, 5.0, 6.0]

    pg = ProcessGroup(2, "nccl")
    ddpSyncGrads(pg, [[p0], [p1]])

    # Partition parameter storage across ranks (ZeRO-3 / FSDP pattern)
    fullWeights = listFill(1024, 0.1)
    shard0 = ZeroShard(fullWeights, 0, 4)
    shard1 = ZeroShard(fullWeights, 1, 4)
    print("synced_grad0:", formatFloat(p0.grad[0], 1), "shard0:", shard0.localSize(), "shard1:", shard1.localSize())
}
```

## Scaling Patterns

| Strategy | Memory Scaling | Communication Pattern | When to Use |
| --- | --- | --- | --- |
| **DDP** | `1×` per device | AllReduce gradients | Models fitting on a single accelerator |
| **ZeRO / FSDP** | `1/N` per device | AllGather weights + ReduceScatter grads | Multi-billion-parameter training |
| **Tensor Parallel** | `1/TP` per layer | AllReduce per Transformer block | Intra-node NVLink / TPU ICI |
| **Pipeline Parallel (1F1B)** | `1/PP` layers | Point-to-point activations | Cross-node scaling |
