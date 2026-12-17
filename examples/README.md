# up.ml Examples

Every folder below is a self-contained runnable example compiled natively with `up run -O3`, with charts rendered via the official [`up.plot`](https://plot.uplang.dev) visualization library (`github.com/KennethanCeyer/up.plot@v0.1.0`). Install example dependencies once before running:

```bash
(cd examples && up pkg install)
```

Heavy open-weight LLM checkpoints are fetched externally at runtime via `up.ml.hub.huggingface` and `up.ml.hub.kaggle` rather than committed into git.

| Example | Description | Run Command |
| --- | --- | --- |
| [01 — Autograd MLP](./01_autograd_mlp/) | Reverse-mode tape autograd training a 2-layer SiLU MLP with Huber loss, AdamW, and cosine warmup. | `up run -O3 examples/01_autograd_mlp/main.up` |
| [02 — CNN, RNN, and Transformer](./02_cnn_and_rnn/) | Forward activations across `SimpleCnn`, `LstmLayer`, `GruLayer`, and pre-norm `TransformerBlock`. | `up run -O3 examples/02_cnn_and_rnn/main.up` |
| [03 — LLM Architectures](./03_llm_architectures/) | Llama 3, Qwen 3, and Gemma 3 KV-Cache decoding with Top-K and Top-P nucleus sampling. | `up run -O3 examples/03_llm_architectures/main.up` |
| [04 — LoRA and RL](./04_lora_and_rl/) | LoRA adapter training and `mergeIntoBase`, DPO/PPO/GRPO objectives, and CartPole DQN rollout. | `up run -O3 examples/04_lora_and_rl/main.up` |
| [05 — Classical ML](./05_classical_ml/) | `StandardScaler`, 2D `Pca` projection, `KMeans` clustering, and `KnnClassifier` accuracy/F1 scoring. | `up run -O3 examples/05_classical_ml/main.up` |
| [06 — Edge Serving & Quantization](./06_edge_serving/) | INT8 and group-32 INT4 weight quantization, OpenAI SSE streaming, batch telemetry, and scoped devices. | `up run -O3 examples/06_edge_serving/main.up` |
| [07 — Open-Weight LLM Hub (Llama / Qwen / Gemma)](./07_llm_hub_llama_qwen_gemma/) | External `up.ml.hub.huggingface` & `up.ml.hub.kaggle` weight loading for Llama, Qwen, and Gemma 3 with per-family `termrec` demos. | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/main.up` |
| [08 — Training Visualization & Live Progress Bar](./08_training_viz_and_progress/) | Live animated `for`-loop `ProgressBar`, inline sparkline, terminal ASCII loss curve, `up.num` `NdArrayView`, and SVG export with `termrec`. | `up run -O3 examples/08_training_viz_and_progress/main.up` |
| [09 — Expanded RL & LLM Alignment](./09_rl_and_llm_alignment/) | Q-Learning, SARSA, Double DQN, REINFORCE, A2C, PPO, TD3, SAC + DoRA, QLoRA, SFT, RM, DPO, IPO, KTO, ORPO, SimPO, CPO, DAPO, Best-of-N. | `up run -O3 examples/09_rl_and_llm_alignment/main.up` |
| [10 — Distributed & Parallel Training](./10_distributed_parallelism/) | DDP, ZeRO-1/2/3 FSDP, Megatron TP (Column/Row), PP (GPipe/1F1B), Ring CP, MoE EP, 3D `DeviceMesh`, and memory planner. | `up run -O3 examples/10_distributed_parallelism/main.up` |
| [11 — Hyperparameter Optimization (HPO)](./11_hpo_tuning/) | Grid, Random, TPE Bayesian, GP-UCB, `MedianPruner`, Successive Halving/ASHA, Hyperband, and Population-Based Training (PBT). | `up run -O3 examples/11_hpo_tuning/main.up` |
