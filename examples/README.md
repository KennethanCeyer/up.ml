# up.ml Examples

Every directory below is a self-contained runnable example compiled natively with `up run -O3`. Each directory includes its core code snippet, live `termrec` terminal recording (dark and light), verified training and inference output, and `up.plot` chart.

Install example dependencies once before running:

```bash
(cd examples && up pkg install)
```

Open-weight LLM checkpoints are fetched externally at runtime via `up.ml.hub.huggingface` and `up.ml.hub.kaggle` rather than committed to Git.

| Example | Verified Inference & Output | Run Command |
| --- | --- | --- |
| [01: Reverse-Mode Tape Training & Inference](./01_autograd_mlp/) | Input [1.0, 0.0, 0.5, -0.5] predicts 1.4966 (target 1.5000); unseen [0.5, 0.5, 0.1, -0.1] predicts 0.9811. | `up run -O3 examples/01_autograd_mlp/main.up` |
| [02: Conv2d, LSTM, GRU & Transformer Forward](./02_cnn_and_rnn/) | SimpleCnn([1,6,6]) outputs logits [-0.3575, 0.8714] -> pred_class=1; LSTM/GRU/Transformer emit sequence states. | `up run -O3 examples/02_cnn_and_rnn/main.up` |
| [03: Llama 3, Qwen 3 & Gemma 3 KV-Cache Decode](./03_llm_architectures/) | Prompt [1, 17, 42] decodes 24 tokens with Top-K=32, Top-P=0.90, T=0.7 at 670-890 tok/s on CPU. | `up run -O3 examples/03_llm_architectures/main.up` |
| [04: LoRA Adapter Merge, DPO/PPO/GRPO & DQN](./04_lora_and_rl/) | Pre-merge and post-merge LoRA outputs match exactly (max_diff=0.000000); DQN selects initial action 1. | `up run -O3 examples/04_lora_and_rl/main.up` |
| [05: StandardScaler, PCA, KMeans & KNN Inference](./05_classical_ml/) | Unseen [0.20, 0.15, 0.10] projects to [-1.75, -0.01] -> class 0; [5.10, 4.90, 5.00] -> class 1. | `up run -O3 examples/05_classical_ml/main.up` |
| [06: INT8/INT4 Quantized Inference & OpenAI SSE](./06_edge_serving/) | y[0]: FP32=-1.4001, INT8=-1.4036 (max_err=0.0064), INT4=-1.4319 (max_err=0.0652) + SSE chunk stream. | `up run -O3 examples/06_edge_serving/main.up` |
| [07: HuggingFace & Kaggle Hub (Llama / Qwen / Gemma)](./07_llm_hub_llama_qwen_gemma/) | Resolves HF/Kaggle model URLs, loads cached Safetensors weights, and decodes Llama (12 tok), Qwen (12 tok), Gemma 3. | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/main.up` |
| [08: Live for-Loop ProgressBar, ASCII Chart & up.num](./08_training_viz_and_progress/) | 40 steps drop loss 0.4286 -> 0.0052; prints confusion matrix (5/6 correct) and zero-copy NdArrayView [4, 16]. | `up run -O3 examples/08_training_viz_and_progress/main.up` |
| [09: RL Suite (PPO/TD3/SAC) & Alignment (DPO/KTO/ORPO/SimPO)](./09_rl_and_llm_alignment/) | QLoRA compresses base weights 5.33x; Best-of-N scorer selects response #1 (score 0.91). | `up run -O3 examples/09_rl_and_llm_alignment/main.up` |
| [10: DDP, ZeRO-3 FSDP, Megatron TP, 1F1B PP & MoE EP](./10_distributed_parallelism/) | Sharded 2-way Megatron TP forward matches unsharded MLP exactly (max_diff=0.000000000); FSDP cuts 7B RAM 104.3 -> 13.0 GB/GPU. | `up run -O3 examples/10_distributed_parallelism/main.up` |
| [11: TPE Bayesian, GP-UCB, MedianPruner, Hyperband & PBT](./11_hpo_tuning/) | Trial #6 achieves best_loss=0.00235 (lr=0.08, hid=12, act=silu) while pruning 6 underperforming trials. | `up run -O3 examples/11_hpo_tuning/main.up` |
| [12: Atomic Checkpoints, Best-K Rotation & Exact Resume](./12_checkpointing_and_resume/) | Inference on [0.2, 0.5, -0.3, 0.8] matches before/after reload (0.46020, diff=0.000000) and converges at step 50. | `up run -O3 examples/12_checkpointing_and_resume/main.up` |
| [13: Native .upgraph Fusion, Compression & ONNX Export](./13_inference_and_graph_export/) | Zero-tape .upgraph session and ONNX round-trip both predict class 0 (parity max_diff=0.000001 for ONNX, 7.76x INT4 compression). | `up run -O3 examples/13_inference_and_graph_export/main.up` |
| [14: Experiment Tracking, Verified Artifacts & HTML Report](./14_experiment_tracking_and_report/) | Publishes verified 3-file ModelArtifact + 5,885 B HTML5 report; loaded .upgraph predicts class 1 (logits=[0.200, 0.750, 0.350, 0.500]). | `up run -O3 examples/14_experiment_tracking_and_report/main.up` |
