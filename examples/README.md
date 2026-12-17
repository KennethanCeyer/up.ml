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
| [02: Conv2d, LSTM, GRU & Transformer Forward](./02_cnn_and_rnn/) | SimpleCnn([1,6,6]) outputs logits [-0.3575, 0.8714] -> pred_class=1; LSTM, GRU, and Transformer emit hidden states. | `up run -O3 examples/02_cnn_and_rnn/main.up` |
| [03: Micro-LLM Architecture Decode (0.5M Random Init)](./03_llm_architectures/) | Micro-config (504,672 random params, 4L d=96 V=1024) decodes 24 tokens with Top-K=32, Top-P=0.90, T=0.7. For real 135M-500M HF CPU speeds (0.16-0.28 tok/s), see example 07. | `up run -O3 examples/03_llm_architectures/main.up` |
| [04: LoRA Adapter Merge, DPO/PPO/GRPO & DQN](./04_lora_and_rl/) | Pre-merge and post-merge LoRA outputs match exactly (max_diff=0.000000); DQN selects initial action 1. | `up run -O3 examples/04_lora_and_rl/main.up` |
| [05: StandardScaler, PCA, KMeans & KNN Inference](./05_classical_ml/) | Unseen [0.20, 0.15, 0.10] projects to [-1.75, -0.01] -> class 0; [5.10, 4.90, 5.00] -> class 1. | `up run -O3 examples/05_classical_ml/main.up` |
| [06: INT8/INT4 Quantized Inference & OpenAI SSE](./06_edge_serving/) | y[0]: FP32=-1.4001, INT8=-1.4036 (max_err=0.0064), INT4=-1.4319 (max_err=0.0652); queue records measured CPU matvec latency. | `up run -O3 examples/06_edge_serving/main.up` |
| [07: HuggingFace & Kaggle Hub (Llama / Qwen / Gemma)](./07_llm_hub_llama_qwen_gemma/) | Real HF checkpoints decode 'The capital of France is Paris...' at 0.16-0.28 tok/s on single-thread CPU; main.up verifies offline Safetensors caching on a 5.2K-param fixture. | `up run -O3 examples/07_llm_hub_llama_qwen_gemma/main.up` |
| [08: Live for-Loop ProgressBar, ASCII Chart & up.num](./08_training_viz_and_progress/) | 40 steps drop loss 0.4286 -> 0.0052; computes 6/6 sign-classification confusion matrix from trained outputs and shares NdArrayView [4, 16]. | `up run -O3 examples/08_training_viz_and_progress/main.up` |
| [09: RL Suite (PPO/TD3/SAC) & Alignment (DPO/KTO/ORPO/SimPO)](./09_rl_and_llm_alignment/) | QLoRA compresses base weights 5.33x; Best-of-N scorer selects response #1 (score 0.91). | `up run -O3 examples/09_rl_and_llm_alignment/main.up` |
| [10: In-Process TP/FSDP Collective Verification & 7B Memory Model](./10_distributed_parallelism/) | In-process 4-rank Megatron TP matches unsharded matmul exactly (max_diff=0.000000000); analytical FSDP cuts 7B static RAM 104.3 -> 13.0 GB/GPU. | `up run -O3 examples/10_distributed_parallelism/main.up` |
| [11: TPE Bayesian, GP-UCB, MedianPruner, Hyperband & PBT](./11_hpo_tuning/) | Trial #6 achieves best_loss=0.00235 (lr=0.08, hid=12, act=silu) while pruning 6 underperforming trials. | `up run -O3 examples/11_hpo_tuning/main.up` |
| [12: Atomic Checkpoints, Best-K Rotation & Exact Resume](./12_checkpointing_and_resume/) | Inference on [0.2, 0.5, -0.3, 0.8] matches before/after reload (0.46020, diff=0.000000) and converges at step 50. | `up run -O3 examples/12_checkpointing_and_resume/main.up` |
| [13: Native .upgraph Fusion, Compression & ONNX Export](./13_inference_and_graph_export/) | Zero-tape .upgraph session and ONNX round-trip both predict class 0 (ONNX parity max_diff=0.000001, 7.76x INT4 compression). | `up run -O3 examples/13_inference_and_graph_export/main.up` |
| [14: Experiment Tracking, Verified Artifacts & HTML Report](./14_experiment_tracking_and_report/) | Trains MLP (loss 0.6753 -> 0.0061), publishes verified 3-file ModelArtifact + HTML5 report, and reloaded .upgraph predicts both classes (0 and 1) accurately. | `up run -O3 examples/14_experiment_tracking_and_report/main.up` |
