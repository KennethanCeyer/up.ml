# up.ml Examples

Every folder below is a self-contained runnable example compiled natively with `up run -O3`.

| Example | Description | Run Command |
| --- | --- | --- |
| [Autograd MLP](./01_autograd_mlp/) | Reverse-mode tape autograd training a 2 layer SiLU MLP with Huber loss, AdamW, and cosine warmup. | `up run -O3 examples/01_autograd_mlp/main.up` |
| [CNN, RNN, and Transformer](./02_cnn_and_rnn/) | Forward activations across SimpleCnn, LSTM, GRU, and pre-norm TransformerBlock. | `up run -O3 examples/02_cnn_and_rnn/main.up` |
| [LLM Architectures](./03_llm_architectures/) | Llama 3, Qwen 3, and Gemma 3 KV-Cache decoding with Top-K and Top-P nucleus sampling. | `up run -O3 examples/03_llm_architectures/main.up` |
| [LoRA and RL](./04_lora_and_rl/) | LoRA adapter training and mergeIntoBase, DPO/PPO/GRPO objectives, and CartPole DQN rollout. | `up run -O3 examples/04_lora_and_rl/main.up` |
| [Classical ML](./05_classical_ml/) | StandardScaler, 2D PCA projection, KMeans clustering, and KNN accuracy and F1 scoring. | `up run -O3 examples/05_classical_ml/main.up` |
| [Edge Serving and Quantization](./06_edge_serving/) | INT8 and group 32 INT4 weight quantization, OpenAI SSE streaming, batch telemetry, and scoped devices. | `up run -O3 examples/06_edge_serving/main.up` |
