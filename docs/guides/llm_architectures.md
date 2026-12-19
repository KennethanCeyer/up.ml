# LLM Architectures & External Hub Weight Loading (LaTeX Theory & Step-by-Step Guide)

`up.ml` implements 3 major open-weight decoder-only Transformer families (**Llama**, **Qwen 2/2.5/3**, and **Gemma 2/3**) with full KV-Cache incremental decoding, packed BF16 lookup-table matvec, and zero-weight-in-git external loaders (`up.ml.hub.huggingface` and `up.ml.hub.kaggle`).

---

## 1. Core Transformer Mathematics (LaTeX Derivations)

### 1.1 RMSNorm (and Gemma's `(1 + w)` Offset)

Instead of subtracting the mean as in LayerNorm, modern LLMs normalize purely by the Root Mean Square of each hidden vector $x \in \mathbb{R}^{d}$:

$$\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}} \odot \gamma$$

- **Llama & Qwen**: $\gamma = w$ (initialized to $1$).
- **Gemma 2 / 3**: $\gamma = 1 + w$ (stored weights are zero-centered; `plusOne = true` in `rmsNormVec`) and input embeddings are scaled by $\sqrt{d_{\text{model}}}$.

### 1.2 Rotary Position Embeddings (RoPE)

RoPE encodes token position $m$ by rotating each consecutive pair $(x_{2i}, x_{2i+1})$ of a query or key head by angle $m \theta_i$:

$$\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}, \qquad \theta_i = \theta_{\text{base}}^{-2i / d_{\text{head}}}$$

Because rotation matrices satisfy $R_{\Theta, m}^{\top} R_{\Theta, n} = R_{\Theta, n - m}$, inner products $q_m^{\top} k_n$ depend purely on the **relative distance** $(n - m)$. Llama 3 uses $\theta_{\text{base}} = 500{,}000$, Qwen 2.5/3 uses $1{,}000{,}000$, and Gemma 3 alternates local ($\theta = 10{,}000$) and global ($\theta = 1{,}000{,}000$) layers.

### 1.3 Grouped-Query Attention (GQA) & Incremental KV-Cache

With $H_q$ query heads sharing $H_{kv} \le H_q$ key-value heads (group size $g = H_q / H_{kv}$), head $h$ attends to KV head $\lfloor h / g \rfloor$:

$$\operatorname{Attn}(q_t^{(h)}, K_{1:t}, V_{1:t}) = \operatorname{softmax}\!\left(\frac{q_t^{(h)} K_{1:t}^{(\lfloor h/g \rfloor)\top}}{\sqrt{d_{\text{head}}}}\right) V_{1:t}^{(\lfloor h/g \rfloor)}$$

By caching $(K_{1:t-1}, V_{1:t-1})$ inside `KvCache`, generating token $t$ computes only **one** new projection $(q_t, k_t, v_t)$, reducing per-token decoding complexity from $O(t^2 d)$ to **$O(t d)$** while GQA cuts KV-Cache memory by $H_q / H_{kv}$.

### 1.4 Gated Feed-Forward Networks (SwiGLU & GeGLU)

$$\operatorname{FFN}_{\text{SwiGLU}}(x) = W_{\text{down}}\!\left(\operatorname{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\right), \qquad \operatorname{SiLU}(u) = \frac{u}{1 + e^{-u}}$$

Gemma 2/3 replaces $\operatorname{SiLU}$ with the tanh-approximated GELU ($\operatorname{GeGLU}$).

### 1.5 Temperature, Top-K, and Top-P (Nucleus) Sampling

At decode step $t$, temperature $\tau > 0$ rescales logits $p_i = \operatorname{softmax}(z / \tau)_i$; Top-K keeps only the $K$ highest-probability tokens; Top-P keeps the smallest sorted subset $V^{(p)}$ whose cumulative mass satisfies $\sum_{i \in V^{(p)}} p_i \ge p$, then renormalizes before sampling.

---

## 2. Supported Model Families

| Family | Architectural Features | Config Factory | Runnable Hub Script |
| --- | --- | --- | --- |
| **Llama** (Llama 2 / 3 / 3.2, SmolLM2) | Pre-RMSNorm, RoPE, Grouped-Query Attention (GQA), SwiGLU MLP, optional tied embeddings | `llamaConfig(...)` / `loadLlmConfig(...)` | [`llama_hf.up`](../../examples/07_llm_hub_llama_qwen_gemma/llama_hf.up) |
| **Qwen** (Qwen 2 / 2.5 / 3) | Pre-RMSNorm (`1e-6`), RoPE (`theta=1e6`), GQA with QKV biases (Qwen 2/2.5) and QK-RMSNorm (Qwen 3), SwiGLU MLP | `qwenConfig(...)` / `loadLlmConfig(...)` | [`qwen_hf.up`](../../examples/07_llm_hub_llama_qwen_gemma/qwen_hf.up) |
| **Gemma** (Gemma 2 / 3) | `sqrt(hidden_size)` embedding scaling, `(1 + w)` RMSNorm, QK-Norm, pre & post attention/FFN norms, GeGLU (`gelu_tanh`), local (`10000`) + global (`1000000`) RoPE | `gemmaConfig(...)` / `loadLlmConfig(...)` | [`gemma_hf.up`](../../examples/07_llm_hub_llama_qwen_gemma/gemma_hf.up) / [`gemma_kaggle.up`](../../examples/07_llm_hub_llama_qwen_gemma/gemma_kaggle.up) |

---

## 3. Step-by-Step Implementation: Building & Decoding a Decoder-Only LLM

1. **Step 1**: Verify `rmsNormVec` (standard vs Gemma `+1` offset) and `applyRopeInPlace` on a single head vector.
2. **Step 2**: Construct a compact GQA decoder (`qwenConfig` with QK-Norm enabled) and allocate `LlmModel`.
3. **Step 3**: Generate tokens with incremental `KvCache` using both deterministic greedy decoding (`llmGenerateGreedy`) and Top-K/Top-P nucleus sampling (`llmGenerateSampled`).

```up
import { LlmModel, applyRopeInPlace, deviceCpu, llmGenerateGreedy, llmGenerateSampled, qwenConfig, rmsNormVec } from up.ml

func main() {
    # Step 1: RMSNorm and RoPE primitives
    normed = rmsNormVec([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0], 1e-6, false)
    qHead = [1.0, 0.0, 1.0, 0.0]
    applyRopeInPlace(qHead, 1, 4, 3, 10000.0)

    # Step 2: Instantiate a GQA + QK-Norm + SwiGLU decoder model
    cfg = qwenConfig(256, 32, 64, 2, 4, 2, true)
    model = LlmModel(cfg, deviceCpu(), 42)

    # Step 3: Incremental KV-Cache greedy & nucleus (Top-K=20, Top-P=0.9) decode
    greedyIds = llmGenerateGreedy(model, [1, 12, 24], 8)
    sampledIds = llmGenerateSampled(model, [1, 12, 24], 8, 0.8, 20, 0.90, 2025)
    print("norm0=" + formatFloat(normed[0], 3) + " rope0=" + formatFloat(qHead[0], 3) + " greedy=" + str(len(greedyIds)) + " sampled=" + str(len(sampledIds)))
}
```

## 4. Loading Real Open-Weight Checkpoints Externally (Zero Weights in Git)

Use `up.ml.hub.huggingface` (`hfLoadCompactLlm`, `hfLoadTokenizer`) or `up.ml.hub.kaggle` (`kaggleLoadCompactLlm`, `kaggleLoadTokenizer`) so checkpoints are fetched on demand into `~/.cache/up.ml/` instead of stored in your repository:

```up
import file
import { compactGenerateGreedy, deviceCpu, llmInitWeights, saveSafetensorsF32 } from up.ml
import { HfRepoSpec, hfLoadCompactLlm, hfLoadTokenizer } from up.ml.hub.huggingface

func main() {
    repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
    cacheDir = file.tempDir() + "/upml_guide_hf_arch"
    snapDir = HfRepoSpec(repo, "main", cacheDir).snapshotDir()
    file.mkdirAll(snapDir)
    file.writeAll(snapDir + "/config.json", "{\"model_type\":\"llama\",\"vocab_size\":16,\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,\"tie_word_embeddings\":true}")
    file.writeAll(snapDir + "/tokenizer.json", "{\"model\":{\"vocab\":{\"<bos>\":0,\"<eos>\":1,\"The\":2,\"Ġcapital\":3,\"Ġof\":4,\"ĠFrance\":5,\"Ġis\":6,\"ĠParis\":7}}}")
    names = ["model.embed_tokens.weight", "model.norm.weight", "model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight", "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight", "model.layers.0.mlp.down_proj.weight"]
    shapes = [[16, 8], [8], [8], [8], [8, 8], [4, 8], [4, 8], [8, 8], [16, 8], [16, 8], [8, 16]]
    datas = [llmInitWeights(128, 11), listFill(8, 1.0), listFill(8, 1.0), listFill(8, 1.0), llmInitWeights(64, 12), llmInitWeights(32, 13), llmInitWeights(32, 14), llmInitWeights(64, 15), llmInitWeights(128, 16), llmInitWeights(128, 17), llmInitWeights(128, 18)]
    _ = saveSafetensorsF32(snapDir + "/model.safetensors", names, shapes, datas)

    tk = hfLoadTokenizer(repo, "main", cacheDir)
    model = hfLoadCompactLlm(repo, deviceCpu(), "main", cacheDir)
    prompt = "The capital of France is"
    ids = [model.cfg.bosTokenId]
    ids.extend(tk.encode(prompt))
    out = compactGenerateGreedy(model, ids, 6)
    print("repo=" + repo + " decoded=" + str(len(out)))
}
```

`CompactLlmModel` keeps `BF16` and `F32` weights in compact raw `Bytes` buffers and decodes `BF16` via a 64K entry lookup table (`buildBf16Lut`) so 135M to 500M parameter models fit in 270 to 975 MB RSS.

### Verified Real-Weight Runs (Linux x86_64, LLVM `-O3`, via `up.ml.hub.huggingface`)

| Checkpoint | Arch | Vocab | Peak RSS | Generated Continuation | Recording |
| --- | --- | ---: | ---: | --- | --- |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `llama` (30L) | 49,152 | 273.4 MB | `"The capital of France is the city of Paris, a city of 2"` | [`termrec_llama`](../../examples/07_llm_hub_llama_qwen_gemma/README.md) |
| `Qwen/Qwen2.5-0.5B-Instruct` | `qwen2` (24L) | 151,936 | 975.4 MB | `"The capital of France is Paris. It is the largest city in"` | [`termrec_qwen`](../../examples/07_llm_hub_llama_qwen_gemma/README.md) |
| `unsloth/gemma-3-270m-it` | `gemma3_text` (18L) | 262,144 | 569.4 MB | Full 18 layer BF16 Gemma 3 KV-Cache decode | [`termrec_gemma`](../../examples/07_llm_hub_llama_qwen_gemma/README.md) |
