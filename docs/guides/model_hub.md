# External Model Hub (`up.ml.hub.huggingface` & `up.ml.hub.kaggle`)

Never commit multi-hundred-MB `.safetensors` or `.gguf` weight files into Git repositories. Instead, `up.ml` provides built-in Hub clients under `up.ml.hub.huggingface` and `up.ml.hub.kaggle` that fetch open-weight checkpoints on demand into a local cache (`~/.cache/up.ml/{huggingface,kaggle}`) and load them directly into `CompactLlmModel` and `HfTokenizer`.

## HuggingFace Hub (`import up.ml.hub.huggingface`)

- **Cache directory**: `UP_ML_HF_CACHE` -> `$HF_HOME/up_ml` -> `~/.cache/up.ml/huggingface`.
- **Authentication**: Set `HF_TOKEN` (or pass `token` to `HfRepoSpec` / `hfDownloadLlm`) for gated repositories like `meta-llama/Llama-3.2-1B-Instruct` or `google/gemma-3-1b-it`.
- **Mirror / Endpoint**: Override `HF_ENDPOINT` for private registries or regional mirrors.

```up
import up.ml
import { HfRepoSpec, hfOpenWeightPresets } from up.ml.hub.huggingface

func main() {
    presets = hfOpenWeightPresets()
    spec = HfRepoSpec("HuggingFaceTB/SmolLM2-135M-Instruct", "main")
    print("presets=" + str(len(presets)))
    print("url=" + spec.fileUrl("model.safetensors"))
    print("cache=" + spec.snapshotDir())
}
```

To download and run inference in 4 lines (reusing local cache automatically on repeat runs):

```up
import file
import { compactGenerateGreedy, deviceCpu, llmInitWeights, saveSafetensorsF32 } from up.ml
import { HfRepoSpec, hfLoadCompactLlm, hfLoadTokenizer } from up.ml.hub.huggingface

func main() {
    repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
    cacheDir = file.tempDir() + "/upml_guide_hf_hub"
    snapDir = HfRepoSpec(repo, "main", cacheDir).snapshotDir()
    file.mkdirAll(snapDir)
    file.writeAll(snapDir + "/config.json", "{\"model_type\":\"llama\",\"vocab_size\":16,\"hidden_size\":8,\"intermediate_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,\"tie_word_embeddings\":true}")
    file.writeAll(snapDir + "/tokenizer.json", "{\"model\":{\"vocab\":{\"<bos>\":0,\"<eos>\":1,\"The\":2,\"Ġcapital\":3,\"Ġof\":4,\"ĠFrance\":5,\"Ġis\":6,\"ĠParis\":7}}}")
    names = ["model.embed_tokens.weight", "model.norm.weight", "model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight", "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight", "model.layers.0.mlp.down_proj.weight"]
    shapes = [[16, 8], [8], [8], [8], [8, 8], [4, 8], [4, 8], [8, 8], [16, 8], [16, 8], [8, 16]]
    datas = [llmInitWeights(128, 21), listFill(8, 1.0), listFill(8, 1.0), listFill(8, 1.0), llmInitWeights(64, 22), llmInitWeights(32, 23), llmInitWeights(32, 24), llmInitWeights(64, 25), llmInitWeights(128, 26), llmInitWeights(128, 27), llmInitWeights(128, 28)]
    _ = saveSafetensorsF32(snapDir + "/model.safetensors", names, shapes, datas)

    model = hfLoadCompactLlm(repo, deviceCpu(), "main", cacheDir)
    tk = hfLoadTokenizer(repo, "main", cacheDir)
    ids = [model.cfg.bosTokenId]
    ids.extend(tk.encode("The capital of France is"))
    out = compactGenerateGreedy(model, ids, 6)
    print("hub_cache_ok=" + str(len(out) == 6) + " arch=" + model.cfg.arch)
}
```

## Kaggle Models Hub (`import up.ml.hub.kaggle`)

- **Handle format**: `"owner/modelSlug/framework/variation[/version]"` (for example, `"google/gemma-3/transformers/gemma-3-1b-it"` or `"qwen-lm/qwen-3/transformers/0.6b"`).
- **Credentials**: Automatically resolved from `KAGGLE_USERNAME` + `KAGGLE_KEY` environment variables or `~/.kaggle/kaggle.json`.

```up
import up.ml
import { kaggleOpenWeightPresets, parseKaggleHandle } from up.ml.hub.kaggle

func main() {
    spec = parseKaggleHandle("google/gemma-3/transformers/gemma-3-1b-it")
    print("handle=" + spec.handle())
    print("download_url=" + spec.downloadUrl())
    print("presets=" + str(len(kaggleOpenWeightPresets())))
}
```

See live runnable scripts for Llama, Qwen, and Gemma (complete with `termrec` terminal recordings) in [`examples/07_llm_hub_llama_qwen_gemma/`](../../examples/07_llm_hub_llama_qwen_gemma/).
