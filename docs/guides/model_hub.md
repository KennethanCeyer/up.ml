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

```up no-run
import { compactGenerateGreedy, deviceAuto } from up.ml
import { hfLoadCompactLlm, hfLoadTokenizer } from up.ml.hub.huggingface

func main() {
    model = hfLoadCompactLlm("HuggingFaceTB/SmolLM2-135M-Instruct", deviceAuto())
    tk = hfLoadTokenizer("HuggingFaceTB/SmolLM2-135M-Instruct")
    ids = [model.cfg.bosTokenId]
    ids.extend(tk.encode("The capital of France is"))
    print("The capital of France is" + tk.decode(compactGenerateGreedy(model, ids, 12)))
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
