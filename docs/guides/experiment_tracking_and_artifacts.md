# Experiment Tracking, Remote Telemetry, and Interactive Model Artifact Reports

`up.ml` includes built-in experiment tracking (`src/tracking.up`) and versioned model artifact reporting (`src/artifacts.up`) so teams can monitor training runs remotely and share interactive web reports without external SaaS lock-in.

## Local JSONL and Remote Telemetry Sinks

`ExperimentTracker` buffers hyperparameters, tags, scalar metrics, system telemetry (`sys/step_ms`, `sys/throughput`, `sys/rss_mb`), and artifact references. Every flush appends structured NDJSON locally and optionally posts batched JSON payloads to:

- `TrackerSinkKind.HttpWebhook` (custom internal HTTP collector)
- `TrackerSinkKind.MlflowRest` (MLflow REST v2 compatible JSON batch)
- `TrackerSinkKind.WandbCompatible` (W&B compatible telemetry batch)

If a remote endpoint is temporarily unreachable, `offlineFallback = true` automatically appends the batch to `<runId>.offline_queue.jsonl` so zero training data is lost.

```up
import up.ml
import file

func main() {
    dir = file.tempDir() + "/upml_track_guide"
    cfg = TrackerConfig("vision-exp", "mlp_run_01", dir + "/logs")
    tracker = ExperimentTracker(cfg)
    tracker.logParam("optimizer", "AdamW")
    tracker.logParam("lr", "0.015")

    for step in range(1, 6) {
        tracker.logMetric(step, "train/loss", 1.0 / float(step))
        tracker.logMetric(step, "val/loss", 1.1 / float(step))
        tracker.logSystemTelemetry(step, 0.35, 2850.0, 23.4)
    }
    summ = tracker.finish("completed")
    print("status=" + summ.status + " steps=" + str(summ.totalSteps))
}
```

## Versioned Model Artifacts and Interactive HTML5 Web Reports

`ArtifactRegistry.publish()` packages a `ModelCard`, hyperparameters, evaluation metrics, training curves, graph topology, and FNV-64a digests of every attached `.upgraph`, `.onnx`, or `.safetensors` file into a verified `artifact.json` manifest and a **self-contained interactive HTML5 web report (`report.html`)**.

The generated web report includes:

- Monochrome light and dark theme toggle
- Animated SVG training and validation loss curves
- Interactive tabs for Curves, Metrics and Hyperparameters, and Verified File Digests
- Zero external CDN dependencies so reports open offline anywhere

See `examples/14_experiment_tracking_and_report/main.up` for a complete runnable workflow.
