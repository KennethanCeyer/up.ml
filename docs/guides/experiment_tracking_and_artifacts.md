# Experiment Tracking and Web Model Artifact Reports

This guide explains how to log training runs locally and remotely with `ExperimentTracker`, register verified model bundles with `ArtifactRegistry`, and generate standalone interactive HTML5 training reports.

## Local NDJSON and Remote Telemetry Sinks

`ExperimentTracker` records hyperparameters, tags, scalar metrics, system telemetry (`sys/step_ms`, `sys/throughput`, `sys/rss_mb`), and artifact references. Each flush appends structured NDJSON locally and optionally posts batched JSON payloads to a remote endpoint:

- `TrackerSinkKind.HttpWebhook` for custom internal HTTP collectors
- `TrackerSinkKind.MlflowRest` for MLflow REST v2 compatible metric batches
- `TrackerSinkKind.WandbCompatible` for W&B compatible telemetry ingestion

When `offlineFallback` is enabled and a remote endpoint is unreachable, batches append to `<runId>.offline_queue.jsonl` so training continues without data loss.

## Rendered HTML5 Training Report

Running `up run -O3 examples/14_experiment_tracking_and_report/main.up` logs 20 training epochs, bundles the `.upgraph` and `.onnx` exports with FNV-64a digests, and emits a single-file `report.html` that opens offline in any browser:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/artifact_report_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../assets/artifact_report_light.png">
    <img src="../assets/artifact_report_light.png" alt="Rendered up.ml HTML5 model artifact report" width="760">
  </picture>
</p>

The rendered report displays artifact identity, parameter count, graph node count, verified file count, a theme toggle for Light and Dark modes, animated training and validation loss curves, a Metrics and Parameters tab, and a Verified File Digests tab.

Verified execution output from `examples/14_experiment_tracking_and_report/main.up`:

```text
run_id=silu_mlp_v1_619512 status=completed total_steps=20
final_train_loss=0.03523 final_val_loss=0.05769
artifact_verified=true files_attached=3
web_report_html_bytes=5885
```

## Runnable Tracking and Artifact Publishing Example

```up
import { ArtifactRegistry, ExperimentTracker, ModelArtifact, ModelCard, TrackerConfig } from up.ml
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

    card = ModelCard("Vision MLP", "v1.0.0", "2 Layer SiLU MLP", "Synthetic")
    art = ModelArtifact("vision_mlp_v1", card)
    art.populateFromTracker(tracker, "train/loss", "val/loss")
    reg = ArtifactRegistry(dir + "/registry")
    reportPath = reg.publish(art)
    print("status=" + summ.status + " verified=" + str(reg.verifyArtifact("vision_mlp_v1")) + " report_bytes=" + str(len(file.readAll(reportPath))))
}
```

Expected output:

```text
status=completed verified=true report_bytes=5241
```

See the full program and generated loss plot in [examples/14_experiment_tracking_and_report/main.up](../../examples/14_experiment_tracking_and_report/main.up).
