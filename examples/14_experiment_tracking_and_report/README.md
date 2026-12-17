# 14: Experiment Tracking, Verified Artifacts & HTML Report

Logs metrics and telemetry to JSONL/remote sinks, bundles .upgraph and ONNX files into a FNV-64a verified ModelArtifact with an HTML5 report, and runs inference from the artifact.

## Core Code

```up
tracker = ExperimentTracker(TrackerConfig("upml-vision-bench", "silu_mlp_v1", logDir))
tracker.logMetrics(ep, m)
tracker.logSystemTelemetry(ep, 0.34, 2940.0, 23.2)

art = ModelArtifact("silu_mlp_v1_0_0", ModelCard("SiLU MLP v1", "v1.0.0", "2L SiLU", "Synth"))
art.populateFromTracker(tracker, "train/loss", "val/loss")
art.attachFile("graph", gPath, "upgraph")
reportPath = ArtifactRegistry(regDir).publish(art)

# Reload published artifact & run standalone inference
logits = loadInferenceSession(gPath).run(feed)["y"]  # pred_class=1
```

## Run

```bash
up run -O3 examples/14_experiment_tracking_and_report/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_light.svg">
  <img src="./termrec_dark.svg" width="680" alt="Experiment Tracking, Verified Artifacts & HTML Report terminal recording">
</picture>

## Execution & Inference Output

Publishes verified 3-file ModelArtifact + 5,885 B HTML5 report; loaded .upgraph predicts class 1 (logits=[0.200, 0.750, 0.350, 0.500]).

```text
run_id=silu_mlp_v1_152548 status=completed total_steps=20
final_train_loss=0.03523 final_val_loss=0.05769
artifact_verified=true files_attached=3 web_report_html_bytes=5885
artifact_infer in=[32] -> logits=[0.200, 0.750, 0.350, 0.500] pred_class=1
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./tracking_report_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./tracking_report_light.svg">
  <img src="./tracking_report_dark.svg" width="640" alt="Experiment Tracking, Verified Artifacts & HTML Report up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
