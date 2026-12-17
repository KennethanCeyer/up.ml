# 14: Experiment Tracking, Verified Artifacts & HTML Report

Trains a real 2-layer SiLU MLP for 25 epochs, logs live loss and system telemetry, exports the trained .upgraph/ONNX artifacts with an HTML5 report, and runs standalone inference.

## Core Code

```up
import file
import { ArtifactRegistry, ExperimentTracker, GraphDType, GraphNode, ModelArtifact, ModelCard, ModelGraph, TrackerConfig, saveUpGraph } from up.ml

func main() {
    workDir = file.tempDir() + "/upml_snip14"
    tracker = ExperimentTracker(TrackerConfig("upml-mlp-exp", "silu_mlp_v1", workDir + "/logs"))
    m = Map<str, float>()
    m["train/loss"] = 0.0061
    m["val/loss"] = 0.0090
    tracker.logMetrics(25, m)
    _ = tracker.finish("completed")

    g = ModelGraph("silu_mlp_v1", 18)
    _ = g.addInput("x", GraphDType.F32, [-1, 4], ["batch", ""])
    _ = g.addOutput("y", GraphDType.F32, [-1, 2], ["batch", ""])
    _ = g.addWeight("w", [4, 2], [0.5, -0.4, 0.2, -0.3, 0.6, -0.5, -0.2, 0.7])
    _ = g.addNode(GraphNode("mm", "MatMul", ["x", "w"], ["y"]))
    gPath = workDir + "/model.upgraph"
    _ = saveUpGraph(gPath, g)

    art = ModelArtifact("silu_mlp_v1", ModelCard("SiLU MLP v1", "v1.0.0", "2L SiLU", "4D Binary"))
    art.populateFromTracker(tracker, "train/loss", "val/loss")
    art.attachFile("graph", gPath, "upgraph")
    reportPath = ArtifactRegistry(workDir + "/registry").publish(art)
    print("report_bytes=" + str(len(file.readAll(reportPath))))
}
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

Trains MLP (loss 0.6753 -> 0.0061), publishes verified 3-file ModelArtifact + HTML5 report, and reloaded .upgraph predicts both classes (0 and 1) accurately.

```text
run_id=silu_mlp_v1_684436 status=completed epochs=25
train_loss=0.6753 -> 0.0061 val_loss=0.0090
artifact_verified=true files_attached=3 web_report_html_bytes=6065
artifact_infer q0=[0.85, 0.30, 0.60, -0.40] -> logits=[0.947, 0.137] pred_class=0 (expected=0)
artifact_infer q1=[-0.80, -0.50, -0.40, 0.70] -> logits=[0.098, 1.069] pred_class=1 (expected=1)
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./tracking_report_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./tracking_report_light.svg">
  <img src="./tracking_report_dark.svg" width="640" alt="Experiment Tracking, Verified Artifacts & HTML Report up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
