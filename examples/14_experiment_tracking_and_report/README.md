# 14 Experiment Tracking, Remote Telemetry, and Interactive HTML Training Report

Logs metrics, hyperparameters, and system telemetry with `ExperimentTracker`, packages model files and checksums into a versioned `ModelArtifact` via `ArtifactRegistry`, and generates a standalone interactive light/dark HTML5 web training report.

```bash
up run -O3 examples/14_experiment_tracking_and_report/main.up
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./tracking_report_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./tracking_report_light.svg">
  <img alt="Experiment Tracking and Artifact Report Curves" src="./tracking_report_dark.svg">
</picture>
