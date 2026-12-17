#!/usr/bin/env bash
set -euo pipefail

# Ensure TensorFlow CPU is installed in the isolated GCP bench-venv alongside PyTorch, JAX, and ONNX Runtime
VENV_PIP="${BENCH_VENV:-$HOME/bench-venv}/bin/pip"
if [ -x "$VENV_PIP" ]; then
  if ! "${BENCH_VENV:-$HOME/bench-venv}/bin/python" -c "import tensorflow" >/dev/null 2>&1; then
    echo "[run_n2] Installing tensorflow-cpu into bench-venv for full ML peer coverage..."
    "$VENV_PIP" install -q tensorflow-cpu || echo "[run_n2] WARN: tensorflow-cpu install skipped"
  fi
fi

node benchmarks/run_n2_ml_peers.mjs "$@"
