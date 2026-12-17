#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/native/up_ml_kernels.c"
CC_BIN="${CC:-cc}"
if ! command -v "$CC_BIN" >/dev/null 2>&1; then
  if command -v gcc >/dev/null 2>&1; then CC_BIN=gcc
  elif command -v clang >/dev/null 2>&1; then CC_BIN=clang
  else echo "error: no C compiler found (cc/gcc/clang)" >&2; exit 1; fi
fi
OS="$(uname -s)"
ARCH_FLAGS="-march=native"
if [ "$OS" = "Darwin" ]; then
  OUT="$ROOT/native/libup_ml_native.dylib"
  if [ "$(uname -m)" = "arm64" ]; then ARCH_FLAGS="-mcpu=native"; fi
  "$CC_BIN" -O3 $ARCH_FLAGS -shared -fPIC -Wall -Wextra "$SRC" -lm -o "$OUT"
else
  OUT="$ROOT/native/libup_ml_native.so"
  "$CC_BIN" -O3 $ARCH_FLAGS -shared -fPIC -Wall -Wextra "$SRC" -lm -o "$OUT"
fi
echo "built $OUT"
