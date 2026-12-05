#!/usr/bin/env bash
# Compile-check CUDA files for the T4 (sm_75) on a machine with no GPU and no nvcc: clang compiles the device code to
# PTX, NVIDIA's ptxas assembles it (and reports registers/spills per kernel), and clang syntax-checks the host code.
# CUDA_PATH must point at a CUDA include/ + nvvm/libdevice + bin/ptxas tree (e.g. assembled from the nvidia-*-cu12
# pip wheels). On Kaggle/Colab, just use nvcc instead.
#
#   CUDA_PATH=/path/to/cuda tools/cuda_check.sh L1_roofline/cuda/*.cu
set -euo pipefail
: "${CUDA_PATH:?set CUDA_PATH}"
ARCH=${ARCH:-sm_75}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for f in "$@"; do
  echo "== $f"
  inc=(-I"$(dirname "$f")" -I"$(dirname "$f")/../../L1_roofline/cuda")
  clang++ -std=c++17 -O3 -Wno-unknown-cuda-version -x cuda --cuda-path="$CUDA_PATH" --cuda-gpu-arch="$ARCH" \
    --cuda-device-only -S "${inc[@]}" "$f" -o "$tmp/k.ptx"
  "$CUDA_PATH/bin/ptxas" -arch="$ARCH" -v "$tmp/k.ptx" -o "$tmp/k.cubin" 2>&1 \
    | grep -E "Compiling entry|registers|spill" | sed -E 's/ptxas info *: //' | paste - - - \
    | awk -F'\t' '{print "   " $1 " | " $2 " | " $3}' | sed -E "s/Compiling entry function '([^']+)' for '$ARCH'/\1/"
  clang++ -std=c++17 -Wno-unknown-cuda-version -x cuda --cuda-path="$CUDA_PATH" --cuda-host-only -fsyntax-only \
    "${inc[@]}" "$f"
  echo "   host code OK"
done
