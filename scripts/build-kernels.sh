#!/bin/bash
# Build all 24 Hopper SM90a CUDA extensions inside vllm/vllm-openai:v0.35.0.
# Usage:
#   ./scripts/build-kernels.sh                     # build all 24 extensions
#   ./scripts/build-kernels.sh hopper_mxfp4_moe_v4 # rebuild one or more extensions
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMG="${IMG:-vllm/vllm-openai:v0.35.0}"
BUILD_GPU="${BUILD_GPU:-0}"

docker run --rm --gpus "\"device=${BUILD_GPU}\"" \
  -v "${REPO_ROOT}/kernels:/opt/ds-v41-opt/kernels" \
  --entrypoint python3 \
  "$IMG" /opt/ds-v41-opt/kernels/build_exts.py "$@"
