#!/bin/bash
# Copy overlay/vllm files directly into a local vLLM v0.35.0 installation (for bare-metal or custom Dockerfiles).
# Usage: ./scripts/apply-overlay.sh [--backup] [vllm_package_dir]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKUP=0
if [ "${1:-}" = "--backup" ]; then
  BACKUP=1
  shift
fi

VLLM_DIR="${1:-$(python3 -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')}"
if [ ! -d "${VLLM_DIR}/models/deepseek_v41" ]; then
  echo "ERROR: ${VLLM_DIR} does not look like a vLLM v0.35.0 installation with deepseek_v41." >&2
  exit 1
fi

count=0
while IFS= read -r -d '' src; do
  rel="${src#${REPO_ROOT}/overlay/vllm/}"
  dst="${VLLM_DIR}/${rel}"
  mkdir -p "$(dirname "$dst")"
  if [ "$BACKUP" -eq 1 ] && [ -f "$dst" ] && [ ! -f "${dst}.orig" ]; then
    cp -p "$dst" "${dst}.orig"
  fi
  cp -p "$src" "$dst"
  count=$((count + 1))
done < <(find "${REPO_ROOT}/overlay/vllm" -type f -print0 | sort -z)

echo "Applied ${count} overlay files into ${VLLM_DIR}"
echo "Build SM90a kernels with: python3 ${REPO_ROOT}/kernels/build_exts.py"
echo "Then export HOPPER_KERNEL_BUILD_DIR=${REPO_ROOT}/kernels/build before starting vLLM."
