#!/bin/bash
# Launch optimized DeepSeek-V4.1-Flash server on 4x H200 SXM (TP=4) using vllm/vllm-openai:v0.35.0.
# Mounts ONLY the modified overlay files and pre-built SM90a CUDA extensions.
#
# Common env overrides:
#   MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214   (or any drop-in 1214 checkpoint)
#   SERVED_MODEL_NAME=deepseek-v4.1-flash
#   VLLM_API_KEY=sk-...                             (optional; supports Bearer & x-api-key)
#   NUM_SPEC=7                                      (5, 6, 7, 8, or 9; default 7)
#   GPU_DEVICES=0,1,2,3
#   HF_CACHE_DIR=$HOME/.cache/huggingface
#   BIND_ADDR=127.0.0.1   HOST_PORT=8010
#   HF_HUB_OFFLINE=1                                (set 0 to allow HF downloads)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMG="${IMG:-vllm/vllm-openai:v0.35.0}"
CONTAINER_NAME="${CONTAINER_NAME:-ds-v41-flash-tp4}"
MODEL_ID="${MODEL_ID:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v4.1-flash}"
GPU_DEVICES="${GPU_DEVICES:-0,1,2,3}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
VLLM_CACHE_DIR="${VLLM_CACHE_DIR:-$HOME/.cache/vllm}"
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/.triton}"
TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-$HOME/.tilelang}"
BIND_ADDR="${BIND_ADDR:-127.0.0.1}"
HOST_PORT="${HOST_PORT:-8010}"
NUM_SPEC="${NUM_SPEC:-7}"
DRAFT_HEAD_QUANT="${DRAFT_HEAD_QUANT:-fp8}"
VLLM_SITE="${VLLM_SITE:-/usr/local/lib/python3.14/dist-packages/vllm}"

if [ ! -f "${REPO_ROOT}/kernels/build/hopper_mxfp4_moe_v4.so" ]; then
  echo "ERROR: SM90a kernels not built yet. Run ./scripts/build-kernels.sh first." >&2
  exit 1
fi

case "$NUM_SPEC" in
  5) CG_SIZES="[6,12,18,24,30,36,42,48,60,72,96,128,192,256,384,512]" ;;
  6) CG_SIZES="[7,14,21,28,35,42,49,56,70,84,112,128,192,256,384,512]" ;;
  7) CG_SIZES="[8,16,24,32,40,48,64,80,96,128,192,256,384,512]" ;;
  8) CG_SIZES="[9,18,27,36,45,54,72,90,108,128,192,256,384,512]" ;;
  9) CG_SIZES="[10,20,30,40,50,60,80,100,120,128,192,256,384,512]" ;;
  *) echo "Unsupported NUM_SPEC=$NUM_SPEC (use 5, 6, 7, 8, or 9)" >&2; exit 1 ;;
esac

if [ "$DRAFT_HEAD_QUANT" = "none" ] || [ "$DRAFT_HEAD_QUANT" = "bf16" ]; then
  DRAFT_HEAD_JSON="null"
else
  DRAFT_HEAD_JSON="\"${DRAFT_HEAD_QUANT}\""
fi

mkdir -p "$HF_CACHE_DIR" "$VLLM_CACHE_DIR" "$TRITON_CACHE_DIR" "$TILELANG_CACHE_DIR"

# Mount each modified/added overlay file individually onto vLLM site-packages
OVERLAY_MOUNTS=()
while IFS= read -r -d '' f; do
  rel="${f#${REPO_ROOT}/overlay/vllm/}"
  OVERLAY_MOUNTS+=(-v "${f}:${VLLM_SITE}/${rel}:ro")
done < <(find "${REPO_ROOT}/overlay/vllm" -type f -print0 | sort -z)

EXTRA_DOCKER_ARGS=()
if [ -n "${CPUSET_CPUS:-}" ]; then EXTRA_DOCKER_ARGS+=(--cpuset-cpus "$CPUSET_CPUS"); fi
if [ -n "${CPUSET_MEMS:-}" ]; then EXTRA_DOCKER_ARGS+=(--cpuset-mems "$CPUSET_MEMS"); fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
docker run -d --name "$CONTAINER_NAME" \
  --restart "${RESTART:-no}" \
  --gpus "\"device=${GPU_DEVICES}\"" \
  --ipc=host --ulimit memlock=-1 \
  "${EXTRA_DOCKER_ARGS[@]}" \
  -p "${BIND_ADDR}:${HOST_PORT}:8000" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_API_KEY="${VLLM_API_KEY:-}" \
  -e DEEPSEEK_SEARCH_API_KEY="${DEEPSEEK_SEARCH_API_KEY:-}" \
  -e DEEPSEEK_SEARCH_BASE_URL="${DEEPSEEK_SEARCH_BASE_URL:-https://api.deepseek.com/anthropic}" \
  -e DEEPSEEK_SEARCH_MODEL="${DEEPSEEK_SEARCH_MODEL:-deepseek-chat}" \
  -e DEEPSEEK_SEARCH_FORWARD_MIXED="${DEEPSEEK_SEARCH_FORWARD_MIXED:-0}" \
  -e VLLM_KEEP_PAGE_CACHE=1 \
  -e HOPPER_KERNEL_BUILD_DIR=/opt/ds-v41-opt/kernels/build \
  -e HOPPER_NO_MOE="${HOPPER_NO_MOE:-}" \
  -e HOPPER_NO_MOE_V4="${HOPPER_NO_MOE_V4:-}" \
  -e HOPPER_NO_ROUTER_V6="${HOPPER_NO_ROUTER_V6:-}" \
  -e HOPPER_NO_MHC_V3="${HOPPER_NO_MHC_V3:-}" \
  -e HOPPER_NO_LMHEAD12="${HOPPER_NO_LMHEAD12:-}" \
  -e HOPPER_NO_IDX_SM90="${HOPPER_NO_IDX_SM90:-}" \
  -e HOPPER_NO_DTAIL="${HOPPER_NO_DTAIL:-}" \
  -e HOPPER_DTAIL_BF16="${HOPPER_DTAIL_BF16:-}" \
  -e HOPPER_NO_SHARDED_RS_V3="${HOPPER_NO_SHARDED_RS_V3:-}" \
  -e HOPPER_NO_VERIFY_SEAM="${HOPPER_NO_VERIFY_SEAM:-}" \
  -e HOPPER_NO_GEMV_V7="${HOPPER_NO_GEMV_V7:-}" \
  -e HOPPER_NO_WQA_SK="${HOPPER_NO_WQA_SK:-}" \
  -e HOPPER_NO_PREFILL_MOE="${HOPPER_NO_PREFILL_MOE:-}" \
  -e HOPPER_NO_PREFILL_MISC="${HOPPER_NO_PREFILL_MISC:-}" \
  -e HOPPER_NO_PREFILL_SP="${HOPPER_NO_PREFILL_SP:-}" \
  -e HOPPER_USE_SXM_PREFILL_COMM="${HOPPER_USE_SXM_PREFILL_COMM:-}" \
  -e HOPPER_PREFILL_FP8_DENSE="${HOPPER_PREFILL_FP8_DENSE:-}" \
  -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
  -v "${VLLM_CACHE_DIR}:/root/.cache/vllm" \
  -v "${TRITON_CACHE_DIR}:/root/.triton" \
  -v "${TILELANG_CACHE_DIR}:/root/.tilelang" \
  -v "${REPO_ROOT}/kernels:/opt/ds-v41-opt/kernels:ro" \
  "${OVERLAY_MOUNTS[@]}" \
  "$IMG" "$MODEL_ID" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --tokenizer-mode deepseek_v41 \
  --tensor-parallel-size 4 \
  --max-num-batched-tokens 32768 \
  --max-num-seqs "${MAX_NUM_SEQS:-16}" \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --mm-encoder-tp-mode data \
  --engram-config '{"cpu_offload":true,"use_thp":true}' \
  --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${NUM_SPEC},\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":false,\"draft_lm_head_quantization\":${DRAFT_HEAD_JSON}}" \
  --compilation-config "{\"cudagraph_capture_sizes\":${CG_SIZES}}" \
  "$@"

echo "Started ${CONTAINER_NAME} (TP=4, GPU=${GPU_DEVICES}) -> http://${BIND_ADDR}:${HOST_PORT} (model=${SERVED_MODEL_NAME})"
