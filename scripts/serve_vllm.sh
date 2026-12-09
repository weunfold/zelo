#!/usr/bin/env bash
set -euo pipefail

# Serve weunfold/zelo (omni-modal Qwen3_5ForConditionalGeneration, 4.54B) via vLLM.
# Usage:
#   ./scripts/serve_vllm.sh
#   QUANTIZATION=fp8 PORT=8000 ./scripts/serve_vllm.sh weunfold/zelo

MODEL_ID="${1:-${MODEL_ID:-weunfold/zelo}}"
SERVED_NAME="${SERVED_NAME:-weunfold/zelo}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
QUANTIZATION="${QUANTIZATION:-}"
TP_SIZE="${TP_SIZE:-1}"

ARGS=(
  "${MODEL_ID}"
  --served-model-name "${SERVED_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --dtype "${DTYPE}"
  --max-model-len "${MAX_MODEL_LEN}"
  --tensor-parallel-size "${TP_SIZE}"
)

if [[ -n "${QUANTIZATION}" ]]; then
  ARGS+=(--quantization "${QUANTIZATION}")
fi

exec vllm serve "${ARGS[@]}"
