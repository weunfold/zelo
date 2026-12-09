#!/usr/bin/env bash
set -euo pipefail

# Serve weunfold/zelo (omni-modal Qwen3_5ForConditionalGeneration, 4.54B) via SGLang.
# Usage:
#   ./scripts/serve_sglang.sh
#   QUANTIZATION=fp8 PORT=30000 ./scripts/serve_sglang.sh weunfold/zelo

MODEL_ID="${1:-${MODEL_ID:-weunfold/zelo}}"
SERVED_NAME="${SERVED_NAME:-weunfold/zelo}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
DTYPE="${DTYPE:-bfloat16}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
QUANTIZATION="${QUANTIZATION:-}"
TP_SIZE="${TP_SIZE:-1}"

ARGS=(
  --model-path "${MODEL_ID}"
  --served-model-name "${SERVED_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --dtype "${DTYPE}"
  --context-length "${CONTEXT_LENGTH}"
  --tp "${TP_SIZE}"
)

if [[ -n "${QUANTIZATION}" ]]; then
  ARGS+=(--quantization "${QUANTIZATION}")
fi

exec python3 -m sglang.launch_server "${ARGS[@]}"
