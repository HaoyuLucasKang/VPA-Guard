#!/bin/bash
# Launch the FastAPI defence service.
# Override host/port/workers via env vars:
#   API_HOST=0.0.0.0 API_PORT=8000 ./scripts/run_api_server.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8000}"
LOG_LEVEL="${LOG_LEVEL:-info}"

if [[ -n "${HF_CACHE_DIR:-}" ]]; then
  export HF_HOME="${HF_CACHE_DIR}"
  export HF_HUB_CACHE="${HF_CACHE_DIR}/hub"
  export TRANSFORMERS_CACHE="${HF_CACHE_DIR}/transformers"
  export SENTENCE_TRANSFORMERS_HOME="${HF_CACHE_DIR}/sentence_transformers"
fi
export TOKENIZERS_PARALLELISM=false

echo "[$(date)] launching API on ${API_HOST}:${API_PORT}"
exec uvicorn api:app \
  --host "${API_HOST}" \
  --port "${API_PORT}" \
  --log-level "${LOG_LEVEL}"
