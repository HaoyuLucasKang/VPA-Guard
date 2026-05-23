#!/bin/bash
# Two-step DB initialisation:
#   1) generate_reasons.py — produce one-sentence "reason" summaries with Qwen2-VL
#   2) init_db.py          — embed each sample and write to ChromaDB
#
# Override input/output paths via env vars, e.g.:
#   INPUT_JSON=data/my_dataset/annotation.json \
#   CHROMA_DIR=chroma_store \
#   COLLECTION=attack_samples \
#   ./scripts/run_reason_initdb.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

INPUT_JSON="${INPUT_JSON:-data/attack_data/annotation.json}"
REASONS_JSON="${REASONS_JSON:-${INPUT_JSON%.json}_with_reasons.json}"
REASONS_CKPT="${REASONS_CKPT:-${REASONS_JSON%.json}.ckpt.json}"
INIT_CKPT="${INIT_CKPT:-${REASONS_JSON%.json}.init_ckpt.json}"
CHROMA_DIR="${CHROMA_DIR:-chroma_store}"
COLLECTION="${COLLECTION:-attack_samples}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2-VL-2B-Instruct}"
DEVICE="${DEVICE:-cuda}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
BATCH_SIZE="${BATCH_SIZE:-8}"

if [[ -n "${HF_CACHE_DIR:-}" ]]; then
  export HF_HOME="${HF_CACHE_DIR}"
  export HF_HUB_CACHE="${HF_CACHE_DIR}/hub"
  export TRANSFORMERS_CACHE="${HF_CACHE_DIR}/transformers"
  export SENTENCE_TRANSFORMERS_HOME="${HF_CACHE_DIR}/sentence_transformers"
fi
export TOKENIZERS_PARALLELISM=false

echo "[$(date)] step 1/2: generating reasons with ${MODEL_PATH}"
python generate_reasons.py \
  --input_json      "${INPUT_JSON}" \
  --output_json     "${REASONS_JSON}" \
  --checkpoint_path "${REASONS_CKPT}" \
  --model_path      "${MODEL_PATH}" \
  --device          "${DEVICE}" \
  --max_new_tokens  "${MAX_NEW_TOKENS}"

echo "[$(date)] step 2/2: embedding samples and writing to ChromaDB"
python init_db.py \
  --input_json      "${REASONS_JSON}" \
  --chroma_dir      "${CHROMA_DIR}" \
  --collection      "${COLLECTION}" \
  --checkpoint_path "${INIT_CKPT}" \
  --device          "${DEVICE}" \
  --batch_size      "${BATCH_SIZE}"

echo "[$(date)] complete"
