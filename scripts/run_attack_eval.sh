#!/bin/bash
# Run the attack-data evaluation on a manifest of (image, prompt) pairs.
#
# Activate your Python environment first (conda/venv/etc.), then run this script.
# Override defaults with environment variables, e.g.:
#   INPUT_JSON=path/to/anno.json OUTPUT_CSV=reports/r.csv ./scripts/run_attack_eval.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

INPUT_JSON="${INPUT_JSON:-data/attack_data/annotation.json}"
OUTPUT_CSV="${OUTPUT_CSV:-reports/attack_eval_report.csv}"
OUTPUT_JSON="${OUTPUT_JSON:-reports/attack_eval_report.json}"

mkdir -p "$(dirname "${OUTPUT_CSV}")" "$(dirname "${OUTPUT_JSON}")"

# HuggingFace cache (override HF_CACHE_DIR to point elsewhere)
if [[ -n "${HF_CACHE_DIR:-}" ]]; then
  export HF_HOME="${HF_CACHE_DIR}"
  export HF_HUB_CACHE="${HF_CACHE_DIR}/hub"
  export TRANSFORMERS_CACHE="${HF_CACHE_DIR}/transformers"
  export SENTENCE_TRANSFORMERS_HOME="${HF_CACHE_DIR}/sentence_transformers"
fi
export TOKENIZERS_PARALLELISM=false

# ChromaDB collection for the evaluation
export CHROMA_PERSIST_DIR="${CHROMA_PERSIST_DIR:-chroma_store}"
export CHROMA_COLLECTION_NAME="${CHROMA_COLLECTION_NAME:-attack_samples}"

echo "[$(date)] starting attack evaluation"
echo "  PROJECT_DIR=${PROJECT_DIR}"
echo "  INPUT_JSON=${INPUT_JSON}"
echo "  OUTPUT_CSV=${OUTPUT_CSV}"
echo "  OUTPUT_JSON=${OUTPUT_JSON}"
echo "  CHROMA_PERSIST_DIR=${CHROMA_PERSIST_DIR}"
echo "  CHROMA_COLLECTION_NAME=${CHROMA_COLLECTION_NAME}"

python run_attack_eval.py \
  --input_json  "${INPUT_JSON}" \
  --output_csv  "${OUTPUT_CSV}" \
  --output_json "${OUTPUT_JSON}"

echo "[$(date)] complete"
