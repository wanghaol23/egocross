#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash inference/inference_letter_logits.sh [model_dir] [input_json] [output_json]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_DIR="${1:-$WORKSPACE_ROOT/models/industry}"
INPUT_JSON="${2:-$WORKSPACE_ROOT/EgoCross_test/test.json}"
OUTPUT_JSON="${3:-$WORKSPACE_ROOT/predictions_letter_logits.json}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

python "$SCRIPT_DIR/inference_letter_logits.py" \
  "$MODEL_DIR" \
  "$INPUT_JSON" \
  "$OUTPUT_JSON" \
  --workspace-root "$WORKSPACE_ROOT"
