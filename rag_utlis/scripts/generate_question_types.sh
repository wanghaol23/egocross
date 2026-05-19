#!/usr/bin/env bash
set -euo pipefail

# Support-only question type cache generation.
# Usage:
#   bash scripts/generate_question_types.sh [input_json] [output_json]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
INPUT_JSON="${1:-$WORKSPACE_ROOT/data/support/train.json}"
OUTPUT_JSON="${2:-$WORKSPACE_ROOT/cache/question_types_support.json}"
MODEL_DIR="${MODEL_DIR:-$WORKSPACE_ROOT/models/Qwen/Qwen3-VL-4B-Instruct}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

python "$SCRIPT_DIR/generate_question_types.py" \
  --model-dir "$MODEL_DIR" \
  --input-json "$INPUT_JSON" \
  --output-json "$OUTPUT_JSON" \
  --workspace-root "$WORKSPACE_ROOT"
