#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/generate_visual_notes.sh [model_dir] [input_json] [output_json]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_DIR="${1:-$WORKSPACE_ROOT/models/Qwen/Qwen3-VL-4B-Instruct}"
INPUT_JSON="${2:-$WORKSPACE_ROOT/data/support/train.json}"
OUTPUT_JSON="${3:-$WORKSPACE_ROOT/cache/visual_notes_train_all.json}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

python "$SCRIPT_DIR/generate_visual_notes.py" \
  --model-dir "$MODEL_DIR" \
  --input-json "$INPUT_JSON" \
  --output-json "$OUTPUT_JSON" \
  --workspace-root "$WORKSPACE_ROOT"
