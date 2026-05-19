#!/usr/bin/env bash
set -euo pipefail

# Build ENIGMA/industry scene memory.
#
# Usage:
#   bash scripts/build_industry_memory.sh [model_dir] [input_json] [output_dir]
#
# Optional env vars:
#   CUDA_VISIBLE_DEVICES=0
#   INDMEM_MAX_FRAMES=16
#   INDMEM_MAX_NEW_TOKENS=512
#   INDMEM_NO_GENERATE=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_DIR="${1:-$WORKSPACE_ROOT/models/Qwen/Qwen3-VL-4B-Instruct}"
INPUT_JSON="${2:-$WORKSPACE_ROOT/data/support/train_industry.json}"
OUTPUT_DIR="${3:-$WORKSPACE_ROOT/cache/industry_memory_support}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

python "$SCRIPT_DIR/build_industry_memory.py" \
  --model-dir "$MODEL_DIR" \
  --input-json "$INPUT_JSON" \
  --output-dir "$OUTPUT_DIR" \
  --workspace-root "$WORKSPACE_ROOT"
