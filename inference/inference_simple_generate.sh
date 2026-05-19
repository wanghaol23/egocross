#!/usr/bin/env bash
set -euo pipefail

# Single-pass generate baseline. No TTA, no logprob fusion.
#
# Usage:
#   bash inference/inference_simple_generate.sh /path/to/model /path/to/input.json /path/to/output.json
#
# Optional env vars:
#   CUDA_VISIBLE_DEVICES=0
#   MAX_FRAMES=16
#   MAX_NEW_TOKENS=8
#   MAX_SAMPLES=0
#   SIMPLE_SAVE_DETAILS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${1:-/share/home/group5/workspace_egocross/output/sweep_all/epoch_10}"
INPUT_JSON="${2:-/share/home/group5/workspace_egocross/EgoCross_test/test.json}"
OUTPUT_JSON="${3:-/share/home/group5/workspace_egocross/predictions_simple_generate.json}"
WORKSPACE_ROOT="/share/home/group5/workspace_egocross"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

python "$SCRIPT_DIR/inference_simple_generate.py" \
  "$MODELS_DIR" \
  "$INPUT_JSON" \
  "$OUTPUT_JSON" \
  --workspace-root "$WORKSPACE_ROOT"
