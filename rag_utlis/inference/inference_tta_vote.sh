#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash inference_tta_vote.sh
#   bash inference_tta_vote.sh /path/to/model_dir /path/to/EgoCross_test/test.json /path/to/output.json
#
# Optional env vars:
#   CUDA_VISIBLE_DEVICES=0
#   MAX_FRAMES=24
#   MAX_NEW_TOKENS=1024
#   MAX_SAMPLES=0
#   TTA_STRATEGIES="uniform,early,late,first_middle_last"
#   TTA_WINDOWS=0
#   TTA_SAVE_DETAILS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${1:-/share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10}"
TEST_JSON="${2:-/share/home/group5/workspace_egocross/EgoCross_test/test.json}"
OUTPUT_JSON="${3:-/share/home/group5/workspace_egocross/predictions_tta_vote.json}"
WORKSPACE_ROOT="/share/home/group5/workspace_egocross"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

python "$SCRIPT_DIR/inference_tta_vote.py" \
  "$MODELS_DIR" \
  "$TEST_JSON" \
  "$OUTPUT_JSON" \
  --workspace-root "$WORKSPACE_ROOT"
