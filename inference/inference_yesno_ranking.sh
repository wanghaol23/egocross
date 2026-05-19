#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash inference/inference_yesno_ranking.sh
#   bash inference/inference_yesno_ranking.sh /path/to/model_dir /path/to/input.json /path/to/output.json
#
# Optional env vars:
#   CUDA_VISIBLE_DEVICES=0
#   MAX_SAMPLES=0
#   ID_LIST=/path/to/hard_sample_ids.json
#   YESNO_MAX_FRAMES=8
#   YESNO_DETAIL_MAX_FRAMES=16
#   YESNO_ALPHA=0.5
#   YESNO_TEXT_PRIOR=0          # keep disabled to match listwise training
#   YESNO_SCORE_MODE=next-token # same Yes/No scorer used during training
#   YESNO_SAVE_DETAILS=1
#   YESNO_YES_CANDIDATES='Yes, Yes'
#   YESNO_NO_CANDIDATES='No, No'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${1:-/share/home/group5/workspace_egocross/output/yesno_listwise_experts}"
INPUT_JSON="${2:-/share/home/group5/workspace_egocross/EgoCross_test/test.json}"
OUTPUT_JSON="${3:-/share/home/group5/workspace_egocross/predictions_yesno_listwise_experts.json}"
WORKSPACE_ROOT="/share/home/group5/workspace_egocross"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export YESNO_MAX_FRAMES="${YESNO_MAX_FRAMES:-8}"
export YESNO_DETAIL_MAX_FRAMES="${YESNO_DETAIL_MAX_FRAMES:-16}"
export YESNO_TEXT_PRIOR="${YESNO_TEXT_PRIOR:-0}"
export YESNO_SCORE_MODE="${YESNO_SCORE_MODE:-next-token}"
export YESNO_YES_CANDIDATES="${YESNO_YES_CANDIDATES:-Yes, Yes}"
export YESNO_NO_CANDIDATES="${YESNO_NO_CANDIDATES:-No, No}"

python "$SCRIPT_DIR/inference_yesno_ranking.py" \
  "$MODELS_DIR" \
  "$INPUT_JSON" \
  "$OUTPUT_JSON" \
  --workspace-root "$WORKSPACE_ROOT"
