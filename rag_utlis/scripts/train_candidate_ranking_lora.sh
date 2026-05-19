#!/usr/bin/env bash
set -euo pipefail

# Template-aware Candidate Ranking LoRA.
#
# Usage:
#   bash scripts/train_candidate_ranking_lora.sh [base_model] [train_json] [output_dir]
#
# Optional env vars:
#   CUDA_VISIBLE_DEVICES=0
#   CANDRANK_INIT_ADAPTER=/path/to/shared_adapter
#   CANDRANK_EPOCHS=2
#   CANDRANK_LR=5e-6
#   CANDRANK_GRAD_ACCUM=2
#   CANDRANK_LORA_RANK=8
#   CANDRANK_GLOBAL_FRAMES=10
#   CANDRANK_DETAIL_FRAMES=16
#   CANDRANK_TEMPORAL_FRAMES=24
#   CANDRANK_PREDICTION_FRAMES=24

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE_MODEL="${1:-$WORKSPACE_ROOT/models/Qwen/Qwen3-VL-4B-Instruct}"
TRAIN_JSON="${2:-$WORKSPACE_ROOT/data/support/train.json}"
OUTPUT_DIR="${3:-$WORKSPACE_ROOT/output/candidate_ranking/shared}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

python "$SCRIPT_DIR/train_candidate_ranking_lora.py" \
  --base-model "$BASE_MODEL" \
  --train-json "$TRAIN_JSON" \
  --output-dir "$OUTPUT_DIR" \
  --workspace-root "$WORKSPACE_ROOT"
