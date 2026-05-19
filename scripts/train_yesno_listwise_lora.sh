#!/usr/bin/env bash
set -euo pipefail

# Minimal shared LoRA training for Option-conditioned Yes/No Listwise Ranking.
#
# Optional env vars:
#   CUDA_VISIBLE_DEVICES=0
#   YESNO_MAX_FRAMES=8
#   YESNO_EPOCHS=3
#   YESNO_LR=1e-5
#   YESNO_GRAD_ACCUM=8
#   YESNO_LORA_RANK=4
#   YESNO_LORA_ALPHA=8
#   YESNO_LORA_DROPOUT=0.1
#   YESNO_TRAIN_YES_CANDIDATES='Yes, Yes'
#   YESNO_TRAIN_NO_CANDIDATES='No, No'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="/share/home/group5/workspace_egocross"
BASE_MODEL="${1:-$WORKSPACE_ROOT/models/Qwen/Qwen3-VL-4B-Instruct}"
TRAIN_JSON="${2:-$WORKSPACE_ROOT/data/support/train.json}"
OUTPUT_DIR="${3:-$WORKSPACE_ROOT/output/yesno_listwise_lora/epoch_3}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

python "$SCRIPT_DIR/train_yesno_listwise_lora.py" \
  --base-model "$BASE_MODEL" \
  --train-json "$TRAIN_JSON" \
  --output-dir "$OUTPUT_DIR" \
  --workspace-root "$WORKSPACE_ROOT"
