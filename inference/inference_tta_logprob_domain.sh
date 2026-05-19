#!/usr/bin/env bash
set -euo pipefail

# Domain-routed TTA/logprob inference.
# Default uses non-CoT domain merged models:
#   /share/home/group5/workspace_egocross/output/sweep/epoch_10/{animal,industry,surgery,xsports}
#
# Usage:
#   bash inference_tta_logprob_domain.sh
#   bash inference_tta_logprob_domain.sh /path/to/output/sweep/epoch_10 /path/to/test.json /path/to/output.json
#
# Optional env vars:
#   CUDA_VISIBLE_DEVICES=0
#   MAX_SAMPLES=0
#   ID_LIST=/path/to/hard_sample_ids.json
#   GLOBAL_FRAMES=32
#   TYPE_FRAMES=24
#   MOTION_FRAMES=16
#   CROP_FRAMES=8
#   MOTION_WINDOWS=2
#   CROP_MODE=auto
#   OPTION_TTA=1
#   OPTION_TTA_PERMS=ABCD,BADC,CDAB,DCBA
#   LOGPROB_SAVE_DETAILS=1
#   ROUTE_WEIGHTS_JSON='{"prediction":{"type":0.5,"motion":0.25,"global":0.2,"crop":0.05}}'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_BASE="${1:-/share/home/group5/workspace_egocross/output/sweep/epoch_10}"
INPUT_JSON="${2:-/share/home/group5/workspace_egocross/EgoCross_test/test.json}"
OUTPUT_JSON="${3:-/share/home/group5/workspace_egocross/predictions_tta_logprob_domain_epoch10.json}"
WORKSPACE_ROOT="/share/home/group5/workspace_egocross"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

python "$SCRIPT_DIR/inference_tta_logprob_domain.py" \
  "$MODELS_BASE" \
  "$INPUT_JSON" \
  "$OUTPUT_JSON" \
  --workspace-root "$WORKSPACE_ROOT"
