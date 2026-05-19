#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash inference/inference_candidate_ranking.sh [model_or_models_dir] [input_json] [output_json]
#
# If model_or_models_dir contains animal/industry/surgery/xsports subdirs,
# samples are routed to domain adapters automatically.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_DIR="${1:-$WORKSPACE_ROOT/output/candidate_ranking/shared}"
INPUT_JSON="${2:-$WORKSPACE_ROOT/EgoCross_test/test.json}"
OUTPUT_JSON="${3:-$WORKSPACE_ROOT/predictions_candidate_ranking.json}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

python "$SCRIPT_DIR/inference_candidate_ranking.py" \
  "$MODELS_DIR" \
  "$INPUT_JSON" \
  "$OUTPUT_JSON" \
  --workspace-root "$WORKSPACE_ROOT"
