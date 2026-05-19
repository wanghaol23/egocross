#!/usr/bin/env bash
set -euo pipefail

# Run inference for each sweep epoch, but force a single model per epoch
# to be used for ALL datasets (no domain-model auto matching).
#
# Usage:
#   bash inference_sweep_baselora_model.sh
#   bash inference_sweep_baselora_model.sh /path/to/sweep_models /path/to/test.json /path/to/output_dir
#
# Optional env vars:
#   EPOCHS="5 7 10 15 20"         # epochs to run
#   OUTPUT_PREFIX="predictions"    # output file prefix
#   CUDA_VISIBLE_DEVICES=4,5,6,7    # forwarded to inference_baselora.sh
#   MAX_FRAMES=8                    # forwarded to inference_baselora.sh
#   MAX_NEW_TOKENS=8                # forwarded to inference_baselora.sh
#   MAX_SAMPLES=0                   # forwarded to inference_baselora.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFERENCE_SCRIPT="$SCRIPT_DIR/inference_baselora.sh"

SWEEP_MODELS_BASE="${1:-/share/home/group5/workspace_egocross/output/sweep_all}"
TEST_JSON="${2:-/share/home/group5/workspace_egocross/EgoCross_test/test.json}"
OUTPUT_DIR="${3:-/share/home/group5/workspace_egocross/sweep_all_predictions}"

EPOCHS_STR="${EPOCHS:-5 7 10 15 20}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-predictions_single}"

if [[ ! -f "$INFERENCE_SCRIPT" ]]; then
  echo "[ERROR] inference_baselora.sh not found at: $INFERENCE_SCRIPT" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "[INFO] sweep_models_base:    $SWEEP_MODELS_BASE"
echo "[INFO] test_json:            $TEST_JSON"
echo "[INFO] output_dir:           $OUTPUT_DIR"
echo "[INFO] epochs:               $EPOCHS_STR"
echo "[INFO] output_prefix:        $OUTPUT_PREFIX"
echo "[INFO] model_path_mode:      epoch_dir"

for epoch in $EPOCHS_STR; do
  epoch_dir="$SWEEP_MODELS_BASE/epoch_${epoch}"
  model_dir="$epoch_dir"
  output_json="$OUTPUT_DIR/${OUTPUT_PREFIX}_epoch_${epoch}.json"

  if [[ ! -d "$epoch_dir" ]]; then
    echo "[WARN] Skip epoch ${epoch}: epoch directory not found: $epoch_dir"
    continue
  fi

  if [[ ! -d "$model_dir" ]]; then
    echo "[WARN] Skip epoch ${epoch}: model directory not found: $model_dir"
    continue
  fi

  echo "=========================================="
  echo "[INFO] START epoch=${epoch}"
  echo "[INFO] epoch_dir:   $epoch_dir"
  echo "[INFO] model_dir:   $model_dir"
  echo "[INFO] output_json: $output_json"
  echo "=========================================="

  bash "$INFERENCE_SCRIPT" "$model_dir" "$TEST_JSON" "$output_json"

  echo "[INFO] DONE epoch=${epoch}"
done

echo "[DONE] Sweep inference (single-model) finished. Outputs are in: $OUTPUT_DIR"