#!/usr/bin/env bash
set -euo pipefail

# Run inference for each sweep epoch using the single merged all-domain CoT model
# produced by sweep_train_all.sh. Each epoch writes one standalone prediction json.
#
# Usage:
#   bash inference_sweep.sh
#   bash inference_sweep.sh /path/to/sweep_models /path/to/test.json /path/to/output_dir
#
# Optional env vars:
#   EPOCHS="5 7 10 15 20"      # epochs to run
#   OUTPUT_PREFIX="predictions_cot"   # output file prefix
#   CUDA_VISIBLE_DEVICES=5            # forwarded to inference_baselora.sh
#   MAX_FRAMES=8                      # forwarded to inference_baselora.sh
#   MAX_NEW_TOKENS=8                  # forwarded to inference_baselora.sh
#   MAX_SAMPLES=0                     # forwarded to inference_baselora.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFERENCE_SCRIPT="$SCRIPT_DIR/inference_baselora.sh"

SWEEP_MODELS_BASE="${1:-/share/home/group5/workspace_egocross/output/sweep_all_cot}"
TEST_JSON="${2:-/share/home/group5/workspace_egocross/EgoCross_test/test.json}"
OUTPUT_DIR="${3:-/share/home/group5/workspace_egocross/sweep_all_cot_predictions}"

EPOCHS_STR="${EPOCHS:-5 7 10 15 20}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-predictions_cot}"

if [[ ! -f "$INFERENCE_SCRIPT" ]]; then
  echo "[ERROR] inference_baselora.sh not found at: $INFERENCE_SCRIPT" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"

mkdir -p "$OUTPUT_DIR"

echo "[INFO] sweep_models_base: $SWEEP_MODELS_BASE"
echo "[INFO] test_json:          $TEST_JSON"
echo "[INFO] output_dir:         $OUTPUT_DIR"
echo "[INFO] epochs:             $EPOCHS_STR"
echo "[INFO] output_prefix:      $OUTPUT_PREFIX"
echo "[INFO] cuda_visible_devices: $CUDA_VISIBLE_DEVICES"

for epoch in $EPOCHS_STR; do
  model_dir="$SWEEP_MODELS_BASE/epoch_${epoch}"
  output_json="$OUTPUT_DIR/${OUTPUT_PREFIX}_epoch_${epoch}.json"

  if [[ ! -d "$model_dir" ]]; then
    echo "[WARN] Skip epoch ${epoch}: model directory not found: $model_dir"
    continue
  fi

  echo "=========================================="
  echo "[INFO] START epoch=${epoch}"
  echo "[INFO] model_dir:   $model_dir"
  echo "[INFO] output_json: $output_json"
  echo "=========================================="

  bash "$INFERENCE_SCRIPT" "$model_dir" "$TEST_JSON" "$output_json"

  echo "[INFO] DONE epoch=${epoch}"
done

echo "[DONE] Sweep CoT inference finished. Outputs are in: $OUTPUT_DIR"
