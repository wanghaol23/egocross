#!/usr/bin/env bash
set -euo pipefail

# Train Type-aware Letter-Logit SFT industry LoRA at several epoch budgets.
#
# Usage:
#   bash sweep_letter_industry.sh
#
# Optional env:
#   EPOCHS="7 10 12 15"
#   GPUS="1 2 3 4"
#   BASE_CONFIG=configs/lora_industry_letter_enhanced.yaml
#   OUT_BASE=/testessfs10/users/angyuan.ma/lhk/workspace_egocross/output/letter_sft/sweep_industry_enhanced

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_CONFIG="${BASE_CONFIG:-$ROOT_DIR/configs/lora_industry_letter_enhanced.yaml}"
OUT_BASE="${OUT_BASE:-/testessfs10/users/angyuan.ma/lhk/workspace_egocross/output/letter_sft/sweep_industry_enhanced}"
LOG_DIR="$ROOT_DIR/logs/letter_industry_sweep"
LLAMAFACTORY_CLI="${LLAMAFACTORY_CLI:-llamafactory-cli}"

read -r -a EPOCH_LIST <<< "${EPOCHS:-7 10 12 15}"
read -r -a GPU_LIST <<< "${GPUS:-1 2 3 4}"

mkdir -p "$OUT_BASE" "$LOG_DIR"
cd "$ROOT_DIR"

if (( ${#GPU_LIST[@]} < ${#EPOCH_LIST[@]} )); then
  echo "[ERROR] Need at least one GPU per epoch. EPOCHS=${EPOCH_LIST[*]} GPUS=${GPU_LIST[*]}" >&2
  exit 1
fi

run_one() {
  local epoch="$1"
  local gpu="$2"
  out_dir="$OUT_BASE/epoch_${epoch}/lora_industry_enhanced"
  tmp_config="/tmp/lora_industry_letter_enhanced_ep${epoch}.yaml"
  log_file="$LOG_DIR/industry_letter_ep${epoch}_$(date +%Y%m%d_%H%M%S).log"

  sed \
    -e "s|^num_train_epochs:.*|num_train_epochs: ${epoch}|" \
    -e "s|^output_dir:.*|output_dir: ${out_dir}|" \
    "$BASE_CONFIG" > "$tmp_config"

  echo "[$(date '+%F %T')] START epoch=${epoch} gpu=${gpu}" | tee "$log_file"
  echo "config: $tmp_config" | tee -a "$log_file"
  echo "output: $out_dir" | tee -a "$log_file"

  CUDA_VISIBLE_DEVICES="$gpu" "$LLAMAFACTORY_CLI" train "$tmp_config" 2>&1 | tee -a "$log_file"

  echo "[$(date '+%F %T')] DONE epoch=${epoch} gpu=${gpu}" | tee -a "$log_file"
}

pids=()
for idx in "${!EPOCH_LIST[@]}"; do
  epoch="${EPOCH_LIST[$idx]}"
  gpu="${GPU_LIST[$idx]}"
  run_one "$epoch" "$gpu" &
  pids+=("$!")
  echo "[LAUNCHED] epoch=${epoch} gpu=${gpu} pid=${pids[-1]}"
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done

if (( failed != 0 )); then
  echo "SOME RUNS FAILED. Check logs: $LOG_DIR" >&2
  exit 1
fi

echo "ALL DONE"
echo "Outputs: $OUT_BASE/epoch_{7,10,12,15}/lora_industry_enhanced"
echo "Logs   : $LOG_DIR"
