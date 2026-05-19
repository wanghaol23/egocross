#!/usr/bin/env bash
# Epoch sweep: trains and merges each domain at epochs 5, 7, 10, 15, 20.
# Output layout:
#   LoRA adapters : ./output/sweep/epoch_N/lora_{domain}/
#   Merged models : /share/.../output/sweep/epoch_N/{domain}/
#   Logs          : ./logs/sweep/
set -euo pipefail

ROOT_DIR="/share/home/group5/workspace_egocross/EgoCross_SFT_qwen3vl4b"
LLAMAFACTORY_SRC="/share/home/group5/workspace_egocross/LlamaFactory-main/src"
CONDA_ENV_BIN="/share/home/group5/miniconda3/envs/Egocross/bin"
LLAMAFACTORY_CLI="$CONDA_ENV_BIN/llamafactory-cli"
MERGED_BASE="/share/home/group5/workspace_egocross/output/sweep"
LOG_DIR="$ROOT_DIR/logs/sweep"

mkdir -p "$LOG_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$LLAMAFACTORY_SRC:${PYTHONPATH:-}"
export PATH="$CONDA_ENV_BIN:$PATH"
export CUDA_VISIBLE_DEVICES="0,1,2,3"
export NPROC_PER_NODE=2

EPOCHS=(5 7 10 15)
DOMAINS=(animal industry surgery xsports)

for epoch in "${EPOCHS[@]}"; do
  echo "=========================================="
  echo "SWEEP: num_train_epochs = ${epoch}"
  echo "=========================================="

  for domain in "${DOMAINS[@]}"; do
    local_lora="$ROOT_DIR/output/sweep/epoch_${epoch}/lora_${domain}"
    merged_out="$MERGED_BASE/epoch_${epoch}/${domain}"
    tmp_train="/tmp/sweep_lora_${domain}_ep${epoch}.yaml"
    tmp_merge="/tmp/sweep_merge_${domain}_ep${epoch}.yaml"
    log_file="$LOG_DIR/${domain}_ep${epoch}_$(date +%Y%m%d_%H%M%S).log"

    echo "[$(date '+%F %T')] START  domain=${domain}  epoch=${epoch}" | tee "$log_file"

    # --- Build per-epoch train config by overriding epoch and output_dir ---
    sed \
      -e "s|^num_train_epochs:.*|num_train_epochs: ${epoch}|" \
      -e "s|^output_dir:.*|output_dir: ${local_lora}|" \
      "$ROOT_DIR/configs/sweep/lora_${domain}.yaml" > "$tmp_train"

    echo "[$(date '+%F %T')] TRAIN  ${tmp_train}" | tee -a "$log_file"
    "$LLAMAFACTORY_CLI" train "$tmp_train" 2>&1 | tee -a "$log_file"

    # --- Build per-epoch merge config by overriding adapter and export paths ---
    sed \
      -e "s|^adapter_name_or_path:.*|adapter_name_or_path: ${local_lora}|" \
      -e "s|^export_dir:.*|export_dir: ${merged_out}|" \
      "$ROOT_DIR/configs/sweep/merge_${domain}.yaml" > "$tmp_merge"

    echo "[$(date '+%F %T')] EXPORT ${tmp_merge}" | tee -a "$log_file"
    "$LLAMAFACTORY_CLI" export "$tmp_merge" 2>&1 | tee -a "$log_file"

    echo "[$(date '+%F %T')] DONE   domain=${domain}  epoch=${epoch}" | tee -a "$log_file"
  done
done

echo ""
echo "ALL SWEEP DONE"
echo "LoRA adapters : $ROOT_DIR/output/sweep/epoch_N/lora_{domain}/"
echo "Merged models : $MERGED_BASE/epoch_N/{domain}/"
echo "Logs          : $LOG_DIR/"
