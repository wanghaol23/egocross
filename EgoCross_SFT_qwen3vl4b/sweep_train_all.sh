#!/usr/bin/env bash
# All-domain CoT epoch sweep: trains and merges the full egocross CoT dataset at each epoch.
# Run this FIRST to find the best all-domain CoT base model, then run sweep_train.sh
# for domain-specific fine-tuning on top of the chosen merged model.
#
# Output layout:
#   LoRA adapters : ./output/sweep_all_cot/epoch_N/lora_all_cot/
#   Merged models : /share/.../output/sweep_all_cot/epoch_N/
#   Logs          : ./logs/sweep_all_cot/
#
# After this finishes, update the model_name_or_path in configs/sweep/lora_*.yaml
# (or in sweep_train.sh) to point to the best epoch's merged model before running
# sweep_train.sh.
set -euo pipefail

ROOT_DIR="/share/home/group5/workspace_egocross/EgoCross_SFT_qwen3vl4b"
LLAMAFACTORY_SRC="/share/home/group5/workspace_egocross/LlamaFactory-main/src"
CONDA_ENV_BIN="/share/home/group5/miniconda3/envs/Egocross/bin"
LLAMAFACTORY_CLI="$CONDA_ENV_BIN/llamafactory-cli"
TRAIN_CONFIG="$ROOT_DIR/configs/lora_all.yaml"
MERGE_CONFIG="$ROOT_DIR/configs/merge_lora.yaml"
MERGED_BASE="/share/home/group5/workspace_egocross/output/sweep_all_2"
LOG_DIR="$ROOT_DIR/logs/sweep_all_v2"

mkdir -p "$LOG_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$LLAMAFACTORY_SRC:${PYTHONPATH:-}"
export PATH="$CONDA_ENV_BIN:$PATH"
export CUDA_VISIBLE_DEVICES="5"
export NPROC_PER_NODE=1

EPOCHS=(5 7 10 15 20)

for epoch in "${EPOCHS[@]}"; do
  local_lora="$ROOT_DIR/output/sweep_all_cot/epoch_${epoch}/lora_all_cot"
  merged_out="$MERGED_BASE/epoch_${epoch}"
  tmp_train="/tmp/sweep_all_cot_ep${epoch}.yaml"
  tmp_merge="/tmp/sweep_all_cot_merge_ep${epoch}.yaml"
  log_file="$LOG_DIR/all_cot_ep${epoch}_$(date +%Y%m%d_%H%M%S).log"

  echo "==========================================" | tee "$log_file"
  echo "SWEEP ALL COT: num_train_epochs = ${epoch}" | tee -a "$log_file"
  echo "==========================================" | tee -a "$log_file"

  sed \
    -e "s|^num_train_epochs:.*|num_train_epochs: ${epoch}|" \
    -e "s|^output_dir:.*|output_dir: ${local_lora}|" \
    "$TRAIN_CONFIG" > "$tmp_train"

  echo "[$(date '+%F %T')] TRAIN  epoch=${epoch}" | tee -a "$log_file"
  "$LLAMAFACTORY_CLI" train "$tmp_train" 2>&1 | tee -a "$log_file"

  sed \
    -e "s|^adapter_name_or_path:.*|adapter_name_or_path: ${local_lora}|" \
    -e "s|^export_dir:.*|export_dir: ${merged_out}|" \
    "$MERGE_CONFIG" > "$tmp_merge"

  echo "[$(date '+%F %T')] EXPORT epoch=${epoch} -> ${merged_out}" | tee -a "$log_file"
  "$LLAMAFACTORY_CLI" export "$tmp_merge" 2>&1 | tee -a "$log_file"

  echo "[$(date '+%F %T')] DONE   epoch=${epoch}" | tee -a "$log_file"
done

echo ""
echo "ALL-DOMAIN COT SWEEP DONE"
echo "Merged models saved to: $MERGED_BASE/epoch_N/"
echo ""
echo "Next step: pick the best epoch, then update model_name_or_path in"
echo "configs/sweep/lora_*.yaml (or sweep_train.sh) to:"
echo "  $MERGED_BASE/epoch_N/{animal,industry,surgery,xsports}"
echo "before running ./sweep_train.sh"
