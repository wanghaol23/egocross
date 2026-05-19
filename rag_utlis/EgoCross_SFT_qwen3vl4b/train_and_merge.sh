#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/share/home/group5/workspace_egocross/EgoCross_SFT_qwen3vl4b"
LLAMAFACTORY_SRC="/share/home/group5/workspace_egocross/LlamaFactory-main/src"
CONDA_ENV_BIN="/share/home/group5/miniconda3/envs/Egocross/bin"
LLAMAFACTORY_CLI="$CONDA_ENV_BIN/llamafactory-cli"
LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$LOG_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$LLAMAFACTORY_SRC:${PYTHONPATH:-}"
export PATH="$CONDA_ENV_BIN:$PATH"
export CUDA_VISIBLE_DEVICES="6,7"
export NPROC_PER_NODE=2

run_one() {
  local name="$1"
  local train_cfg="$2"
  local merge_cfg="$3"

  local log_file="$LOG_DIR/${name}_train_merge_$(date +%Y%m%d_%H%M%S).log"
  echo "[$(date '+%F %T')] START ${name}" | tee -a "$log_file"

  echo "[$(date '+%F %T')] TRAIN ${train_cfg}" | tee -a "$log_file"
  "$LLAMAFACTORY_CLI" train "$train_cfg" 2>&1 | tee -a "$log_file"

  echo "[$(date '+%F %T')] EXPORT ${merge_cfg}" | tee -a "$log_file"
  "$LLAMAFACTORY_CLI" export "$merge_cfg" 2>&1 | tee -a "$log_file"

  echo "[$(date '+%F %T')] DONE ${name}" | tee -a "$log_file"
}

run_one animal   configs/lora_animal.yaml   configs/merge_lora_animal.yaml
run_one industry configs/lora_industry.yaml configs/merge_lora_industry.yaml
run_one surgery  configs/lora_surgery.yaml  configs/merge_lora_surgery.yaml
run_one xsports  configs/lora_xsports.yaml  configs/merge_lora_xsport.yaml

echo "[$(date '+%F %T')] ALL DONE"
