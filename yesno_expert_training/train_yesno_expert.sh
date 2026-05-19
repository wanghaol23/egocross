#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash yesno_expert_training/train_yesno_expert.sh CONFIG.yaml [--dry-run]

Example:
  CUDA_VISIBLE_DEVICES=0 bash yesno_expert_training/train_yesno_expert.sh \
    yesno_expert_training/configs/animal.yaml
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 1
fi

CONFIG="$1"
DRY_RUN=0
if [[ "${2:-}" == "--dry-run" ]]; then
  DRY_RUN=1
elif [[ $# -gt 1 ]]; then
  usage >&2
  exit 1
fi

WORKSPACE_ROOT="/share/home/group5/workspace_egocross"
SFT_ROOT="$WORKSPACE_ROOT/EgoCross_SFT_qwen3vl4b"
LLAMAFACTORY_SRC="$WORKSPACE_ROOT/LlamaFactory-main/src"
CONDA_ENV_BIN="${CONDA_ENV_BIN:-/share/home/group5/miniconda3/envs/Egocross/bin}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ "${CONDA_DEFAULT_ENV:-}" == "Egocross" ]] && command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  elif [[ -x "$CONDA_ENV_BIN/python" ]]; then
    PYTHON_BIN="$CONDA_ENV_BIN/python"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Could not find python. Please run: conda activate Egocross" >&2
    exit 1
  fi
fi
if [[ -z "${LLAMAFACTORY_CLI:-}" ]]; then
  if [[ "${CONDA_DEFAULT_ENV:-}" == "Egocross" ]] && command -v llamafactory-cli >/dev/null 2>&1; then
    LLAMAFACTORY_CLI="$(command -v llamafactory-cli)"
  elif [[ -x "$CONDA_ENV_BIN/llamafactory-cli" ]]; then
    LLAMAFACTORY_CLI="$CONDA_ENV_BIN/llamafactory-cli"
  elif command -v llamafactory-cli >/dev/null 2>&1; then
    LLAMAFACTORY_CLI="$(command -v llamafactory-cli)"
  else
    echo "Could not find llamafactory-cli. Please run: conda activate Egocross" >&2
    exit 1
  fi
fi
LOG_DIR="$SFT_ROOT/logs/yesno_expert_training"

if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 1
fi

yaml_get() {
  local key="$1"
  local default="${2:-}"
  "$PYTHON_BIN" - "$CONFIG" "$key" "$default" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
target = sys.argv[2]
default = sys.argv[3]
values = {}
for raw in path.read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if not line or line.startswith("#") or ":" not in line:
        continue
    key, value = line.split(":", 1)
    value = value.split("#", 1)[0].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    values[key.strip()] = value
print(values.get(target, default))
PY
}

bool_is_true() {
  case "${1,,}" in
    1|true|yes|y|on) return 0 ;;
    *) return 1 ;;
  esac
}

DOMAIN="$(yaml_get domain)"
BASE_MODEL="$(yaml_get model_name_or_path)"
ADAPTER_DIR="$(yaml_get adapter_output_dir "$WORKSPACE_ROOT/output/yesno_experts_lora/$DOMAIN")"
MERGED_DIR="$(yaml_get merged_output_dir "$WORKSPACE_ROOT/output/yesno_experts_merged/$DOMAIN")"
PRED_JSON="$(yaml_get support_pred_json "$WORKSPACE_ROOT/output/yesno_experts_support_eval/${DOMAIN}_support_predictions.json")"
SKIP_EVAL="$(yaml_get skip_eval false)"
MERGE_AFTER_TRAIN="$(yaml_get merge_after_train true)"
EVAL_MAX_FRAMES="$(yaml_get eval_max_frames "$(yaml_get max_frames 8)")"
USE_BATCHED_TRAINER="$(yaml_get use_batched_trainer false)"
if bool_is_true "$USE_BATCHED_TRAINER"; then
  TRAIN_WRAPPER="$WORKSPACE_ROOT/scripts/train_yesno_from_yaml_batched.py"
else
  TRAIN_WRAPPER="$WORKSPACE_ROOT/scripts/train_yesno_from_yaml.py"
fi

mkdir -p "$LOG_DIR" "$(dirname "$ADAPTER_DIR")" "$(dirname "$MERGED_DIR")" "$(dirname "$PRED_JSON")"

export PYTHONPATH="$LLAMAFACTORY_SRC:${PYTHONPATH:-}"
export PATH="$CONDA_ENV_BIN:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

train_args=(
  --max-frames "$(yaml_get max_frames 8)"
  --epochs "$(yaml_get epochs 3)"
  --lr "$(yaml_get lr 1.0e-5)"
  --grad-accum "$(yaml_get grad_accum 2)"
  --lora-rank "$(yaml_get lora_rank 8)"
  --lora-alpha "$(yaml_get lora_alpha 16)"
  --lora-dropout "$(yaml_get lora_dropout 0.1)"
  --lora-targets "$(yaml_get lora_targets q_proj,v_proj)"
  --yesno-weight "$(yaml_get yesno_weight 1.0)"
  --listwise-weight "$(yaml_get listwise_weight 1.0)"
  --ranking-loss "$(yaml_get ranking_loss listwise_ce)"
  --pairwise-margin "$(yaml_get pairwise_margin 2.0)"
  --base-kl-weight "$(yaml_get base_kl_weight 0.0)"
  --base-kl-temperature "$(yaml_get base_kl_temperature 1.0)"
  --early-stop-patience "$(yaml_get early_stop_patience 2)"
  --early-stop-min-delta "$(yaml_get early_stop_min_delta 0.0)"
  --early-stop-metric "$(yaml_get early_stop_metric acc)"
)

if bool_is_true "$USE_BATCHED_TRAINER"; then
  train_args+=(--option-batch-size "$(yaml_get option_batch_size 4)")
fi

if bool_is_true "$(yaml_get save_every_epoch false)"; then
  train_args+=(--save-every-epoch)
fi

if bool_is_true "$(yaml_get no_shuffle_options false)"; then
  train_args+=(--no-shuffle-options)
fi

log_file="$LOG_DIR/${DOMAIN}_$(date +%Y%m%d_%H%M%S).log"
tmp_merge="/tmp/yesno_expert_merge_${DOMAIN}_$$.yaml"

echo "[$(date '+%F %T')] CONFIG $CONFIG" | tee "$log_file"
echo "[$(date '+%F %T')] DOMAIN $DOMAIN" | tee -a "$log_file"
echo "[$(date '+%F %T')] ADAPTER $ADAPTER_DIR" | tee -a "$log_file"
echo "[$(date '+%F %T')] MERGED $MERGED_DIR" | tee -a "$log_file"
echo "[$(date '+%F %T')] TRAIN_WRAPPER $TRAIN_WRAPPER" | tee -a "$log_file"
echo "[$(date '+%F %T')] TRAIN_ARGS ${train_args[*]}" | tee -a "$log_file"

train_cmd=(
  "$PYTHON_BIN" "$TRAIN_WRAPPER"
  "$CONFIG"
  --output-dir "$ADAPTER_DIR"
  --workspace-root "$WORKSPACE_ROOT"
  "${train_args[@]}"
)

if [[ "$DRY_RUN" == "1" ]]; then
  printf '[DRY-RUN] train command:'
  printf ' %q' "${train_cmd[@]}"
  printf '\n'
  exit 0
fi

"${train_cmd[@]}" 2>&1 | tee -a "$log_file"

train_json="$("$PYTHON_BIN" "$TRAIN_WRAPPER" "$CONFIG" --print-train-json)"

if bool_is_true "$SKIP_EVAL"; then
  echo "[$(date '+%F %T')] SUPPORT EVAL skipped" | tee -a "$log_file"
else
  echo "[$(date '+%F %T')] SUPPORT EVAL -> $PRED_JSON" | tee -a "$log_file"
  YESNO_MAX_FRAMES="$EVAL_MAX_FRAMES" \
  YESNO_SAVE_DETAILS=1 \
  "$PYTHON_BIN" "$WORKSPACE_ROOT/inference/inference_yesno_ranking.py" \
    "$ADAPTER_DIR" \
    "$train_json" \
    "$PRED_JSON" \
    --workspace-root "$WORKSPACE_ROOT" \
    --no-text-prior 2>&1 | tee -a "$log_file"
fi

if bool_is_true "$MERGE_AFTER_TRAIN"; then
  cat > "$tmp_merge" <<EOF
model_name_or_path: $BASE_MODEL
adapter_name_or_path: $ADAPTER_DIR
template: qwen3_vl
trust_remote_code: true

export_dir: $MERGED_DIR
export_size: 5
export_device: auto
export_legacy_format: false
EOF

  echo "[$(date '+%F %T')] EXPORT MERGED -> $MERGED_DIR" | tee -a "$log_file"
  "$LLAMAFACTORY_CLI" export "$tmp_merge" 2>&1 | tee -a "$log_file"
  rm -f "$tmp_merge"
else
  echo "[$(date '+%F %T')] MERGE skipped" | tee -a "$log_file"
fi

echo "[$(date '+%F %T')] DONE $DOMAIN" | tee -a "$log_file"
