#!/usr/bin/env bash
set -euo pipefail

# Sweep XSports Yes/No-ranking LoRA experts with the same LoRA placement and
# optimizer schedule as the SFT sweep, then optionally run inference only on
# XSports rows and replace those rows in a full fallback prediction file.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=6 bash scripts/yesorno_xsports.sh 5 7 10 15
#   CUDA_VISIBLE_DEVICES=6 bash scripts/yesorno_xsports.sh --epochs "5 7 10 15"
#
# Optional env vars:
#   RUN_ROOT=/share/.../output/yesno_xsports_r32_qv_listwise
#   RUN_INFERENCE=1
#   FALLBACK_MODELS_DIR=/share/.../output/yesno_listwise_experts
#   FALLBACK_PREDICTIONS=/share/.../predictions_yesno_listwise_experts.json
#   INPUT_JSON=/share/.../EgoCross_test/egocross_testbed/test.json
#   XSPORTS_EPOCHS="5 7 10 15"
#   YESNO_SKIP_EVAL=0

WORKSPACE_ROOT="/share/home/group5/workspace_egocross"

usage() {
  cat <<'EOF'
Usage:
  CUDA_VISIBLE_DEVICES=6 bash scripts/yesorno_xsports.sh EPOCH [EPOCH ...]
  CUDA_VISIBLE_DEVICES=6 bash scripts/yesorno_xsports.sh --epochs "5 7 10 15"

Examples:
  CUDA_VISIBLE_DEVICES=6 bash scripts/yesorno_xsports.sh 5
  CUDA_VISIBLE_DEVICES=6 bash scripts/yesorno_xsports.sh 5 7 10 15
  CUDA_VISIBLE_DEVICES=6 RUN_INFERENCE=0 bash scripts/yesorno_xsports.sh --epochs "5 7"
EOF
}

CLI_EPOCHS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --epochs)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "[ERROR] --epochs requires a quoted epoch list, e.g. --epochs \"5 7 10 15\"" >&2
        exit 1
      fi
      read -r -a CLI_EPOCHS <<< "$2"
      shift 2
      ;;
    --epochs=*)
      read -r -a CLI_EPOCHS <<< "${1#--epochs=}"
      shift
      ;;
    -*)
      echo "[ERROR] Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      CLI_EPOCHS+=("$1")
      shift
      ;;
  esac
done

RUN_ROOT="${RUN_ROOT:-$WORKSPACE_ROOT/output/yesno_xsports_r32_qv_listwise/$(date +%Y%m%d_%H%M%S)}"
FALLBACK_MODELS_DIR="${FALLBACK_MODELS_DIR:-$WORKSPACE_ROOT/output/yesno_listwise_experts}"
FALLBACK_PREDICTIONS="${FALLBACK_PREDICTIONS:-$WORKSPACE_ROOT/predictions_yesno_listwise_experts.json}"
INPUT_JSON="${INPUT_JSON:-$WORKSPACE_ROOT/EgoCross_test/egocross_testbed/test.json}"
RUN_INFERENCE="${RUN_INFERENCE:-1}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export YESNO_SKIP_EVAL="${YESNO_SKIP_EVAL:-0}"
export Epochs="${XSPORTS_EPOCHS:-5 7 10 15}"
mkdir -p "$RUN_ROOT"

XSPORTS_ID_LIST="$RUN_ROOT/xsports_ids.json"
python - "$INPUT_JSON" "$XSPORTS_ID_LIST" <<'PY'
import json
import sys
from pathlib import Path

input_json = Path(sys.argv[1])
output_json = Path(sys.argv[2])
rows = json.loads(input_json.read_text(encoding="utf-8"))
xsports_ids = []
for idx, row in enumerate(rows, start=1):
    if str(row.get("dataset", "")) not in {"ExtrameSportFPV", "xsports"}:
        continue
    row_id = row.get("id", idx)
    xsports_ids.append(row_id if isinstance(row_id, int) else idx)
output_json.parent.mkdir(parents=True, exist_ok=True)
output_json.write_text(json.dumps(xsports_ids, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[INFO] xsports ids: {len(xsports_ids)} -> {output_json}")
PY

if [[ "$RUN_INFERENCE" == "1" ]]; then
  if [[ ! -f "$FALLBACK_PREDICTIONS" ]]; then
    echo "[ERROR] FALLBACK_PREDICTIONS not found: $FALLBACK_PREDICTIONS" >&2
    echo "Create it once with inference/inference_yesno_ranking.sh, or pass FALLBACK_PREDICTIONS=/path/to/full_predictions.json." >&2
    exit 1
  fi
fi

max_frames="${YESNO_XSPORTS_MAX_FRAMES:-16}"
eval_max_frames="${YESNO_XSPORTS_EVAL_MAX_FRAMES:-16}"
grad_accum="${YESNO_XSPORTS_GRAD_ACCUM:-8}"
lr="${YESNO_XSPORTS_LR:-1.0e-4}"
lr_scheduler_type="${YESNO_XSPORTS_LR_SCHEDULER_TYPE:-cosine}"
warmup_ratio="${YESNO_XSPORTS_WARMUP_RATIO:-0.1}"
rank="${YESNO_XSPORTS_LORA_RANK:-16}"
alpha="${YESNO_XSPORTS_LORA_ALPHA:-64}"
dropout="${YESNO_XSPORTS_LORA_DROPOUT:-0.05}"
targets="${YESNO_XSPORTS_LORA_TARGETS:-q_proj,v_proj}"
option_batch_size="${YESNO_XSPORTS_OPTION_BATCH_SIZE:-4}"

# Keep the loss setup aligned with scripts/train_yesno_experts_from_yaml.sh for
# detail domains: Yes/No CE + ranking loss, with light base KL regularization.
yesno_weight="${YESNO_LOSS_WEIGHT:-1.0}"
listwise_weight="${LISTWISE_LOSS_WEIGHT:-1.0}"
ranking_loss="${YESNO_XSPORTS_RANKING_LOSS:-listwise_ce}"
pairwise_margin="${YESNO_XSPORTS_PAIRWISE_MARGIN:-${YESNO_DETAIL_PAIRWISE_MARGIN:-2.0}}"
kl_weight="${YESNO_XSPORTS_BASE_KL_WEIGHT:-0.2}"
kl_temperature="${YESNO_XSPORTS_BASE_KL_TEMPERATURE:-${YESNO_DETAIL_BASE_KL_TEMPERATURE:-1.0}}"
patience="${YESNO_XSPORTS_EARLY_STOP_PATIENCE:-3}"
min_delta="${YESNO_XSPORTS_EARLY_STOP_MIN_DELTA:-${YESNO_DETAIL_EARLY_STOP_MIN_DELTA:-0.0}}"
metric="${YESNO_XSPORTS_EARLY_STOP_METRIC:-${YESNO_DETAIL_EARLY_STOP_METRIC:-acc}}"

if [[ "${#CLI_EPOCHS[@]}" -gt 0 ]]; then
  EPOCHS=("${CLI_EPOCHS[@]}")
else
  read -r -a EPOCHS <<< "${XSPORTS_EPOCHS:-5 7 10 15}"
fi

for epoch in "${EPOCHS[@]}"; do
  if [[ ! "$epoch" =~ ^[0-9]+$ || "$epoch" -lt 1 ]]; then
    echo "[ERROR] Invalid epoch value: $epoch" >&2
    exit 1
  fi
done

run_epoch() {
  local epochs="$1"
  local run_name="xsports_r${rank}a${alpha}_qv_listwise"
  local run_dir="$RUN_ROOT/epoch_${epochs}/$run_name"
  local adapter_base="$run_dir/adapters"
  local merged_base="$run_dir/experts"
  local infer_models="$run_dir/inference_models"
  local xsports_output_json="$run_dir/xsports_predictions.json"
  local output_json="$run_dir/predictions.json"
  local manifest="$run_dir/manifest.txt"

  mkdir -p "$run_dir"

  cat > "$manifest" <<EOF
name=$run_name
max_frames=$max_frames
eval_max_frames=$eval_max_frames
epochs=$epochs
grad_accum=$grad_accum
lora_rank=$rank
lora_alpha=$alpha
lora_dropout=$dropout
lora_targets=$targets
use_batched_trainer=false
option_batch_size=$option_batch_size
lr=$lr
lr_scheduler_type=$lr_scheduler_type
warmup_ratio=$warmup_ratio
yesno_weight=$yesno_weight
listwise_weight=$listwise_weight
ranking_loss=$ranking_loss
pairwise_margin=$pairwise_margin
base_kl_weight=$kl_weight
base_kl_temperature=$kl_temperature
early_stop_patience=$patience
early_stop_min_delta=$min_delta
early_stop_metric=$metric
skip_eval=$YESNO_SKIP_EVAL
merge_after_train=true
adapter_base=$adapter_base
merged_base=$merged_base
output_json=$output_json
xsports_output_json=$xsports_output_json
xsports_id_list=$XSPORTS_ID_LIST
fallback_predictions=$FALLBACK_PREDICTIONS
EOF

  echo "[$(date '+%F %T')] START xsports yesno run epoch=${epochs}"
  cat "$manifest"

  if [[ "${FORCE_RETRAIN:-0}" == "1" || ! -f "$merged_base/xsports/config.json" ]]; then
    YESNO_ADAPTER_BASE="$adapter_base" \
    YESNO_MERGED_BASE="$merged_base" \
    YESNO_DOMAINS=xsports \
    YESNO_XSPORTS_MAX_FRAMES="$max_frames" \
    YESNO_XSPORTS_EVAL_MAX_FRAMES="$eval_max_frames" \
    YESNO_XSPORTS_EPOCHS="$epochs" \
    YESNO_XSPORTS_LR="$lr" \
    YESNO_XSPORTS_LR_SCHEDULER_TYPE="$lr_scheduler_type" \
    YESNO_XSPORTS_WARMUP_RATIO="$warmup_ratio" \
    YESNO_XSPORTS_GRAD_ACCUM="$grad_accum" \
    YESNO_XSPORTS_LORA_RANK="$rank" \
    YESNO_XSPORTS_LORA_ALPHA="$alpha" \
    YESNO_XSPORTS_LORA_DROPOUT="$dropout" \
    YESNO_XSPORTS_LORA_TARGETS="$targets" \
    YESNO_OPTION_BATCH_SIZE="$option_batch_size" \
    YESNO_XSPORTS_RANKING_LOSS="$ranking_loss" \
    YESNO_XSPORTS_PAIRWISE_MARGIN="$pairwise_margin" \
    YESNO_XSPORTS_BASE_KL_WEIGHT="$kl_weight" \
    YESNO_XSPORTS_BASE_KL_TEMPERATURE="$kl_temperature" \
    YESNO_XSPORTS_EARLY_STOP_PATIENCE="$patience" \
    YESNO_XSPORTS_EARLY_STOP_MIN_DELTA="$min_delta" \
    YESNO_XSPORTS_EARLY_STOP_METRIC="$metric" \
    YESNO_LOSS_WEIGHT="$yesno_weight" \
    LISTWISE_LOSS_WEIGHT="$listwise_weight" \
    bash "$WORKSPACE_ROOT/scripts/train_yesno_experts_from_yaml.sh"
  else
    echo "[$(date '+%F %T')] SKIP training/export epoch=${epochs}; merged model already exists: $merged_base/xsports"
  fi

  if [[ "$RUN_INFERENCE" == "1" ]]; then
    YESNO_MAX_FRAMES="${YESNO_MAX_FRAMES:-8}" \
    YESNO_DETAIL_MAX_FRAMES="$eval_max_frames" \
    YESNO_TEXT_PRIOR=0 \
    YESNO_SCORE_MODE=next-token \
    ID_LIST="$XSPORTS_ID_LIST" \
    bash "$WORKSPACE_ROOT/inference/inference_yesno_ranking.sh" \
      "$merged_base/xsports" \
      "$INPUT_JSON" \
      "$xsports_output_json"

    python "$WORKSPACE_ROOT/scripts/replace_predictions_by_id.py" \
      --base "$FALLBACK_PREDICTIONS" \
      --override "$xsports_output_json" \
      --output "$output_json"
  fi

  echo "[$(date '+%F %T')] DONE xsports yesno run epoch=${epochs}"
  echo "Run dir: $run_dir"
  echo "Adapter: $adapter_base/xsports"
  echo "Merged expert: $merged_base/xsports"
  echo "Predictions: $output_json"
}

for epoch in "${EPOCHS[@]}"; do
  run_epoch "$epoch"
done

echo "[$(date '+%F %T')] ALL XSPORTS YESNO RUNS DONE"
echo "Sweep root: $RUN_ROOT"
