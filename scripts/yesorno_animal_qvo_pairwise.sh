#!/usr/bin/env bash
set -euo pipefail

# Sweep Animal Yes/No-ranking LoRA experts with a lighter animal-specific
# pairwise setup. Existing non-empty run
# directories are not overwritten unless they already contain a merged model
# and FORCE_RETRAIN=0, in which case training is skipped and inference can run.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=6 bash scripts/yesorno_animal_qvo_pairwise.sh
#
# Optional env vars:
#   RUN_ROOT=/share/.../output/yesno_animal_r8_qvo_mid
#   RUN_INFERENCE=1
#   FALLBACK_PREDICTIONS=/share/.../predictions_yesno_listwise_experts.json
#   INPUT_JSON=/share/.../EgoCross_test/egocross_testbed/test.json
#   ANIMAL_EPOCHS="2 3 4"
#   YESNO_ANIMAL_RUN_NAME=animal_best_repro
#   YESNO_ANIMAL_LORA_TARGETS=q_proj,v_proj
#   YESNO_SKIP_EVAL=1

WORKSPACE_ROOT="/share/home/group5/workspace_egocross"
RUN_ROOT="${RUN_ROOT:-$WORKSPACE_ROOT/output/yesno_animal_r8_qvo_mid/$(date +%Y%m%d_%H%M%S)}"
FALLBACK_PREDICTIONS="${FALLBACK_PREDICTIONS:-$WORKSPACE_ROOT/predictions_yesno_listwise_experts.json}"
INPUT_JSON="${INPUT_JSON:-$WORKSPACE_ROOT/EgoCross_test/egocross_testbed/test.json}"
RUN_INFERENCE="${RUN_INFERENCE:-1}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export YESNO_SKIP_EVAL="${YESNO_SKIP_EVAL:-1}"

mkdir -p "$RUN_ROOT"

ANIMAL_ID_LIST="$RUN_ROOT/animal_ids.json"
python - "$INPUT_JSON" "$ANIMAL_ID_LIST" <<'PY'
import json
import sys
from pathlib import Path

input_json = Path(sys.argv[1])
output_json = Path(sys.argv[2])
rows = json.loads(input_json.read_text(encoding="utf-8"))
animal_ids = []
for idx, row in enumerate(rows, start=1):
    if str(row.get("dataset", "")) not in {"EgoPet", "animal"}:
        continue
    row_id = row.get("id", idx)
    animal_ids.append(row_id if isinstance(row_id, int) else idx)
output_json.parent.mkdir(parents=True, exist_ok=True)
output_json.write_text(json.dumps(animal_ids, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[INFO] animal ids: {len(animal_ids)} -> {output_json}")
PY

if [[ "$RUN_INFERENCE" == "1" ]]; then
  if [[ ! -f "$FALLBACK_PREDICTIONS" ]]; then
    echo "[ERROR] FALLBACK_PREDICTIONS not found: $FALLBACK_PREDICTIONS" >&2
    echo "Create it once with inference/inference_yesno_ranking.sh, or pass FALLBACK_PREDICTIONS=/path/to/full_predictions.json." >&2
    exit 1
  fi
fi

max_frames="${YESNO_ANIMAL_MAX_FRAMES:-16}"
grad_accum="${YESNO_ANIMAL_GRAD_ACCUM:-4}"
lr="${YESNO_ANIMAL_LR:-2e-5}"
lr_scheduler_type="${YESNO_ANIMAL_LR_SCHEDULER_TYPE:-cosine}"
warmup_ratio="${YESNO_ANIMAL_WARMUP_RATIO:-0.1}"
rank="${YESNO_ANIMAL_LORA_RANK:-8}"
alpha="${YESNO_ANIMAL_LORA_ALPHA:-16}"
dropout="${YESNO_ANIMAL_LORA_DROPOUT:-0.1}"
targets="${YESNO_ANIMAL_LORA_TARGETS:-q_proj,v_proj,o_proj}"

yesno_weight="${YESNO_LOSS_WEIGHT:-1.0}"
listwise_weight="${LISTWISE_LOSS_WEIGHT:-1.0}"
ranking_loss="${YESNO_ANIMAL_RANKING_LOSS:-${YESNO_DETAIL_RANKING_LOSS:-pairwise_margin}}"
pairwise_margin="${YESNO_ANIMAL_PAIRWISE_MARGIN:-1.0}"
kl_weight="${YESNO_ANIMAL_BASE_KL_WEIGHT:-0.0}"
kl_temperature="${YESNO_ANIMAL_BASE_KL_TEMPERATURE:-${YESNO_DETAIL_BASE_KL_TEMPERATURE:-1.0}}"
patience="${YESNO_ANIMAL_EARLY_STOP_PATIENCE:-0}"
min_delta="${YESNO_ANIMAL_EARLY_STOP_MIN_DELTA:-${YESNO_DETAIL_EARLY_STOP_MIN_DELTA:-0.0}}"
metric="${YESNO_ANIMAL_EARLY_STOP_METRIC:-${YESNO_DETAIL_EARLY_STOP_METRIC:-acc}}"

read -r -a EPOCHS <<< "${ANIMAL_EPOCHS:-2 3 4}"

run_epoch() {
  local epochs="$1"
  local base_name="${YESNO_ANIMAL_RUN_NAME:-animal_r8a16_qvo_mid_pairm1}"
  local run_dir="$RUN_ROOT/epoch_${epochs}/$base_name"
  local idx=1

  if [[ -e "$run_dir" && "${FORCE_RETRAIN:-0}" == "1" ]]; then
    while [[ -e "${RUN_ROOT}/epoch_${epochs}/${base_name}_${idx}" ]]; do
      idx=$((idx + 1))
    done
    run_dir="${RUN_ROOT}/epoch_${epochs}/${base_name}_${idx}"
  elif [[ -e "$run_dir" && ! -f "$run_dir/experts/animal/config.json" ]]; then
    while [[ -e "${RUN_ROOT}/epoch_${epochs}/${base_name}_${idx}" ]]; do
      idx=$((idx + 1))
    done
    run_dir="${RUN_ROOT}/epoch_${epochs}/${base_name}_${idx}"
  fi

  local adapter_base="$run_dir/adapters"
  local merged_base="$run_dir/experts"
  local animal_output_json="$run_dir/animal_predictions.json"
  local output_json="$run_dir/predictions.json"
  local manifest="$run_dir/manifest.txt"

  mkdir -p "$run_dir"

  cat > "$manifest" <<EOF
name=$(basename "$run_dir")
max_frames=$max_frames
epochs=$epochs
grad_accum=$grad_accum
lora_rank=$rank
lora_alpha=$alpha
lora_dropout=$dropout
lora_targets=$targets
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
adapter_base=$adapter_base
merged_base=$merged_base
output_json=$output_json
animal_output_json=$animal_output_json
animal_id_list=$ANIMAL_ID_LIST
fallback_predictions=$FALLBACK_PREDICTIONS
EOF

  echo "[$(date '+%F %T')] START animal yesno run epoch=${epochs}"
  cat "$manifest"

  if [[ "${FORCE_RETRAIN:-0}" == "1" || ! -f "$merged_base/animal/config.json" ]]; then
    YESNO_ADAPTER_BASE="$adapter_base" \
    YESNO_MERGED_BASE="$merged_base" \
    YESNO_DOMAINS=animal \
    YESNO_MAX_FRAMES="$max_frames" \
    YESNO_EPOCHS="$epochs" \
    YESNO_LR="$lr" \
    YESNO_LR_SCHEDULER_TYPE="$lr_scheduler_type" \
    YESNO_WARMUP_RATIO="$warmup_ratio" \
    YESNO_GRAD_ACCUM="$grad_accum" \
    YESNO_LORA_RANK="$rank" \
    YESNO_LORA_ALPHA="$alpha" \
    YESNO_LORA_DROPOUT="$dropout" \
    YESNO_LORA_TARGETS="$targets" \
    YESNO_RANKING_LOSS="$ranking_loss" \
    YESNO_PAIRWISE_MARGIN="$pairwise_margin" \
    YESNO_BASE_KL_WEIGHT="$kl_weight" \
    YESNO_BASE_KL_TEMPERATURE="$kl_temperature" \
    YESNO_EARLY_STOP_PATIENCE="$patience" \
    YESNO_EARLY_STOP_MIN_DELTA="$min_delta" \
    YESNO_EARLY_STOP_METRIC="$metric" \
    YESNO_LOSS_WEIGHT="$yesno_weight" \
    LISTWISE_LOSS_WEIGHT="$listwise_weight" \
    bash "$WORKSPACE_ROOT/scripts/train_yesno_experts_from_yaml.sh"
  else
    echo "[$(date '+%F %T')] SKIP training/export epoch=${epochs}; merged model already exists: $merged_base/animal"
  fi

  if [[ "$RUN_INFERENCE" == "1" ]]; then
    YESNO_MAX_FRAMES="$max_frames" \
    YESNO_DETAIL_MAX_FRAMES="${YESNO_DETAIL_MAX_FRAMES:-16}" \
    YESNO_TEXT_PRIOR=0 \
    YESNO_SCORE_MODE=next-token \
    ID_LIST="$ANIMAL_ID_LIST" \
    bash "$WORKSPACE_ROOT/inference/inference_yesno_ranking.sh" \
      "$merged_base/animal" \
      "$INPUT_JSON" \
      "$animal_output_json"

    python "$WORKSPACE_ROOT/scripts/replace_predictions_by_id.py" \
      --base "$FALLBACK_PREDICTIONS" \
      --override "$animal_output_json" \
      --output "$output_json"
  fi

  echo "[$(date '+%F %T')] DONE animal yesno run epoch=${epochs}"
  echo "Run dir: $run_dir"
  echo "Adapter: $adapter_base/animal"
  echo "Merged expert: $merged_base/animal"
  echo "Predictions: $output_json"
}

for epoch in "${EPOCHS[@]}"; do
  run_epoch "$epoch"
done

echo "[$(date '+%F %T')] ALL ANIMAL YESNO RUNS DONE"
echo "Sweep root: $RUN_ROOT"
