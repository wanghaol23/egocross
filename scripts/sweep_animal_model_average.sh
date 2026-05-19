#!/usr/bin/env bash
set -euo pipefail

# Interpolate the best Animal Yes/No expert with the original Animal model,
# then evaluate only the Animal/EgoPet test rows. Non-animal rows are copied
# from a fallback full prediction file, so each output remains submission-ready.
#
# Interpolation:
#   averaged = (1 - alpha) * ORIGINAL_MODEL_DIR + alpha * BEST_MODEL_DIR
#
# Usage:
#   CUDA_VISIBLE_DEVICES=6 bash scripts/sweep_animal_model_average.sh
#
# Optional env vars:
#   AVG_ROOT=/share/.../output/animal_model_average_sweep
#   ORIGINAL_MODEL_DIR=/share/.../output/merged_qwen3vl_4b/animal
#   BEST_MODEL_DIR=/share/.../output/yesno_listwise_experts/animal
#   FALLBACK_MODELS_DIR=/share/.../output/yesno_listwise_experts
#   FALLBACK_PREDICTIONS=/share/.../predictions_yesno_listwise_experts.json
#   INPUT_JSON=/share/.../EgoCross_test/test.json
#   ALPHAS="0.2 0.4 0.6 0.8 1.0"
#   RUN_INFERENCE=1

WORKSPACE_ROOT="/share/home/group5/workspace_egocross"
CONDA_ENV_BIN="/share/home/group5/miniconda3/envs/Egocross/bin"
PYTHON_BIN="$CONDA_ENV_BIN/python"

AVG_ROOT="${AVG_ROOT:-$WORKSPACE_ROOT/output/animal_model_average_sweep/$(date +%Y%m%d_%H%M%S)}"
if [[ -d "$WORKSPACE_ROOT/output/merged_qwen3vl_4b/animal" ]]; then
  DEFAULT_ORIGINAL_MODEL_DIR="$WORKSPACE_ROOT/output/merged_qwen3vl_4b/animal"
elif [[ -d "$WORKSPACE_ROOT/output/merged_qwen3vl_4b_v2/animal" ]]; then
  DEFAULT_ORIGINAL_MODEL_DIR="$WORKSPACE_ROOT/output/merged_qwen3vl_4b_v2/animal"
else
  DEFAULT_ORIGINAL_MODEL_DIR="$WORKSPACE_ROOT/models/animal"
fi

ORIGINAL_MODEL_DIR="${ORIGINAL_MODEL_DIR:-$DEFAULT_ORIGINAL_MODEL_DIR}"
BEST_MODEL_DIR="${BEST_MODEL_DIR:-$WORKSPACE_ROOT/output/yesno_listwise_experts/animal}"
FALLBACK_MODELS_DIR="${FALLBACK_MODELS_DIR:-$WORKSPACE_ROOT/output/yesno_listwise_experts}"
FALLBACK_PREDICTIONS="${FALLBACK_PREDICTIONS:-$WORKSPACE_ROOT/predictions_yesno_listwise_experts.json}"
INPUT_JSON="${INPUT_JSON:-$WORKSPACE_ROOT/EgoCross_test/test.json}"
ALPHAS="${ALPHAS:-0.2 0.4 0.6 0.8 1.0}"
RUN_INFERENCE="${RUN_INFERENCE:-1}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

mkdir -p "$AVG_ROOT"

has_safetensors_model() {
  local model_dir="$1"
  [[ -f "$model_dir/model.safetensors.index.json" || -f "$model_dir/model.safetensors" ]]
}

for required in "$ORIGINAL_MODEL_DIR" "$BEST_MODEL_DIR"; do
  if [[ ! -d "$required" ]] || ! has_safetensors_model "$required"; then
    echo "[ERROR] Missing full safetensors model directory: $required" >&2
    echo "        Expected model.safetensors.index.json or model.safetensors inside it." >&2
    exit 1
  fi
done

if [[ ! -f "$INPUT_JSON" ]]; then
  echo "[ERROR] Missing input JSON: $INPUT_JSON" >&2
  exit 1
fi

if [[ "$RUN_INFERENCE" == "1" && ! -f "$FALLBACK_PREDICTIONS" ]]; then
  echo "[ERROR] FALLBACK_PREDICTIONS not found: $FALLBACK_PREDICTIONS" >&2
  exit 1
fi

ANIMAL_ID_LIST="$AVG_ROOT/animal_ids.json"
"$PYTHON_BIN" - "$INPUT_JSON" "$ANIMAL_ID_LIST" <<'PY'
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
output_json.write_text(json.dumps(animal_ids, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[INFO] animal ids: {len(animal_ids)} -> {output_json}")
PY

safe_alpha_name() {
  local alpha="$1"
  echo "$alpha" | tr '.' 'p'
}

run_alpha() {
  local alpha="$1"
  local alpha_name
  alpha_name="$(safe_alpha_name "$alpha")"
  local run_dir="$AVG_ROOT/alpha_${alpha_name}"
  if [[ -e "$run_dir" && -n "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; then
    local idx=1
    while [[ -e "${AVG_ROOT}/alpha_${alpha_name}_${idx}" && -n "$(find "${AVG_ROOT}/alpha_${alpha_name}_${idx}" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; do
      idx=$((idx + 1))
    done
    run_dir="${AVG_ROOT}/alpha_${alpha_name}_${idx}"
  fi

  local averaged_model="$run_dir/models/animal"
  local infer_models="$run_dir/inference_models"
  local animal_predictions="$run_dir/animal_predictions.json"
  local output_predictions="$run_dir/predictions.json"
  local manifest="$run_dir/manifest.txt"

  mkdir -p "$run_dir"
  cat > "$manifest" <<EOF
alpha=$alpha
formula=(1-alpha)*original + alpha*best
original_model_dir=$ORIGINAL_MODEL_DIR
best_model_dir=$BEST_MODEL_DIR
averaged_model=$averaged_model
fallback_predictions=$FALLBACK_PREDICTIONS
animal_id_list=$ANIMAL_ID_LIST
animal_predictions=$animal_predictions
output_predictions=$output_predictions
EOF

  echo "[$(date '+%F %T')] START model average alpha=$alpha"
  cat "$manifest"

  "$PYTHON_BIN" "$WORKSPACE_ROOT/scripts/average_safetensors_models.py" \
    --base "$ORIGINAL_MODEL_DIR" \
    --tuned "$BEST_MODEL_DIR" \
    --output "$averaged_model" \
    --alpha "$alpha"

  if [[ "$RUN_INFERENCE" == "1" ]]; then
    rm -rf "$infer_models"
    mkdir -p "$infer_models"
    ln -s "$averaged_model" "$infer_models/animal"
    for domain in industry surgery xsports; do
      ln -s "$FALLBACK_MODELS_DIR/$domain" "$infer_models/$domain"
    done

    YESNO_MAX_FRAMES="${YESNO_MAX_FRAMES:-8}" \
    YESNO_DETAIL_MAX_FRAMES="${YESNO_DETAIL_MAX_FRAMES:-16}" \
    YESNO_TEXT_PRIOR=0 \
    YESNO_SCORE_MODE=next-token \
    ID_LIST="$ANIMAL_ID_LIST" \
    bash "$WORKSPACE_ROOT/inference/inference_yesno_ranking.sh" \
      "$infer_models" \
      "$INPUT_JSON" \
      "$animal_predictions"

    "$PYTHON_BIN" "$WORKSPACE_ROOT/scripts/replace_predictions_by_id.py" \
      --base "$FALLBACK_PREDICTIONS" \
      --override "$animal_predictions" \
      --output "$output_predictions"
  fi

  echo "[$(date '+%F %T')] DONE model average alpha=$alpha"
}

for alpha in $ALPHAS; do
  run_alpha "$alpha"
done

echo "[$(date '+%F %T')] ALL MODEL AVERAGE RUNS DONE"
echo "Average sweep root: $AVG_ROOT"
