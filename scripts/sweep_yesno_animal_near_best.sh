#!/usr/bin/env bash
set -euo pipefail

# Sweep Animal Yes/No-ranking LoRA configs.
# Each run writes to an isolated directory, so existing adapters/experts are
# never overwritten.
#
# Best observed Animal line so far:
#   max_frames=8 epochs=3 grad_accum=2 rank=8 alpha=16 targets=q_proj,v_proj
#
# Usage:
#   CUDA_VISIBLE_DEVICES=6 bash scripts/sweep_yesno_animal_near_best.sh
#
# Optional env vars:
#   SWEEP_ROOT=/share/.../output/yesno_animal_near_best_sweep
#   RUN_INFERENCE=1                 # 1 writes a full submission JSON per config
#   FALLBACK_MODELS_DIR=/share/.../output/yesno_listwise_experts
#   FALLBACK_PREDICTIONS=/share/.../predictions_yesno_listwise_experts.json
#   INPUT_JSON=/share/.../EgoCross_test/test.json
#   ANIMAL_SWEEP_SET=wide_regularized # near, wide_regularized, all
#   YESNO_SKIP_EVAL=1               # support eval during training; inference below is separate

WORKSPACE_ROOT="/share/home/group5/workspace_egocross"
SWEEP_ROOT="${SWEEP_ROOT:-$WORKSPACE_ROOT/output/yesno_animal_near_best_sweep/$(date +%Y%m%d_%H%M%S)}"
FALLBACK_MODELS_DIR="${FALLBACK_MODELS_DIR:-$WORKSPACE_ROOT/output/yesno_listwise_experts}"
FALLBACK_PREDICTIONS="${FALLBACK_PREDICTIONS:-$WORKSPACE_ROOT/predictions_yesno_listwise_experts.json}"
INPUT_JSON="${INPUT_JSON:-$WORKSPACE_ROOT/EgoCross_test/test.json}"
RUN_INFERENCE="${RUN_INFERENCE:-1}"
ANIMAL_SWEEP_SET="${ANIMAL_SWEEP_SET:-wide_regularized}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export YESNO_SKIP_EVAL="${YESNO_SKIP_EVAL:-1}"

mkdir -p "$SWEEP_ROOT"

ANIMAL_ID_LIST="$SWEEP_ROOT/animal_ids.json"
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

if [[ "$RUN_INFERENCE" == "1" && ! -f "$FALLBACK_PREDICTIONS" ]]; then
  echo "[ERROR] FALLBACK_PREDICTIONS not found: $FALLBACK_PREDICTIONS" >&2
  echo "Create it once with inference/inference_yesno_ranking.sh, or pass FALLBACK_PREDICTIONS=/path/to/full_predictions.json." >&2
  exit 1
fi

run_variant() {
  local name="$1"
  local max_frames="$2"
  local epochs="$3"
  local grad_accum="$4"
  local rank="$5"
  local alpha="$6"
  local dropout="$7"
  local targets="$8"
  local lr="$9"
  local listwise_weight="${10}"
  local kl_weight="${11}"
  local patience="${12}"
  local ranking_loss="${13:-listwise_ce}"
  local pairwise_margin="${14:-2.0}"

  local run_dir="$SWEEP_ROOT/$name"
  if [[ -e "$run_dir" && -n "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; then
    local idx=1
    while [[ -e "${SWEEP_ROOT}/${name}_${idx}" && -n "$(find "${SWEEP_ROOT}/${name}_${idx}" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; do
      idx=$((idx + 1))
    done
    run_dir="${SWEEP_ROOT}/${name}_${idx}"
  fi
  local adapter_base="$run_dir/adapters"
  local merged_base="$run_dir/experts"
  local infer_models="$run_dir/inference_models"
  local animal_output_json="$run_dir/animal_predictions.json"
  local output_json="$run_dir/predictions.json"
  local manifest="$run_dir/manifest.txt"

  mkdir -p "$run_dir"

  cat > "$manifest" <<EOF
name=$name
max_frames=$max_frames
epochs=$epochs
grad_accum=$grad_accum
lora_rank=$rank
lora_alpha=$alpha
lora_dropout=$dropout
lora_targets=$targets
lr=$lr
yesno_weight=1.0
listwise_weight=$listwise_weight
base_kl_weight=$kl_weight
early_stop_patience=$patience
ranking_loss=$ranking_loss
pairwise_margin=$pairwise_margin
adapter_base=$adapter_base
merged_base=$merged_base
output_json=$output_json
animal_output_json=$animal_output_json
animal_id_list=$ANIMAL_ID_LIST
fallback_predictions=$FALLBACK_PREDICTIONS
EOF

  echo "[$(date '+%F %T')] START animal sweep: $name"
  cat "$manifest"

  YESNO_ADAPTER_BASE="$adapter_base" \
  YESNO_MERGED_BASE="$merged_base" \
  YESNO_DOMAINS=animal \
  YESNO_MAX_FRAMES="$max_frames" \
  YESNO_EPOCHS="$epochs" \
  YESNO_LR="$lr" \
  YESNO_GRAD_ACCUM="$grad_accum" \
  YESNO_LORA_RANK="$rank" \
  YESNO_LORA_ALPHA="$alpha" \
  YESNO_LORA_DROPOUT="$dropout" \
  YESNO_LORA_TARGETS="$targets" \
  YESNO_RANKING_LOSS="$ranking_loss" \
  YESNO_PAIRWISE_MARGIN="$pairwise_margin" \
  YESNO_BASE_KL_WEIGHT="$kl_weight" \
  YESNO_EARLY_STOP_PATIENCE="$patience" \
  YESNO_LOSS_WEIGHT=1.0 \
  LISTWISE_LOSS_WEIGHT="$listwise_weight" \
  bash "$WORKSPACE_ROOT/scripts/train_yesno_experts_from_yaml.sh"

  if [[ "$RUN_INFERENCE" == "1" ]]; then
    rm -rf "$infer_models"
    mkdir -p "$infer_models"
    ln -s "$merged_base/animal" "$infer_models/animal"
    for domain in industry surgery xsports; do
      ln -s "$FALLBACK_MODELS_DIR/$domain" "$infer_models/$domain"
    done

    YESNO_MAX_FRAMES="$max_frames" \
    YESNO_DETAIL_MAX_FRAMES="${YESNO_DETAIL_MAX_FRAMES:-16}" \
    YESNO_TEXT_PRIOR=0 \
    YESNO_SCORE_MODE=next-token \
    ID_LIST="$ANIMAL_ID_LIST" \
    bash "$WORKSPACE_ROOT/inference/inference_yesno_ranking.sh" \
      "$infer_models" \
      "$INPUT_JSON" \
      "$animal_output_json"

    python "$WORKSPACE_ROOT/scripts/replace_predictions_by_id.py" \
      --base "$FALLBACK_PREDICTIONS" \
      --override "$animal_output_json" \
      --output "$output_json"
  fi

  echo "[$(date '+%F %T')] DONE animal sweep: $name"
}

run_near_best() {
  # Around the current best animal setup. Keep changes small and interpretable.
  run_variant "a_base_r8_e3_qv"          8 3 2  8 16 0.10 "q_proj,v_proj"        "1e-5" 1.0 0.00 2 listwise_ce 2.0
  run_variant "b_e4_r8_qv"              8 4 2  8 16 0.10 "q_proj,v_proj"        "1e-5" 1.0 0.00 2 listwise_ce 2.0
  run_variant "c_r8_alpha24_qv"         8 3 2  8 24 0.10 "q_proj,v_proj"        "1e-5" 1.0 0.00 2 listwise_ce 2.0
  run_variant "d_r12_e3_qv"             8 3 2 12 24 0.10 "q_proj,v_proj"        "1e-5" 1.0 0.00 2 listwise_ce 2.0
  run_variant "e_r8_e3_qvo_weakrank"    8 3 2  8 16 0.10 "q_proj,v_proj,o_proj" "1e-5" 0.5 0.00 2 listwise_ce 2.0
}

run_wide_regularized() {
  # Wider moves: more frames/capacity and explicit regularization. These are
  # meant to test whether animal can improve past the previous local optimum
  # without memorizing support too aggressively.
  run_variant "w1_r16_e5_qv_kl002"       12 5 2 16 32 0.10 "q_proj,v_proj"        "1e-5" 0.7 0.02 2 listwise_ce      2.0
  run_variant "w2_r16_e5_qvo_kl005"      12 5 2 16 32 0.15 "q_proj,v_proj,o_proj" "1e-5" 0.5 0.05 2 listwise_ce      2.0
  run_variant "w3_pair_m1_r16_qv_kl002"  12 5 2 16 32 0.10 "q_proj,v_proj"        "1e-5" 0.7 0.02 2 pairwise_margin  1.0
  run_variant "w4_pair_m2_r8_qvo_kl005"   8 5 2  8 16 0.15 "q_proj,v_proj,o_proj" "1e-5" 0.7 0.05 2 pairwise_margin  2.0
  run_variant "w5_long_r8_qv_kl010"      16 6 2  8 16 0.20 "q_proj,v_proj"        "8e-6" 0.3 0.10 2 listwise_ce      2.0
}

case "$ANIMAL_SWEEP_SET" in
  near)
    run_near_best
    ;;
  wide_regularized)
    run_wide_regularized
    ;;
  all)
    run_near_best
    run_wide_regularized
    ;;
  *)
    echo "Unsupported ANIMAL_SWEEP_SET: $ANIMAL_SWEEP_SET" >&2
    echo "Expected one of: near, wide_regularized, all" >&2
    exit 1
    ;;
esac

echo "[$(date '+%F %T')] ALL ANIMAL SWEEP RUNS DONE"
echo "Sweep root: $SWEEP_ROOT"
