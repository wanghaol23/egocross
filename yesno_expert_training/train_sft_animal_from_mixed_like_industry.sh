#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash yesno_expert_training/train_sft_animal_from_mixed_like_industry.sh [--dry-run]

Train an Animal LoRA with the original LLaMA-Factory SFT loss on top of the
mixed_all merged model, then export the merged model and optionally infer all
Animal/EgoPet test rows. This keeps the Animal data/output paths but follows
the same training and inference parameter pattern as train_sft_industry_from_mixed.sh.

Optional environment overrides:
  CUDA_VISIBLE_DEVICES=0
  NPROC_PER_NODE=1
  RUN_NAME=animal_sft_from_mixed_like_industry
  MIXED_MODEL_DIR=/share/home/group5/workspace_egocross/output/yesno_experts_merged/mixed_all
  SFT_ANIMAL_EPOCHS="3 5 6"
  SFT_ANIMAL_LR=1.0e-5
  SFT_ANIMAL_GRAD_ACCUM=8
  SFT_ANIMAL_LORA_RANK=8
  SFT_ANIMAL_LORA_ALPHA=16
  SFT_ANIMAL_LORA_TARGET=q_proj,v_proj
  SFT_ANIMAL_INFER_MAX_FRAMES=32
  SFT_ANIMAL_INFER_DETAIL_MAX_FRAMES=32
  RUN_INFERENCE=1
  INPUT_JSON=/share/home/group5/workspace_egocross/EgoCross_test/egocross_testbed/test.json
  FALLBACK_PREDICTIONS=/share/home/group5/workspace_egocross/predictions_yesno_listwise_experts.json
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="/share/home/group5/workspace_egocross"
SFT_ROOT="$WORKSPACE_ROOT/EgoCross_SFT_qwen3vl4b"
LLAMAFACTORY_SRC="$WORKSPACE_ROOT/LlamaFactory-main/src"
CONDA_ENV_BIN="${CONDA_ENV_BIN:-/share/home/group5/miniconda3/envs/Egocross/bin}"
LLAMAFACTORY_CLI="${LLAMAFACTORY_CLI:-$CONDA_ENV_BIN/llamafactory-cli}"
LOG_DIR="$SFT_ROOT/logs/animal_sft_from_mixed_like_industry"

DRY_RUN=0
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
elif [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
elif [[ $# -gt 0 ]]; then
  usage >&2
  exit 1
fi

RUN_NAME="${RUN_NAME:-animal_sft_from_mixed_like_industry}"
MIXED_MODEL_DIR="${MIXED_MODEL_DIR:-$WORKSPACE_ROOT/output/yesno_experts_merged/mixed_all}"
ADAPTER_DIR="${ADAPTER_DIR:-$WORKSPACE_ROOT/output/sft_animal_from_mixed_like_industry/lora/$RUN_NAME}"
MERGED_DIR="${MERGED_DIR:-$WORKSPACE_ROOT/output/sft_animal_from_mixed_like_industry/merged/$RUN_NAME}"
TEST_EVAL_DIR="${TEST_EVAL_DIR:-$WORKSPACE_ROOT/output/sft_animal_from_mixed_like_industry/test_eval}"
INPUT_JSON="${INPUT_JSON:-$WORKSPACE_ROOT/EgoCross_test/egocross_testbed/test.json}"
FALLBACK_PREDICTIONS="${FALLBACK_PREDICTIONS:-$WORKSPACE_ROOT/predictions_yesno_listwise_experts.json}"
RUN_INFERENCE="${RUN_INFERENCE:-1}"
ANIMAL_ID_LIST="${ANIMAL_ID_LIST:-$TEST_EVAL_DIR/${RUN_NAME}_animal_ids.json}"
ANIMAL_PRED_JSON="${ANIMAL_PRED_JSON:-$TEST_EVAL_DIR/${RUN_NAME}_animal_predictions.json}"
OUTPUT_JSON="${OUTPUT_JSON:-$TEST_EVAL_DIR/${RUN_NAME}_predictions.json}"

SFT_ANIMAL_EPOCHS="${SFT_ANIMAL_EPOCHS:-3 5 6}"
SFT_ANIMAL_LR="${SFT_ANIMAL_LR:-1.0e-5}"
SFT_ANIMAL_GRAD_ACCUM="${SFT_ANIMAL_GRAD_ACCUM:-8}"
SFT_ANIMAL_LORA_RANK="${SFT_ANIMAL_LORA_RANK:-8}"
SFT_ANIMAL_LORA_ALPHA="${SFT_ANIMAL_LORA_ALPHA:-16}"
SFT_ANIMAL_LORA_DROPOUT="${SFT_ANIMAL_LORA_DROPOUT:-0.1}"
SFT_ANIMAL_LORA_TARGET="${SFT_ANIMAL_LORA_TARGET:-q_proj,v_proj}"
SFT_ANIMAL_MAX_PIXELS="${SFT_ANIMAL_MAX_PIXELS:-49158}"
SFT_ANIMAL_VIDEO_MAX_PIXELS="${SFT_ANIMAL_VIDEO_MAX_PIXELS:-8192}"
SFT_ANIMAL_WARMUP_RATIO="${SFT_ANIMAL_WARMUP_RATIO:-0.1}"
SFT_ANIMAL_LR_SCHEDULER="${SFT_ANIMAL_LR_SCHEDULER:-cosine}"
SFT_ANIMAL_INFER_MAX_FRAMES="${SFT_ANIMAL_INFER_MAX_FRAMES:-32}"
SFT_ANIMAL_INFER_DETAIL_MAX_FRAMES="${SFT_ANIMAL_INFER_DETAIL_MAX_FRAMES:-32}"

if [[ ! -x "$LLAMAFACTORY_CLI" ]]; then
  echo "llamafactory-cli not found or not executable: $LLAMAFACTORY_CLI" >&2
  echo "Please activate Egocross or set LLAMAFACTORY_CLI." >&2
  exit 1
fi

if [[ ! -f "$MIXED_MODEL_DIR/config.json" ]]; then
  echo "Mixed model not found: $MIXED_MODEL_DIR" >&2
  echo "Expected config.json under MIXED_MODEL_DIR. Train/export mixed_all first, or set MIXED_MODEL_DIR." >&2
  exit 1
fi

if [[ "$RUN_INFERENCE" == "1" ]]; then
  if [[ ! -f "$INPUT_JSON" ]]; then
    echo "Input test JSON not found: $INPUT_JSON" >&2
    exit 1
  fi
  if [[ ! -f "$FALLBACK_PREDICTIONS" ]]; then
    echo "Fallback predictions not found: $FALLBACK_PREDICTIONS" >&2
    echo "Create it once with inference/inference_yesno_ranking.sh, or pass FALLBACK_PREDICTIONS=/path/to/full_predictions.json." >&2
    exit 1
  fi

  mkdir -p "$TEST_EVAL_DIR"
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
fi

mkdir -p "$LOG_DIR" "$(dirname "$ADAPTER_DIR")" "$(dirname "$MERGED_DIR")"
tmp_files=()
cleanup() {
  rm -f "${tmp_files[@]}"
}
trap cleanup EXIT

export PYTHONPATH="$LLAMAFACTORY_SRC:${PYTHONPATH:-}"
export PATH="$CONDA_ENV_BIN:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

run_epoch() {
  local epochs="$1"
  local run_name="${RUN_NAME}_epoch_${epochs}"
  local adapter_dir="${ADAPTER_DIR}_epoch_${epochs}"
  local merged_dir="${MERGED_DIR}_epoch_${epochs}"
  local animal_pred_json="${ANIMAL_PRED_JSON%.json}_epoch_${epochs}.json"
  local output_json="${OUTPUT_JSON%.json}_epoch_${epochs}.json"
  local tmp_train
  local tmp_merge
  local log_file

  mkdir -p "$(dirname "$adapter_dir")" "$(dirname "$merged_dir")"
  tmp_train="$(mktemp /tmp/animal_sft_from_mixed_like_industry_train_XXXXXX.yaml)"
  tmp_merge="$(mktemp /tmp/animal_sft_from_mixed_like_industry_merge_XXXXXX.yaml)"
  tmp_files+=("$tmp_train" "$tmp_merge")
  log_file="$LOG_DIR/${run_name}_$(date +%Y%m%d_%H%M%S).log"

  cat > "$tmp_train" <<EOF
model_name_or_path: $MIXED_MODEL_DIR
trust_remote_code: true

stage: sft
do_train: true
finetuning_type: lora

lora_rank: $SFT_ANIMAL_LORA_RANK
lora_alpha: $SFT_ANIMAL_LORA_ALPHA
lora_dropout: $SFT_ANIMAL_LORA_DROPOUT
lora_target: $SFT_ANIMAL_LORA_TARGET

dataset: egocross_animal
dataset_dir: "$WORKSPACE_ROOT/data/support"
template: qwen3_vl
cutoff_len: 16384
preprocessing_num_workers: 16

image_max_pixels: $SFT_ANIMAL_MAX_PIXELS
video_max_pixels: $SFT_ANIMAL_VIDEO_MAX_PIXELS
image_min_pixels: 3136

per_device_train_batch_size: 1
gradient_accumulation_steps: $SFT_ANIMAL_GRAD_ACCUM
learning_rate: $SFT_ANIMAL_LR
weight_decay: 0.01
num_train_epochs: $epochs
lr_scheduler_type: $SFT_ANIMAL_LR_SCHEDULER
warmup_ratio: $SFT_ANIMAL_WARMUP_RATIO
bf16: true
gradient_checkpointing: true
ddp_timeout: 180000000

output_dir: $adapter_dir
logging_steps: 5
save_steps: 999999
save_total_limit: 1
EOF

  cat > "$tmp_merge" <<EOF
model_name_or_path: $MIXED_MODEL_DIR
adapter_name_or_path: $adapter_dir
template: qwen3_vl
trust_remote_code: true

export_dir: $merged_dir
export_size: 5
export_device: auto
export_legacy_format: false
EOF

  echo "[$(date '+%F %T')] Animal original-SFT LoRA from mixed_all epoch=${epochs}" | tee "$log_file"
  echo "  base model : $MIXED_MODEL_DIR" | tee -a "$log_file"
  echo "  adapter    : $adapter_dir" | tee -a "$log_file"
  echo "  merged     : $merged_dir" | tee -a "$log_file"
  echo "  train yaml : $tmp_train" | tee -a "$log_file"
  echo "  merge yaml : $tmp_merge" | tee -a "$log_file"
  echo "  epochs/lr  : $epochs / $SFT_ANIMAL_LR" | tee -a "$log_file"
  echo "  LoRA       : r=$SFT_ANIMAL_LORA_RANK alpha=$SFT_ANIMAL_LORA_ALPHA targets=$SFT_ANIMAL_LORA_TARGET" | tee -a "$log_file"
  if [[ "$RUN_INFERENCE" == "1" ]]; then
    echo "  animal ids : $ANIMAL_ID_LIST" | tee -a "$log_file"
    echo "  animal pred: $animal_pred_json" | tee -a "$log_file"
    echo "  full pred  : $output_json" | tee -a "$log_file"
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[DRY-RUN] train command: %q train %q\n' "$LLAMAFACTORY_CLI" "$tmp_train"
    printf '[DRY-RUN] export command: %q export %q\n' "$LLAMAFACTORY_CLI" "$tmp_merge"
    if [[ "$RUN_INFERENCE" == "1" ]]; then
      printf '[DRY-RUN] inference command: ID_LIST=%q YESNO_MAX_FRAMES=%q YESNO_DETAIL_MAX_FRAMES=%q YESNO_TEXT_PRIOR=0 YESNO_SCORE_MODE=next-token bash %q %q %q %q\n' \
        "$ANIMAL_ID_LIST" "$SFT_ANIMAL_INFER_MAX_FRAMES" "$SFT_ANIMAL_INFER_DETAIL_MAX_FRAMES" "$WORKSPACE_ROOT/inference/inference_yesno_ranking.sh" "$merged_dir" "$INPUT_JSON" "$animal_pred_json"
      printf '[DRY-RUN] replace command: %q %q --base %q --override %q --output %q\n' \
        python "$WORKSPACE_ROOT/scripts/replace_predictions_by_id.py" "$FALLBACK_PREDICTIONS" "$animal_pred_json" "$output_json"
    fi
    return 0
  fi

  echo "[$(date '+%F %T')] TRAIN $tmp_train" | tee -a "$log_file"
  "$LLAMAFACTORY_CLI" train "$tmp_train" 2>&1 | tee -a "$log_file"

  echo "[$(date '+%F %T')] EXPORT $tmp_merge" | tee -a "$log_file"
  "$LLAMAFACTORY_CLI" export "$tmp_merge" 2>&1 | tee -a "$log_file"

  if [[ "$RUN_INFERENCE" == "1" ]]; then
    echo "[$(date '+%F %T')] INFERENCE animal test rows -> $animal_pred_json" | tee -a "$log_file"
    YESNO_MAX_FRAMES="$SFT_ANIMAL_INFER_MAX_FRAMES" \
    YESNO_DETAIL_MAX_FRAMES="$SFT_ANIMAL_INFER_DETAIL_MAX_FRAMES" \
    YESNO_TEXT_PRIOR=0 \
    YESNO_SCORE_MODE=next-token \
    ID_LIST="$ANIMAL_ID_LIST" \
    bash "$WORKSPACE_ROOT/inference/inference_yesno_ranking.sh" \
      "$merged_dir" \
      "$INPUT_JSON" \
      "$animal_pred_json" 2>&1 | tee -a "$log_file"

    echo "[$(date '+%F %T')] REPLACE animal rows -> $output_json" | tee -a "$log_file"
    python "$WORKSPACE_ROOT/scripts/replace_predictions_by_id.py" \
      --base "$FALLBACK_PREDICTIONS" \
      --override "$animal_pred_json" \
      --output "$output_json" 2>&1 | tee -a "$log_file"
  fi

  echo "[$(date '+%F %T')] DONE $run_name" | tee -a "$log_file"
}

read -r -a EPOCH_LIST <<< "$SFT_ANIMAL_EPOCHS"
for epoch in "${EPOCH_LIST[@]}"; do
  run_epoch "$epoch"
done

echo "[$(date '+%F %T')] ALL ANIMAL SFT RUNS DONE"
