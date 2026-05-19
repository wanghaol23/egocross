#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash yesno_expert_training/inference/run_industry_inference.sh [CONFIG.yaml] [--dry-run]

Default config:
  yesno_expert_training/inference/configs/industry.yaml
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="/share/home/group5/workspace_egocross"
CONFIG="$SCRIPT_DIR/configs/industry.yaml"
DRY_RUN=0

if [[ $# -gt 0 && "${1:-}" != "--dry-run" ]]; then
  CONFIG="$1"
  shift
fi
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
if [[ $# -gt 0 ]]; then
  usage >&2
  exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 1
fi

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

DOMAIN="$(yaml_get domain industry)"
MODEL_DIR="$(yaml_get model_dir "$WORKSPACE_ROOT/output/yesno_experts_merged/industry")"
INPUT_JSON="$(yaml_get input_json "$WORKSPACE_ROOT/EgoCross_test/egocross_testbed/test.json")"
FILTERED_INPUT_JSON="$(yaml_get filtered_input_json "$SCRIPT_DIR/generated/${DOMAIN}_test.json")"
OUTPUT_JSON="$(yaml_get output_json "$WORKSPACE_ROOT/output/yesno_experts_test_eval/${DOMAIN}_predictions.json")"
DATASET_NAMES="$(yaml_get dataset_names ENIGMA,industry)"
MAX_FRAMES="$(yaml_get max_frames 32)"
DETAIL_MAX_FRAMES="$(yaml_get detail_max_frames "$MAX_FRAMES")"
TEXT_PRIOR="$(yaml_get text_prior false)"
SCORE_MODE="$(yaml_get score_mode next-token)"
SAVE_DETAILS="$(yaml_get save_details true)"
MAX_SAMPLES="$(yaml_get max_samples 0)"
YES_CANDIDATES="$(yaml_get yes_candidates "Yes, Yes")"
NO_CANDIDATES="$(yaml_get no_candidates "No, No")"
LOG_DIR="$WORKSPACE_ROOT/EgoCross_SFT_qwen3vl4b/logs/yesno_expert_inference"

mkdir -p "$LOG_DIR" "$(dirname "$FILTERED_INPUT_JSON")" "$(dirname "$OUTPUT_JSON")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"
export PYTHONPATH="$WORKSPACE_ROOT/LlamaFactory-main/src:${PYTHONPATH:-}"
export YESNO_MAX_FRAMES="$MAX_FRAMES"
export YESNO_DETAIL_MAX_FRAMES="$DETAIL_MAX_FRAMES"
export YESNO_SCORE_MODE="$SCORE_MODE"
export YESNO_YES_CANDIDATES="$YES_CANDIDATES"
export YESNO_NO_CANDIDATES="$NO_CANDIDATES"
export MAX_SAMPLES="$MAX_SAMPLES"
if bool_is_true "$SAVE_DETAILS"; then
  export YESNO_SAVE_DETAILS=1
else
  export YESNO_SAVE_DETAILS=0
fi

log_file="$LOG_DIR/${DOMAIN}_$(date +%Y%m%d_%H%M%S).log"

echo "[$(date '+%F %T')] CONFIG $CONFIG" | tee "$log_file"
echo "[$(date '+%F %T')] MODEL $MODEL_DIR" | tee -a "$log_file"
echo "[$(date '+%F %T')] INPUT $INPUT_JSON" | tee -a "$log_file"
echo "[$(date '+%F %T')] FILTERED_INPUT $FILTERED_INPUT_JSON" | tee -a "$log_file"
echo "[$(date '+%F %T')] OUTPUT $OUTPUT_JSON" | tee -a "$log_file"

filter_cmd=(
  "$PYTHON_BIN" "$SCRIPT_DIR/filter_domain_test.py"
  --input-json "$INPUT_JSON"
  --output-json "$FILTERED_INPUT_JSON"
  --domain "$DOMAIN"
  --dataset-names "$DATASET_NAMES"
)

infer_cmd=(
  "$PYTHON_BIN" "$WORKSPACE_ROOT/inference/inference_yesno_ranking.py"
  "$MODEL_DIR"
  "$FILTERED_INPUT_JSON"
  "$OUTPUT_JSON"
  --workspace-root "$WORKSPACE_ROOT"
  --max-frames "$MAX_FRAMES"
  --detail-max-frames "$DETAIL_MAX_FRAMES"
  --score-mode "$SCORE_MODE"
)

if ! bool_is_true "$TEXT_PRIOR"; then
  infer_cmd+=(--no-text-prior)
fi
if bool_is_true "$SAVE_DETAILS"; then
  infer_cmd+=(--save-details)
fi

if [[ "$DRY_RUN" == "1" ]]; then
  printf '[DRY-RUN] filter command:'
  printf ' %q' "${filter_cmd[@]}"
  printf '\n'
  printf '[DRY-RUN] inference command:'
  printf ' %q' "${infer_cmd[@]}"
  printf '\n'
  exit 0
fi

"${filter_cmd[@]}" 2>&1 | tee -a "$log_file"
"${infer_cmd[@]}" 2>&1 | tee -a "$log_file"

echo "[$(date '+%F %T')] DONE $DOMAIN inference" | tee -a "$log_file"
