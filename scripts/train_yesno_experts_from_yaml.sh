#!/usr/bin/env bash
set -euo pipefail

# Train four option-conditioned Yes/No listwise LoRA experts from the existing
# EgoCross YAML configs, evaluate each expert on its support split, then export
# merged full-model expert directories.
#
# Useful env vars:
#   CUDA_VISIBLE_DEVICES=0
#   YESNO_ADAPTER_BASE=/share/.../output/yesno_listwise_lora
#   YESNO_MERGED_BASE=/share/.../output/yesno_listwise_experts
#   YESNO_USE_YAML_HPARAMS=0        # 1 uses lr/epochs/rank from lora_*.yaml
#   YESNO_MAX_FRAMES=8
#   YESNO_EPOCHS=3
#   YESNO_LR=1e-5
#   YESNO_LR_SCHEDULER_TYPE=cosine
#   YESNO_WARMUP_RATIO=0.1
#   YESNO_GRAD_ACCUM=2
#   YESNO_LORA_RANK=8
#   YESNO_LORA_ALPHA=16
#   YESNO_LORA_DROPOUT=0.1
#   YESNO_EARLY_STOP_PATIENCE=2
#   YESNO_RANKING_LOSS=listwise_ce       # or pairwise_margin
#   YESNO_PAIRWISE_MARGIN=2.0
#   YESNO_BASE_KL_WEIGHT=0.0
#   YESNO_BASE_KL_TEMPERATURE=1.0
#
# Detail-heavy domain defaults. Keep the strong listwise capacity that worked
# better on industry/surgery/xsports, but shorten training and add light base
# distribution KL to reduce the worst support memorization.
#   YESNO_DETAIL_MAX_FRAMES=32
#   YESNO_DETAIL_EPOCHS=6
#   YESNO_DETAIL_GRAD_ACCUM=1
#   YESNO_DETAIL_LORA_RANK=16
#   YESNO_DETAIL_LORA_ALPHA=32
#   YESNO_DETAIL_LORA_DROPOUT=0.1
#   YESNO_DETAIL_LORA_TARGETS=q_proj,v_proj,o_proj
#   YESNO_DETAIL_RANKING_LOSS=listwise_ce
#   YESNO_DETAIL_PAIRWISE_MARGIN=2.0
#   YESNO_DETAIL_BASE_KL_WEIGHT=0.05
#   YESNO_DETAIL_EARLY_STOP_PATIENCE=3
#
# Per-domain overrides are also supported, e.g.:
#   YESNO_INDUSTRY_MAX_FRAMES=12
#   YESNO_SURGERY_MAX_FRAMES=12
#   YESNO_XSPORTS_MAX_FRAMES=12
#
# Domain filtering:
#   YESNO_DOMAINS=industry
#   YESNO_DOMAINS=animal,industry
#
# Skip support eval:
#   YESNO_SKIP_EVAL=1

WORKSPACE_ROOT="/share/home/group5/workspace_egocross"
SFT_ROOT="$WORKSPACE_ROOT/EgoCross_SFT_qwen3vl4b"
LLAMAFACTORY_SRC="$WORKSPACE_ROOT/LlamaFactory-main/src"
CONDA_ENV_BIN="/share/home/group5/miniconda3/envs/Egocross/bin"
PYTHON_BIN="$CONDA_ENV_BIN/python"
LLAMAFACTORY_CLI="$CONDA_ENV_BIN/llamafactory-cli"
LOG_DIR="$SFT_ROOT/logs/yesno_experts"
ADAPTER_BASE="${YESNO_ADAPTER_BASE:-$WORKSPACE_ROOT/output/yesno_listwise_lora}"
MERGED_BASE="${YESNO_MERGED_BASE:-$WORKSPACE_ROOT/output/yesno_listwise_experts}"
PRED_BASE="${YESNO_PRED_BASE:-$WORKSPACE_ROOT/output/yesno_listwise_support_eval}"

mkdir -p "$LOG_DIR" "$ADAPTER_BASE" "$MERGED_BASE" "$PRED_BASE"

export PYTHONPATH="$LLAMAFACTORY_SRC:${PYTHONPATH:-}"
export PATH="$CONDA_ENV_BIN:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

train_args=()
if [[ "${YESNO_USE_YAML_HPARAMS:-0}" == "1" ]]; then
  train_args+=(--use-yaml-hparams)
else
  train_args+=(--max-frames "${YESNO_MAX_FRAMES:-8}")
  train_args+=(--epochs "${YESNO_EPOCHS:-3}")
  train_args+=(--lr "${YESNO_LR:-1e-5}")
  train_args+=(--lr-scheduler-type "${YESNO_LR_SCHEDULER_TYPE:-constant}")
  train_args+=(--warmup-ratio "${YESNO_WARMUP_RATIO:-0.0}")
  train_args+=(--grad-accum "${YESNO_GRAD_ACCUM:-2}")
  train_args+=(--lora-rank "${YESNO_LORA_RANK:-8}")
  train_args+=(--lora-alpha "${YESNO_LORA_ALPHA:-16}")
  train_args+=(--lora-dropout "${YESNO_LORA_DROPOUT:-0.1}")
  train_args+=(--lora-targets "${YESNO_LORA_TARGETS:-q_proj,v_proj}")
  train_args+=(--ranking-loss "${YESNO_RANKING_LOSS:-listwise_ce}")
  train_args+=(--pairwise-margin "${YESNO_PAIRWISE_MARGIN:-2.0}")
  train_args+=(--base-kl-weight "${YESNO_BASE_KL_WEIGHT:-0.0}")
  train_args+=(--base-kl-temperature "${YESNO_BASE_KL_TEMPERATURE:-1.0}")
  train_args+=(--early-stop-patience "${YESNO_EARLY_STOP_PATIENCE:-2}")
  train_args+=(--early-stop-min-delta "${YESNO_EARLY_STOP_MIN_DELTA:-0.0}")
  train_args+=(--early-stop-metric "${YESNO_EARLY_STOP_METRIC:-acc}")
fi

run_one() {
  local domain="$1"
  local cfg="$2"
  local adapter_dir="$ADAPTER_BASE/$domain"
  local merged_dir="$MERGED_BASE/$domain"
  local pred_json="$PRED_BASE/${domain}_support_predictions.json"
  local log_file="$LOG_DIR/${domain}_yesno_$(date +%Y%m%d_%H%M%S).log"
  local tmp_merge="/tmp/yesno_merge_${domain}_$$.yaml"
  local domain_train_args=("${train_args[@]}")
  local eval_max_frames="${YESNO_EVAL_MAX_FRAMES:-${YESNO_MAX_FRAMES:-8}}"

  if [[ "${YESNO_USE_YAML_HPARAMS:-0}" != "1" && "$domain" =~ ^(industry|surgery|xsports)$ ]]; then
    local env_prefix
    case "$domain" in
      industry)
        env_prefix="YESNO_INDUSTRY"
        ;;
      surgery)
        env_prefix="YESNO_SURGERY"
        ;;
      xsports)
        env_prefix="YESNO_XSPORTS"
        ;;
    esac

    local domain_max_frames_var="${env_prefix}_MAX_FRAMES"
    local domain_epochs_var="${env_prefix}_EPOCHS"
    local domain_lr_var="${env_prefix}_LR"
    local domain_lr_scheduler_type_var="${env_prefix}_LR_SCHEDULER_TYPE"
    local domain_warmup_ratio_var="${env_prefix}_WARMUP_RATIO"
    local domain_grad_accum_var="${env_prefix}_GRAD_ACCUM"
    local domain_lora_rank_var="${env_prefix}_LORA_RANK"
    local domain_lora_alpha_var="${env_prefix}_LORA_ALPHA"
    local domain_lora_dropout_var="${env_prefix}_LORA_DROPOUT"
    local domain_lora_targets_var="${env_prefix}_LORA_TARGETS"
    local domain_ranking_loss_var="${env_prefix}_RANKING_LOSS"
    local domain_pairwise_margin_var="${env_prefix}_PAIRWISE_MARGIN"
    local domain_base_kl_weight_var="${env_prefix}_BASE_KL_WEIGHT"
    local domain_base_kl_temperature_var="${env_prefix}_BASE_KL_TEMPERATURE"
    local domain_patience_var="${env_prefix}_EARLY_STOP_PATIENCE"
    local domain_min_delta_var="${env_prefix}_EARLY_STOP_MIN_DELTA"
    local domain_metric_var="${env_prefix}_EARLY_STOP_METRIC"
    local domain_eval_frames_var="${env_prefix}_EVAL_MAX_FRAMES"

    domain_train_args=(
      --max-frames "${!domain_max_frames_var:-${YESNO_DETAIL_MAX_FRAMES:-32}}"
      --epochs "${!domain_epochs_var:-${YESNO_DETAIL_EPOCHS:-6}}"
      --lr "${!domain_lr_var:-${YESNO_DETAIL_LR:-${YESNO_LR:-1e-5}}}"
      --lr-scheduler-type "${!domain_lr_scheduler_type_var:-${YESNO_DETAIL_LR_SCHEDULER_TYPE:-${YESNO_LR_SCHEDULER_TYPE:-constant}}}"
      --warmup-ratio "${!domain_warmup_ratio_var:-${YESNO_DETAIL_WARMUP_RATIO:-${YESNO_WARMUP_RATIO:-0.0}}}"
      --grad-accum "${!domain_grad_accum_var:-${YESNO_DETAIL_GRAD_ACCUM:-1}}"
      --lora-rank "${!domain_lora_rank_var:-${YESNO_DETAIL_LORA_RANK:-16}}"
      --lora-alpha "${!domain_lora_alpha_var:-${YESNO_DETAIL_LORA_ALPHA:-32}}"
      --lora-dropout "${!domain_lora_dropout_var:-${YESNO_DETAIL_LORA_DROPOUT:-0.1}}"
      --lora-targets "${!domain_lora_targets_var:-${YESNO_DETAIL_LORA_TARGETS:-q_proj,v_proj,o_proj}}"
      --ranking-loss "${!domain_ranking_loss_var:-${YESNO_DETAIL_RANKING_LOSS:-${YESNO_RANKING_LOSS:-listwise_ce}}}"
      --pairwise-margin "${!domain_pairwise_margin_var:-${YESNO_DETAIL_PAIRWISE_MARGIN:-${YESNO_PAIRWISE_MARGIN:-2.0}}}"
      --base-kl-weight "${!domain_base_kl_weight_var:-${YESNO_DETAIL_BASE_KL_WEIGHT:-${YESNO_BASE_KL_WEIGHT:-0.05}}}"
      --base-kl-temperature "${!domain_base_kl_temperature_var:-${YESNO_DETAIL_BASE_KL_TEMPERATURE:-${YESNO_BASE_KL_TEMPERATURE:-1.0}}}"
      --early-stop-patience "${!domain_patience_var:-${YESNO_DETAIL_EARLY_STOP_PATIENCE:-3}}"
      --early-stop-min-delta "${!domain_min_delta_var:-${YESNO_DETAIL_EARLY_STOP_MIN_DELTA:-${YESNO_EARLY_STOP_MIN_DELTA:-0.0}}}"
      --early-stop-metric "${!domain_metric_var:-${YESNO_DETAIL_EARLY_STOP_METRIC:-${YESNO_EARLY_STOP_METRIC:-acc}}}"
    )
    eval_max_frames="${!domain_eval_frames_var:-${!domain_max_frames_var:-${YESNO_DETAIL_EVAL_MAX_FRAMES:-${YESNO_DETAIL_MAX_FRAMES:-32}}}}"
  fi

  echo "[$(date '+%F %T')] START yesno expert: ${domain}" | tee "$log_file"
  echo "[$(date '+%F %T')] CONFIG ${cfg}" | tee -a "$log_file"
  echo "[$(date '+%F %T')] TRAIN_ARGS ${domain_train_args[*]}" | tee -a "$log_file"

  "$PYTHON_BIN" "$WORKSPACE_ROOT/scripts/train_yesno_from_yaml.py" \
    "$cfg" \
    --output-dir "$adapter_dir" \
    --workspace-root "$WORKSPACE_ROOT" \
    "${domain_train_args[@]}" 2>&1 | tee -a "$log_file"

  local train_json
  train_json="$("$PYTHON_BIN" "$WORKSPACE_ROOT/scripts/train_yesno_from_yaml.py" "$cfg" --print-train-json)"

  if [[ "${YESNO_SKIP_EVAL:-0}" == "1" ]]; then
    echo "[$(date '+%F %T')] SUPPORT EVAL skipped for ${domain}" | tee -a "$log_file"
  else
    echo "[$(date '+%F %T')] SUPPORT EVAL ${domain}" | tee -a "$log_file"
    YESNO_MAX_FRAMES="$eval_max_frames" \
    YESNO_SAVE_DETAILS=1 \
    "$PYTHON_BIN" "$WORKSPACE_ROOT/inference/inference_yesno_ranking.py" \
      "$adapter_dir" \
      "$train_json" \
      "$pred_json" \
      --workspace-root "$WORKSPACE_ROOT" \
      --no-text-prior 2>&1 | tee -a "$log_file"
  fi

  local base_model
  base_model="$("$PYTHON_BIN" "$WORKSPACE_ROOT/scripts/train_yesno_from_yaml.py" "$cfg" --print-base-model)"

  cat > "$tmp_merge" <<EOF
model_name_or_path: $base_model
adapter_name_or_path: $adapter_dir
template: qwen3_vl
trust_remote_code: true

export_dir: $merged_dir
export_size: 5
export_device: auto
export_legacy_format: false
EOF

  echo "[$(date '+%F %T')] EXPORT MERGED ${domain} -> ${merged_dir}" | tee -a "$log_file"
  "$LLAMAFACTORY_CLI" export "$tmp_merge" 2>&1 | tee -a "$log_file"
  rm -f "$tmp_merge"

  echo "[$(date '+%F %T')] DONE yesno expert: ${domain}" | tee -a "$log_file"
}

selected_domains=()
if [[ -n "${YESNO_DOMAINS:-}" ]]; then
  IFS=',' read -r -a requested_domains <<< "${YESNO_DOMAINS}"
  for domain in "${requested_domains[@]}"; do
    domain="${domain// /}"
    [[ -n "$domain" ]] && selected_domains+=("$domain")
  done
else
  selected_domains=(animal industry surgery xsports)
fi

echo "[$(date '+%F %T')] SELECTED_DOMAINS ${selected_domains[*]}"

for domain in "${selected_domains[@]}"; do
  case "$domain" in
    animal)
      cfg="$SFT_ROOT/configs/lora_animal.yaml"
      ;;
    industry)
      cfg="$SFT_ROOT/configs/lora_industry.yaml"
      ;;
    surgery)
      cfg="$SFT_ROOT/configs/lora_surgery.yaml"
      ;;
    xsports)
      cfg="$SFT_ROOT/configs/lora_xsports.yaml"
      ;;
    *)
      echo "Unsupported domain in YESNO_DOMAINS: $domain" >&2
      exit 1
      ;;
  esac
  run_one "$domain" "$cfg"
done

echo "[$(date '+%F %T')] ALL YESNO EXPERTS DONE"
echo "Adapters: $ADAPTER_BASE/{animal,industry,surgery,xsports}"
echo "Merged experts: $MERGED_BASE/{animal,industry,surgery,xsports}"
echo "Support eval predictions: $PRED_BASE/*_support_predictions.json"
