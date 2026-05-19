#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${1:-$SCRIPT_DIR/configs/mixed_all.yaml}"

if [[ "${1:-}" == "--dry-run" ]]; then
  CONFIG="$SCRIPT_DIR/configs/mixed_all.yaml"
  exec bash "$SCRIPT_DIR/train_yesno_expert.sh" "$CONFIG" --dry-run
fi

if [[ "${2:-}" == "--dry-run" ]]; then
  exec bash "$SCRIPT_DIR/train_yesno_expert.sh" "$CONFIG" --dry-run
fi

if [[ $# -gt 2 ]]; then
  cat >&2 <<EOF
Usage:
  bash yesno_expert_training/train_yesno_mixed.sh [CONFIG.yaml] [--dry-run]

Default config:
  yesno_expert_training/configs/mixed_all.yaml
EOF
  exit 1
fi

exec bash "$SCRIPT_DIR/train_yesno_expert.sh" "$CONFIG"
