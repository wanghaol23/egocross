#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/prepare_letter_sft_data.sh [input_json] [output_json]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
INPUT_JSON="${1:-$WORKSPACE_ROOT/data/support/train_industry.json}"
OUTPUT_JSON="${2:-$WORKSPACE_ROOT/data/support/train_industry_letter_enhanced.json}"

python "$SCRIPT_DIR/prepare_letter_sft_data.py" \
  --input-json "$INPUT_JSON" \
  --output-json "$OUTPUT_JSON" \
  --workspace-root "$WORKSPACE_ROOT"
