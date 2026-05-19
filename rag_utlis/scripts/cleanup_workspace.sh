#!/usr/bin/env bash
set -euo pipefail

# Dry-run by default. Use --apply to actually remove generated caches/temp files.
#
# Safe scope:
#   - Python cache directories
#   - local details sidecars
#   - transient smoke outputs
#
# This intentionally does not touch models, data, official test frames, sweep
# predictions, or LoRA output directories.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APPLY=0

if [[ "${1:-}" == "--apply" ]]; then
  APPLY=1
elif [[ "${1:-}" != "" ]]; then
  echo "Usage: bash scripts/cleanup_workspace.sh [--apply]" >&2
  exit 2
fi

mapfile -t TARGETS < <(
  cd "$ROOT"
  {
    find . -type d -name '__pycache__' -print
    find . -maxdepth 1 -type f -name 'predictions_*_smoke.json' -print
    find . -maxdepth 1 -type f -name 'predictions_*_smoke.json.details.json' -print
    find . -maxdepth 1 -type f -name 'condaenv.*.requirements.txt' -print
    find . -maxdepth 1 -type f -name '=0.39.0' -print
  } | sort -u
)

if [[ "${#TARGETS[@]}" -eq 0 ]]; then
  echo "[cleanup] Nothing to clean."
  exit 0
fi

if [[ "$APPLY" -eq 0 ]]; then
  echo "[cleanup] Dry run. These paths would be removed:"
  printf '  %s\n' "${TARGETS[@]}"
  echo
  echo "Run with --apply to remove them."
  exit 0
fi

echo "[cleanup] Removing generated cache/temp paths:"
for target in "${TARGETS[@]}"; do
  echo "  $target"
  rm -rf "$ROOT/$target"
done
echo "[cleanup] Done."
