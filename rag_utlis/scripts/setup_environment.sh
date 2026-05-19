#!/usr/bin/env bash
set -euo pipefail

# Rebuild a clean EgoCross environment from scratch.
#
# Usage:
#   bash scripts/setup_environment.sh
#   ENV_NAME=Egocross-cu121 TORCH_INDEX=cu121 bash scripts/setup_environment.sh
#   REUSE_EXISTING=1 bash scripts/setup_environment.sh
#
# TORCH_INDEX examples:
#   cu124  PyTorch CUDA 12.4 wheels, recommended for modern drivers
#   cu121  PyTorch CUDA 12.1 wheels
#   cpu    CPU-only fallback for syntax/data preprocessing

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-Egocross}"
TORCH_INDEX="${TORCH_INDEX:-cu124}"
PYTORCH_VERSION_SPEC="${PYTORCH_VERSION_SPEC:-torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0}"
REUSE_EXISTING="${REUSE_EXISTING:-0}"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  if [[ "$REUSE_EXISTING" == "1" ]]; then
    echo "[setup] Reusing existing conda env '$ENV_NAME'"
  else
    echo "[setup] Conda env '$ENV_NAME' already exists."
    echo "[setup] Reuse it with: REUSE_EXISTING=1 bash scripts/setup_environment.sh"
    echo "[setup] Or remove it first with: conda env remove -n $ENV_NAME"
    exit 2
  fi
else
  echo "[setup] Creating conda env '$ENV_NAME' from environment.yml"
  conda env create -n "$ENV_NAME" -f "$ROOT/environment.yml"
fi

if [[ "$TORCH_INDEX" == "cpu" ]]; then
  TORCH_URL="https://download.pytorch.org/whl/cpu"
else
  TORCH_URL="https://download.pytorch.org/whl/${TORCH_INDEX}"
fi

echo "[setup] Installing PyTorch from $TORCH_URL"
conda run -n "$ENV_NAME" python -m pip install --upgrade pip
conda run -n "$ENV_NAME" python -m pip install $PYTORCH_VERSION_SPEC --index-url "$TORCH_URL"

echo "[setup] Installing local LLaMA-Factory"
conda run -n "$ENV_NAME" python -m pip install -e "$ROOT/LlamaFactory-main"

echo "[setup] Installing LLaMA-Factory metrics requirements"
conda run -n "$ENV_NAME" python -m pip install -r "$ROOT/LlamaFactory-main/requirements/metrics.txt"

echo "[setup] Installing EgoCross/Qwen runtime requirements"
conda run -n "$ENV_NAME" python -m pip install -r "$ROOT/requirements-egocross.txt"

echo "[setup] Smoke test"
conda run -n "$ENV_NAME" python - <<'PY'
import torch
import transformers
import peft
import qwen_vl_utils
import llamafactory

print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("peft", peft.__version__)
print("qwen_vl_utils ok")
print("llamafactory ok")
PY

echo "[setup] Done. Activate with: conda activate $ENV_NAME"
