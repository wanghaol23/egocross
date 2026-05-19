#!/usr/bin/env python3
"""Interpolate two sharded safetensors model directories.

The output is:

    out = (1 - alpha) * base + alpha * tuned

for every common floating-point tensor. Non-floating tensors are copied from
the tuned model. Tokenizer/config/processor files are copied from tuned as well.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Average two sharded safetensors model dirs.")
    parser.add_argument("--base", required=True, help="Original/base full model directory.")
    parser.add_argument("--tuned", required=True, help="Tuned/best full model directory.")
    parser.add_argument("--output", required=True, help="Output full model directory.")
    parser.add_argument("--alpha", type=float, required=True, help="Tuned weight in [0, 1].")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_index(model_dir: Path) -> dict[str, Any]:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        single = model_dir / "model.safetensors"
        if single.is_file():
            with safe_open(single, framework="pt", device="cpu") as f:
                return {
                    "metadata": {},
                    "weight_map": {key: single.name for key in f.keys()},
                }
        raise FileNotFoundError(f"No safetensors index/model found in {model_dir}")
    with index_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def copy_sidecar_files(src: Path, dst: Path) -> None:
    for path in src.iterdir():
        if path.name.endswith(".safetensors") or path.name == "model.safetensors.index.json":
            continue
        target = dst / path.name
        if path.is_dir():
            shutil.copytree(path, target, dirs_exist_ok=True)
        elif path.is_file():
            shutil.copy2(path, target)


def shard_to_keys(weight_map: dict[str, str]) -> dict[str, list[str]]:
    shards: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        shards.setdefault(shard, []).append(key)
    return shards


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base)
    tuned_dir = Path(args.tuned)
    output_dir = Path(args.output)
    alpha = float(args.alpha)

    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"--alpha must be in [0, 1], got {alpha}")
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output dir is non-empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    base_index = load_index(base_dir)
    tuned_index = load_index(tuned_dir)
    base_map = base_index["weight_map"]
    tuned_map = tuned_index["weight_map"]
    missing = sorted(set(tuned_map) - set(base_map))
    extra = sorted(set(base_map) - set(tuned_map))
    if missing or extra:
        raise ValueError(
            "Model tensor keys differ: "
            f"missing_in_base={len(missing)} extra_in_base={len(extra)}"
        )

    copy_sidecar_files(tuned_dir, output_dir)

    output_weight_map: dict[str, str] = {}
    for shard_name, keys in shard_to_keys(tuned_map).items():
        print(f"[INFO] writing shard {shard_name} with {len(keys)} tensors")
        tensors: dict[str, torch.Tensor] = {}
        tuned_files: dict[str, Any] = {}
        base_files: dict[str, Any] = {}
        try:
            for key in keys:
                tuned_shard = tuned_map[key]
                base_shard = base_map[key]
                if tuned_shard not in tuned_files:
                    tuned_files[tuned_shard] = safe_open(tuned_dir / tuned_shard, framework="pt", device="cpu")
                    tuned_files[tuned_shard].__enter__()
                if base_shard not in base_files:
                    base_files[base_shard] = safe_open(base_dir / base_shard, framework="pt", device="cpu")
                    base_files[base_shard].__enter__()

                tuned_tensor = tuned_files[tuned_shard].get_tensor(key)
                base_tensor = base_files[base_shard].get_tensor(key)
                if tuned_tensor.shape != base_tensor.shape:
                    raise ValueError(f"Shape mismatch for {key}: {base_tensor.shape} vs {tuned_tensor.shape}")

                if tuned_tensor.is_floating_point() and base_tensor.is_floating_point():
                    if alpha == 1.0:
                        out_tensor = tuned_tensor.clone()
                    elif alpha == 0.0:
                        out_tensor = base_tensor.clone()
                    else:
                        out_tensor = torch.lerp(
                            base_tensor.to(torch.float32),
                            tuned_tensor.to(torch.float32),
                            alpha,
                        ).to(tuned_tensor.dtype)
                else:
                    out_tensor = tuned_tensor.clone()

                tensors[key] = out_tensor.contiguous()
                output_weight_map[key] = shard_name
                del tuned_tensor, base_tensor, out_tensor

            save_file(tensors, output_dir / shard_name, metadata={"format": "pt"})
        finally:
            for opened in tuned_files.values():
                opened.__exit__(None, None, None)
            for opened in base_files.values():
                opened.__exit__(None, None, None)

    index = {
        "metadata": tuned_index.get("metadata", {}),
        "weight_map": output_weight_map,
    }
    with (output_dir / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"[DONE] wrote interpolated model alpha={alpha} to {output_dir}")


if __name__ == "__main__":
    main()
