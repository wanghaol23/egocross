#!/usr/bin/env python3
"""Patch exported Qwen3-VL configs whose text_config.rope_scaling is null."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


DEFAULT_ROPE_SCALING = {
    "mrope_interleaved": True,
    "mrope_section": [24, 20, 20],
    "rope_type": "default",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fix Qwen3-VL config.json rope_scaling=null export issue.")
    parser.add_argument("model_dirs", nargs="+", help="Model directories containing config.json.")
    parser.add_argument("--backup-suffix", default=".bak_rope_scaling")
    return parser.parse_args()


def patch_config(model_dir: Path, backup_suffix: str) -> None:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        print(f"[SKIP] missing config: {config_path}")
        return
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if config.get("model_type") != "qwen3_vl":
        print(f"[SKIP] not qwen3_vl: {config_path}")
        return
    text_config = config.setdefault("text_config", {})
    if text_config.get("rope_scaling") is not None:
        print(f"[OK] rope_scaling already set: {config_path}")
        return
    backup_path = config_path.with_name(config_path.name + backup_suffix)
    if not backup_path.exists():
        shutil.copy2(config_path, backup_path)
        print(f"[INFO] backup: {backup_path}")
    text_config["rope_scaling"] = DEFAULT_ROPE_SCALING
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"[PATCHED] {config_path}")


def main() -> None:
    args = parse_args()
    for item in args.model_dirs:
        patch_config(Path(item).expanduser().resolve(), args.backup_suffix)


if __name__ == "__main__":
    main()
