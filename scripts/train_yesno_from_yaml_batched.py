#!/usr/bin/env python3
"""Launch the batched Yes/No listwise trainer from an EgoCross LoRA YAML config.

The LLaMA-Factory YAML files are still useful as the single source of truth for
model, dataset, and LoRA settings, but the Yes/No listwise objective needs the
custom trainer in train_yesno_listwise_lora_batched.py.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path("/share/home/group5/workspace_egocross")
SCRIPT_DIR = Path(__file__).resolve().parent
TRAINER = SCRIPT_DIR / "train_yesno_listwise_lora_batched.py"


def parse_simple_yaml(path: Path) -> dict[str, str]:
    """Parse the simple key: value YAML style used by the training configs."""
    values: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.split("#", 1)[0].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            values[key] = value
    return values


def load_dataset_info(dataset_dir: Path) -> dict[str, Any]:
    info_path = dataset_dir / "dataset_info.json"
    with info_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_train_json(config: dict[str, str]) -> Path:
    dataset_name = config.get("dataset")
    dataset_dir = Path(config.get("dataset_dir", ""))
    if not dataset_dir.is_absolute():
        dataset_dir = WORKSPACE_ROOT / dataset_dir
    info = load_dataset_info(dataset_dir)
    if dataset_name not in info:
        raise KeyError(f"Dataset {dataset_name!r} not found in {dataset_dir / 'dataset_info.json'}")
    file_name = info[dataset_name]["file_name"]
    return dataset_dir / file_name


def resolve_output_dir(config_path: Path, config: dict[str, str], override: str | None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    raw = config.get("output_dir", "./output/yesno_listwise_lora")
    path = Path(raw)
    if path.is_absolute():
        return path
    return (config_path.parent.parent / path).resolve()


def build_command(args: argparse.Namespace, config: dict[str, str], train_json: Path, output_dir: Path) -> list[str]:
    command = [
        sys.executable,
        "-u",
        str(TRAINER),
        "--base-model",
        config["model_name_or_path"],
        "--train-json",
        str(train_json),
        "--output-dir",
        str(output_dir),
        "--workspace-root",
        str(args.workspace_root),
    ]

    if args.use_yaml_hparams:
        yaml_to_trainer = {
            "learning_rate": "--lr",
            "lr_scheduler_type": "--lr-scheduler-type",
            "warmup_ratio": "--warmup-ratio",
            "num_train_epochs": "--epochs",
            "gradient_accumulation_steps": "--grad-accum",
            "lora_rank": "--lora-rank",
            "lora_alpha": "--lora-alpha",
            "lora_dropout": "--lora-dropout",
            "lora_target": "--lora-targets",
        }
        for yaml_key, cli_key in yaml_to_trainer.items():
            if yaml_key in config:
                command.extend([cli_key, config[yaml_key]])

    passthrough = [
        ("max_frames", "--max-frames"),
        ("epochs", "--epochs"),
        ("lr", "--lr"),
        ("lr_scheduler_type", "--lr-scheduler-type"),
        ("warmup_ratio", "--warmup-ratio"),
        ("grad_accum", "--grad-accum"),
        ("lora_rank", "--lora-rank"),
        ("lora_alpha", "--lora-alpha"),
        ("lora_dropout", "--lora-dropout"),
        ("lora_targets", "--lora-targets"),
        ("option_batch_size", "--option-batch-size"),
        ("yesno_weight", "--yesno-weight"),
        ("listwise_weight", "--listwise-weight"),
        ("ranking_loss", "--ranking-loss"),
        ("pairwise_margin", "--pairwise-margin"),
        ("base_kl_weight", "--base-kl-weight"),
        ("base_kl_temperature", "--base-kl-temperature"),
        ("early_stop_patience", "--early-stop-patience"),
        ("early_stop_min_delta", "--early-stop-min-delta"),
        ("early_stop_metric", "--early-stop-metric"),
    ]
    for attr, flag in passthrough:
        value = getattr(args, attr)
        if value is not None:
            command.extend([flag, str(value)])

    if args.save_every_epoch:
        command.append("--save-every-epoch")
    if args.no_shuffle_options:
        command.append("--no-shuffle-options")
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Yes/No listwise LoRA training from a LLaMA-Factory YAML config.")
    parser.add_argument("config_yaml", type=Path)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--workspace-root", type=Path, default=WORKSPACE_ROOT)
    parser.add_argument("--use-yaml-hparams", action="store_true", help="Use lr/epochs/LoRA settings from the YAML.")
    parser.add_argument("--print-base-model", action="store_true")
    parser.add_argument("--print-train-json", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-scheduler-type", default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--lora-targets", default=None)
    parser.add_argument("--option-batch-size", type=int, default=None)
    parser.add_argument("--yesno-weight", type=float, default=None)
    parser.add_argument("--listwise-weight", type=float, default=None)
    parser.add_argument("--ranking-loss", choices=("listwise_ce", "pairwise_margin"), default=None)
    parser.add_argument("--pairwise-margin", type=float, default=None)
    parser.add_argument("--base-kl-weight", type=float, default=None)
    parser.add_argument("--base-kl-temperature", type=float, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument("--early-stop-min-delta", type=float, default=None)
    parser.add_argument("--early-stop-metric", choices=("acc", "loss"), default=None)
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--no-shuffle-options", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config_yaml.resolve()
    config = parse_simple_yaml(config_path)
    train_json = resolve_train_json(config)
    output_dir = resolve_output_dir(config_path, config, args.output_dir)

    if args.print_base_model:
        print(config["model_name_or_path"])
        return
    if args.print_train_json:
        print(train_json)
        return

    command = build_command(args, config, train_json, output_dir)
    print("[INFO] Launching:", " ".join(shlex.quote(part) for part in command))
    if args.dry_run:
        return

    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTHONUNBUFFERED", "1")
    subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
