#!/usr/bin/env python3
"""Launch the Yes/No + RAG trainer from a YAML config."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import train_yesno_from_yaml as base


WORKSPACE_ROOT = Path("/share/home/group5/workspace_egocross")
SCRIPT_DIR = Path(__file__).resolve().parent
TRAINER = SCRIPT_DIR / "train_yesno_listwise_lora_rag.py"


def resolve_output_dir_rag(config_path: Path, config: dict[str, str], override: str | None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    raw = config.get("adapter_output_dir") or config.get("output_dir") or "./output/yesno_listwise_lora_rag"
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

    passthrough = [
        ("max_frames", "--max-frames"),
        ("global_frames", "--global-frames"),
        ("detail_frames", "--detail-frames"),
        ("temporal_frames", "--temporal-frames"),
        ("prediction_frames", "--prediction-frames"),
        ("prompt_mode", "--prompt-mode"),
        ("question_type_cache", "--question-type-cache"),
        ("visual_notes_cache", "--visual-notes-cache"),
        ("industry_memory_cache", "--industry-memory-cache"),
        ("epochs", "--epochs"),
        ("lr", "--lr"),
        ("lr_scheduler_type", "--lr-scheduler-type"),
        ("warmup_ratio", "--warmup-ratio"),
        ("grad_accum", "--grad-accum"),
        ("lora_rank", "--lora-rank"),
        ("lora_alpha", "--lora-alpha"),
        ("lora_dropout", "--lora-dropout"),
        ("lora_targets", "--lora-targets"),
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
        elif attr in config:
            command.extend([flag, str(config[attr])])

    if args.save_every_epoch:
        command.append("--save-every-epoch")
    if args.no_shuffle_options:
        command.append("--no-shuffle-options")
    elif config.get("no_shuffle_options", "").lower() in {"1", "true", "yes", "on"}:
        command.append("--no-shuffle-options")
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Yes/No + RAG listwise LoRA training from a YAML config.")
    parser.add_argument("config_yaml", type=Path)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--workspace-root", type=Path, default=WORKSPACE_ROOT)
    parser.add_argument("--print-base-model", action="store_true")
    parser.add_argument("--print-train-json", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--global-frames", type=int, default=None)
    parser.add_argument("--detail-frames", type=int, default=None)
    parser.add_argument("--temporal-frames", type=int, default=None)
    parser.add_argument("--prediction-frames", type=int, default=None)
    parser.add_argument("--prompt-mode", choices=("raw", "type", "notes", "memory", "enhanced"), default=None)
    parser.add_argument("--question-type-cache", default=None)
    parser.add_argument("--visual-notes-cache", default=None)
    parser.add_argument("--industry-memory-cache", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-scheduler-type", default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--lora-targets", default=None)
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
    config = base.parse_simple_yaml(config_path)
    train_json = base.resolve_train_json(config)
    output_dir = resolve_output_dir_rag(config_path, config, args.output_dir)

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
