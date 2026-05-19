#!/usr/bin/env python3
"""Cross-validate Yes/No listwise LoRA hyperparameters on support splits.

The script uses only the official support set. For each domain it repeatedly
splits 20 support samples into 14 train and 6 validation samples, trains a small
adapter with train_yesno_listwise_lora.py, evaluates that adapter with
inference_yesno_ranking.py, and reports the best hyperparameter profile.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
TRAINER = SCRIPT_DIR / "train_yesno_listwise_lora.py"
INFER = WORKSPACE_ROOT / "inference" / "inference_yesno_ranking.py"
CONFIG_ROOT = WORKSPACE_ROOT / "EgoCross_SFT_qwen3vl4b" / "configs"
DEFAULT_PYTHON = Path("/share/home/group5/miniconda3/envs/Egocross/bin/python")

sys.path.insert(0, str(SCRIPT_DIR))
from train_yesno_from_yaml import parse_simple_yaml, resolve_train_json  # noqa: E402


@dataclass(frozen=True)
class TrialConfig:
    name: str
    epochs: int
    lr: float
    grad_accum: int
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    lora_targets: str
    early_stop_patience: int
    max_frames: int | None = None
    yesno_weight: float = 1.0
    listwise_weight: float = 1.0


def default_grid() -> list[TrialConfig]:
    return [
        TrialConfig(
            name="tiny_r4_e2_qv",
            epochs=2,
            lr=1e-5,
            grad_accum=2,
            lora_rank=4,
            lora_alpha=8,
            lora_dropout=0.1,
            lora_targets="q_proj,v_proj",
            early_stop_patience=1,
        ),
        TrialConfig(
            name="light_r8_e3_qv",
            epochs=3,
            lr=1e-5,
            grad_accum=2,
            lora_rank=8,
            lora_alpha=16,
            lora_dropout=0.1,
            lora_targets="q_proj,v_proj",
            early_stop_patience=2,
        ),
        TrialConfig(
            name="mid_r8_e4_qvo",
            epochs=4,
            lr=1e-5,
            grad_accum=2,
            lora_rank=8,
            lora_alpha=16,
            lora_dropout=0.1,
            lora_targets="q_proj,v_proj,o_proj",
            early_stop_patience=2,
        ),
        TrialConfig(
            name="strong_short_r16_e3_qvo",
            epochs=3,
            lr=1e-5,
            grad_accum=2,
            lora_rank=16,
            lora_alpha=32,
            lora_dropout=0.1,
            lora_targets="q_proj,v_proj,o_proj",
            early_stop_patience=2,
        ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 14/6 support CV for Yes/No listwise LoRA hyperparameters.")
    parser.add_argument("--workspace-root", type=Path, default=WORKSPACE_ROOT)
    parser.add_argument("--config-root", type=Path, default=CONFIG_ROOT)
    parser.add_argument("--output-root", type=Path, default=WORKSPACE_ROOT / "output" / "yesno_cv")
    parser.add_argument(
        "--python-bin",
        type=Path,
        default=Path(os.environ.get("YESNO_CV_PYTHON", str(DEFAULT_PYTHON if DEFAULT_PYTHON.is_file() else Path(sys.executable)))),
    )
    parser.add_argument("--domains", default=os.environ.get("YESNO_CV_DOMAINS", "animal,industry,surgery,xsports"))
    parser.add_argument("--splits", type=int, default=int(os.environ.get("YESNO_CV_SPLITS", "3")))
    parser.add_argument("--val-size", type=int, default=int(os.environ.get("YESNO_CV_VAL_SIZE", "6")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("YESNO_CV_SEED", "42")))
    parser.add_argument("--animal-max-frames", type=int, default=int(os.environ.get("YESNO_CV_ANIMAL_MAX_FRAMES", "8")))
    parser.add_argument("--detail-max-frames", type=int, default=int(os.environ.get("YESNO_CV_DETAIL_MAX_FRAMES", "16")))
    parser.add_argument(
        "--configs",
        default=os.environ.get("YESNO_CV_CONFIGS", ""),
        help="Comma-separated subset of config names. Default: all built-in configs.",
    )
    parser.add_argument("--keep-adapters", action="store_true", default=os.environ.get("YESNO_CV_KEEP_ADAPTERS", "0") == "1")
    parser.add_argument("--skip-existing", action="store_true", default=os.environ.get("YESNO_CV_SKIP_EXISTING", "1") == "1")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run_command(command: list[str], env: dict[str, str], dry_run: bool) -> None:
    print("[CMD]", " ".join(shlex.quote(part) for part in command), flush=True)
    if dry_run:
        return
    subprocess.run(command, check=True, env=env)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def config_for_domain(config_root: Path, domain: str) -> Path:
    path = config_root / f"lora_{domain}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing config for domain={domain}: {path}")
    return path


def resolved_max_frames(domain: str, cfg: TrialConfig, args: argparse.Namespace) -> int:
    if cfg.max_frames is not None:
        return cfg.max_frames
    return args.animal_max_frames if domain == "animal" else args.detail_max_frames


def make_split_indices(n: int, val_size: int, seed: int, split_idx: int) -> tuple[list[int], list[int]]:
    if val_size <= 0 or val_size >= n:
        raise ValueError(f"val_size must be in [1, {n - 1}], got {val_size}")
    rng = random.Random(seed + split_idx * 1009)
    indices = list(range(n))
    rng.shuffle(indices)
    val_indices = sorted(indices[:val_size])
    train_indices = sorted(indices[val_size:])
    return train_indices, val_indices


def write_split_files(raw_samples: list[dict[str, Any]], split_dir: Path, train_indices: list[int], val_indices: list[int]) -> tuple[Path, Path]:
    train_path = split_dir / "train.json"
    val_path = split_dir / "val.json"
    train_samples = [raw_samples[idx] for idx in train_indices]
    val_samples = [raw_samples[idx] for idx in val_indices]
    save_json(train_path, train_samples)
    save_json(val_path, val_samples)
    return train_path, val_path


def prediction_accuracy(pred_path: Path, val_path: Path) -> tuple[int, int, float]:
    preds = load_json(pred_path)
    vals = load_json(val_path)
    if len(preds) != len(vals):
        raise ValueError(f"Prediction length mismatch: {pred_path} has {len(preds)} rows, val has {len(vals)}")

    correct = 0
    total = 0
    for pred, raw in zip(preds, vals):
        messages = raw.get("messages", [])
        gold = ""
        if len(messages) >= 2:
            gold = str(messages[1].get("content", "")).strip().upper()[:1]
        if gold in {"A", "B", "C", "D"}:
            total += 1
            correct += int(str(pred.get("answer", "")).strip().upper() == gold)
    acc = correct / total if total else 0.0
    return correct, total, acc


def train_and_eval(
    domain: str,
    base_model: str,
    raw_samples: list[dict[str, Any]],
    cfg: TrialConfig,
    split_idx: int,
    args: argparse.Namespace,
    env: dict[str, str],
) -> dict[str, Any]:
    max_frames = resolved_max_frames(domain, cfg, args)
    run_dir = args.output_root / domain / cfg.name / f"split_{split_idx}"
    adapter_dir = run_dir / "adapter"
    pred_path = run_dir / "val_predictions.json"
    metrics_path = run_dir / "metrics.json"

    if args.skip_existing and metrics_path.is_file():
        print(f"[SKIP] Existing metrics: {metrics_path}", flush=True)
        return load_json(metrics_path)

    train_indices, val_indices = make_split_indices(len(raw_samples), args.val_size, args.seed, split_idx)
    train_path, val_path = write_split_files(raw_samples, run_dir, train_indices, val_indices)

    train_cmd = [
        str(args.python_bin),
        "-u",
        str(TRAINER),
        "--base-model",
        base_model,
        "--train-json",
        str(train_path),
        "--output-dir",
        str(adapter_dir),
        "--workspace-root",
        str(args.workspace_root),
        "--max-frames",
        str(max_frames),
        "--epochs",
        str(cfg.epochs),
        "--lr",
        str(cfg.lr),
        "--grad-accum",
        str(cfg.grad_accum),
        "--lora-rank",
        str(cfg.lora_rank),
        "--lora-alpha",
        str(cfg.lora_alpha),
        "--lora-dropout",
        str(cfg.lora_dropout),
        "--lora-targets",
        cfg.lora_targets,
        "--yesno-weight",
        str(cfg.yesno_weight),
        "--listwise-weight",
        str(cfg.listwise_weight),
        "--early-stop-patience",
        str(cfg.early_stop_patience),
        "--early-stop-min-delta",
        "0.0",
        "--early-stop-metric",
        "acc",
    ]
    run_command(train_cmd, env, args.dry_run)

    eval_env = env.copy()
    eval_env["YESNO_MAX_FRAMES"] = str(max_frames)
    eval_env["YESNO_TEXT_PRIOR"] = "0"
    eval_env["YESNO_SCORE_MODE"] = "next-token"
    eval_cmd = [
        str(args.python_bin),
        "-u",
        str(INFER),
        str(adapter_dir),
        str(val_path),
        str(pred_path),
        "--workspace-root",
        str(args.workspace_root),
        "--max-frames",
        str(max_frames),
        "--no-text-prior",
    ]
    run_command(eval_cmd, eval_env, args.dry_run)

    correct, total, acc = (0, 0, 0.0) if args.dry_run else prediction_accuracy(pred_path, val_path)
    result = {
        "domain": domain,
        "config": cfg.name,
        "split": split_idx,
        "correct": correct,
        "total": total,
        "acc": acc,
        "max_frames": max_frames,
        "train_indices": train_indices,
        "val_indices": val_indices,
        **asdict(cfg),
        "adapter_dir": str(adapter_dir),
        "pred_path": str(pred_path),
    }
    save_json(metrics_path, result)
    if not args.keep_adapters and adapter_dir.is_dir():
        shutil.rmtree(adapter_dir)
        result["adapter_dir_removed"] = True
        save_json(metrics_path, result)
    print(f"[RESULT] domain={domain} config={cfg.name} split={split_idx} acc={correct}/{total}={acc:.4f}", flush=True)
    return result


def summarize(results: list[dict[str, Any]], output_root: Path) -> None:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in results:
        grouped.setdefault((row["domain"], row["config"]), []).append(row)

    summary_rows = []
    for (domain, cfg_name), rows in sorted(grouped.items()):
        total_correct = sum(int(row["correct"]) for row in rows)
        total = sum(int(row["total"]) for row in rows)
        accs = [float(row["acc"]) for row in rows]
        summary_rows.append(
            {
                "domain": domain,
                "config": cfg_name,
                "splits": len(rows),
                "correct": total_correct,
                "total": total,
                "micro_acc": total_correct / total if total else 0.0,
                "mean_acc": sum(accs) / len(accs) if accs else 0.0,
                "min_acc": min(accs) if accs else 0.0,
                "max_acc": max(accs) if accs else 0.0,
            }
        )

    best_by_domain: dict[str, dict[str, Any]] = {}
    for row in summary_rows:
        old = best_by_domain.get(row["domain"])
        if old is None or (row["mean_acc"], row["micro_acc"]) > (old["mean_acc"], old["micro_acc"]):
            best_by_domain[row["domain"]] = row

    save_json(output_root / "cv_results.json", results)
    save_json(output_root / "cv_summary.json", {"summary": summary_rows, "best_by_domain": best_by_domain})

    csv_path = output_root / "cv_summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["domain", "config", "splits", "correct", "total", "micro_acc", "mean_acc", "min_acc", "max_acc"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n[SUMMARY] Best config by domain", flush=True)
    for domain, row in sorted(best_by_domain.items()):
        print(
            f"  {domain}: {row['config']} mean_acc={row['mean_acc']:.4f} "
            f"micro_acc={row['correct']}/{row['total']}={row['micro_acc']:.4f}",
            flush=True,
        )
    print(f"[SUMMARY] Wrote {output_root / 'cv_summary.json'} and {csv_path}", flush=True)


def main() -> None:
    args = parse_args()
    args.workspace_root = args.workspace_root.resolve()
    args.config_root = args.config_root.resolve()
    args.output_root = args.output_root.resolve()
    args.python_bin = args.python_bin.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)

    domains = [item.strip() for item in args.domains.split(",") if item.strip()]
    configs = default_grid()
    if args.configs:
        wanted = {item.strip() for item in args.configs.split(",") if item.strip()}
        configs = [cfg for cfg in configs if cfg.name in wanted]
        missing = wanted - {cfg.name for cfg in configs}
        if missing:
            raise ValueError(f"Unknown config names: {sorted(missing)}")
    if not configs:
        raise ValueError("No configs selected")

    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    all_results: list[dict[str, Any]] = []
    for domain in domains:
        yaml_path = config_for_domain(args.config_root, domain)
        yaml_cfg = parse_simple_yaml(yaml_path)
        base_model = yaml_cfg["model_name_or_path"]
        train_json = resolve_train_json(yaml_cfg)
        raw_samples = load_json(train_json)
        print(f"\n[DOMAIN] {domain} support={train_json} samples={len(raw_samples)} base_model={base_model}", flush=True)

        if len(raw_samples) <= args.val_size:
            raise ValueError(f"Domain {domain} has {len(raw_samples)} samples, val_size={args.val_size} is too large")

        for cfg in configs:
            for split_idx in range(args.splits):
                result = train_and_eval(domain, base_model, raw_samples, cfg, split_idx, args, env)
                all_results.append(result)
                summarize(all_results, args.output_root)


if __name__ == "__main__":
    main()
