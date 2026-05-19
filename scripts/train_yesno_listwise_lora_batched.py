#!/usr/bin/env python3
"""Train Option-conditioned Yes/No Listwise LoRA for EgoCross support data.

This is a minimal custom trainer because standard SFT trainers do not expose
the grouped four-option listwise loss needed here.

For each original multiple-choice sample, the trainer scores all options:

    score_i = logP(Yes | video, question, option_i) - logP(No | video, question, option_i)

and optimizes by default:

    loss = yesno_weight * binary_yesno_loss + listwise_weight * CE(scores, gold_option)

Optionally, the grouped CE can be replaced with a margin pairwise ranking loss
and regularized toward the frozen base-model score distribution.

This variant keeps the objective unchanged, but batches the four independent
option prompts for each sample to reduce repeated model calls.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from PIL import Image
from transformers import AutoProcessor, get_scheduler

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
INFERENCE_DIR = WORKSPACE_ROOT / "inference"
sys.path.insert(0, str(INFERENCE_DIR))

from inference_tta_logprob import _load_base_vl_model, normalize_sample, option_body, sample_uniform  # noqa: E402
from inference_yesno_ranking import (  # noqa: E402
    build_chat_prompt,
    build_yesno_question,
    common_prefix_len,
    extract_gold_answer,
    get_option_texts,
    parse_candidates,
    processor_call,
    to_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train shared Yes/No Listwise LoRA on EgoCross support data.")
    parser.add_argument("--base-model", default="/share/home/group5/workspace_egocross/models/Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--train-json", default="/share/home/group5/workspace_egocross/data/support/train.json")
    parser.add_argument("--output-dir", default="/share/home/group5/workspace_egocross/output/yesno_listwise_lora/epoch_3")
    parser.add_argument("--workspace-root", default="/share/home/group5/workspace_egocross")
    parser.add_argument("--max-frames", type=int, default=int(os.environ.get("YESNO_MAX_FRAMES", "8")))
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("YESNO_EPOCHS", "5")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("YESNO_LR", "1e-5")))
    parser.add_argument(
        "--lr-scheduler-type",
        choices=("constant", "linear", "cosine", "cosine_with_restarts", "polynomial", "inverse_sqrt"),
        default=os.environ.get("YESNO_LR_SCHEDULER_TYPE", "constant"),
    )
    parser.add_argument("--warmup-ratio", type=float, default=float(os.environ.get("YESNO_WARMUP_RATIO", "0.0")))
    parser.add_argument("--weight-decay", type=float, default=float(os.environ.get("YESNO_WEIGHT_DECAY", "0.01")))
    parser.add_argument("--grad-accum", type=int, default=int(os.environ.get("YESNO_GRAD_ACCUM", "2")))
    parser.add_argument("--lora-rank", type=int, default=int(os.environ.get("YESNO_LORA_RANK", "8")))
    parser.add_argument("--lora-alpha", type=int, default=int(os.environ.get("YESNO_LORA_ALPHA", "16")))
    parser.add_argument("--lora-dropout", type=float, default=float(os.environ.get("YESNO_LORA_DROPOUT", "0.1")))
    parser.add_argument("--lora-targets", default=os.environ.get("YESNO_LORA_TARGETS", "q_proj,v_proj"))
    parser.add_argument(
        "--option-batch-size",
        type=int,
        default=int(os.environ.get("YESNO_OPTION_BATCH_SIZE", "4")),
        help="Number of option prompts to score in one forward pass. Use 2 or 1 if 4 OOMs.",
    )
    parser.add_argument("--yesno-weight", type=float, default=float(os.environ.get("YESNO_LOSS_WEIGHT", "1.0")))
    parser.add_argument("--listwise-weight", type=float, default=float(os.environ.get("LISTWISE_LOSS_WEIGHT", "1.0")))
    parser.add_argument(
        "--ranking-loss",
        choices=("listwise_ce", "pairwise_margin"),
        default=os.environ.get("YESNO_RANKING_LOSS", "listwise_ce"),
        help="Grouped ranking objective. pairwise_margin stops pushing once gold beats negatives by margin.",
    )
    parser.add_argument(
        "--pairwise-margin",
        type=float,
        default=float(os.environ.get("YESNO_PAIRWISE_MARGIN", "2.0")),
        help="Margin for pairwise gold-vs-negative ranking loss.",
    )
    parser.add_argument(
        "--base-kl-weight",
        type=float,
        default=float(os.environ.get("YESNO_BASE_KL_WEIGHT", "0.0")),
        help="Weight for KL regularization toward frozen base-model option-score distribution.",
    )
    parser.add_argument(
        "--base-kl-temperature",
        type=float,
        default=float(os.environ.get("YESNO_BASE_KL_TEMPERATURE", "1.0")),
        help="Temperature for base-model KL regularization.",
    )
    parser.add_argument("--yes-candidates", default=os.environ.get("YESNO_TRAIN_YES_CANDIDATES", "Yes, Yes"))
    parser.add_argument("--no-candidates", default=os.environ.get("YESNO_TRAIN_NO_CANDIDATES", "No, No"))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("YESNO_SEED", "42")))
    parser.add_argument("--log-every", type=int, default=int(os.environ.get("YESNO_LOG_EVERY", "1")))
    parser.add_argument("--save-every-epoch", action="store_true", default=os.environ.get("YESNO_SAVE_EVERY_EPOCH", "0") == "1")
    parser.add_argument(
        "--shuffle-options",
        action="store_true",
        default=os.environ.get("YESNO_SHUFFLE_OPTIONS", "1") == "1",
        help="Randomly permute option order inside each grouped listwise loss.",
    )
    parser.add_argument(
        "--no-shuffle-options",
        action="store_false",
        dest="shuffle_options",
        help="Disable option-order shuffling.",
    )
    parser.add_argument("--early-stop-patience", type=int, default=int(os.environ.get("YESNO_EARLY_STOP_PATIENCE", "2")))
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=float(os.environ.get("YESNO_EARLY_STOP_MIN_DELTA", "0.0")),
    )
    parser.add_argument(
        "--early-stop-metric",
        choices=("acc", "loss"),
        default=os.environ.get("YESNO_EARLY_STOP_METRIC", "acc"),
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_training_samples(path: Path, workspace_root: str) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    samples = []
    for idx, raw in enumerate(raw_samples, start=1):
        sample = normalize_sample(raw, idx, str(path), workspace_root)
        gold = extract_gold_answer(raw)
        if not gold:
            continue
        if not sample["image_paths"]:
            continue
        sample["gold_answer"] = gold
        samples.append(sample)
    return samples


def open_images(frame_paths: list[str]) -> list[Image.Image]:
    return [Image.open(path).convert("RGB") for path in frame_paths]


def completion_logprob_tensor(
    model: Any,
    processor: Any,
    prompt: str,
    images: list[Image.Image],
    completion: str,
) -> torch.Tensor:
    """Differentiable logP(completion | prompt)."""
    prompt_inputs = processor_call(processor, prompt, images)
    full_inputs = processor_call(processor, prompt + completion, images)
    prompt_ids = prompt_inputs["input_ids"][0].tolist()
    full_ids = full_inputs["input_ids"][0].tolist()
    start = common_prefix_len(prompt_ids, full_ids)
    if start >= len(full_ids):
        device = next(model.parameters()).device
        return torch.tensor(-math.inf, device=device)
    if start == 0:
        raise ValueError("Prompt and completion tokenizations have no shared prefix.")

    device = next(model.parameters()).device
    full_inputs = to_device(full_inputs, device)
    outputs = model(**full_inputs)
    logits = outputs.logits[0].float()
    pieces = []
    for pos in range(start, len(full_ids)):
        token_id = full_ids[pos]
        log_probs = torch.log_softmax(logits[pos - 1], dim=-1)
        pieces.append(log_probs[token_id])
    return torch.stack(pieces).sum()


def candidate_set_logprob(
    model: Any,
    processor: Any,
    prompt: str,
    images: list[Image.Image],
    candidates: list[str],
) -> torch.Tensor:
    values = [completion_logprob_tensor(model, processor, prompt, images, candidate) for candidate in candidates]
    return torch.logsumexp(torch.stack(values), dim=0)


def candidate_token_ids(processor: Any, candidates: list[str]) -> list[int]:
    token_ids: list[int] = []
    for candidate in candidates:
        encoded = processor.tokenizer.encode(candidate, add_special_tokens=False)
        if encoded:
            token_ids.append(encoded[0])
    if not token_ids:
        raise ValueError(f"No token ids found for candidates: {candidates}")
    return sorted(set(token_ids))


def yesno_next_token_logprobs(
    model: Any,
    processor: Any,
    prompt: str,
    images: list[Image.Image],
    yes_token_ids: list[int],
    no_token_ids: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable next-token Yes/No logprobs.

    This uses one forward pass per option and only keeps the final-position
    logits. The old completion scorer kept full-sequence logits and many
    candidate graphs, which is very memory hungry for long multimodal prompts.
    """
    inputs = processor_call(processor, prompt, images)
    device = next(model.parameters()).device
    inputs = to_device(inputs, device)
    outputs = model(**inputs)
    logits = outputs.logits[0, -1].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    yes_ids = torch.tensor(yes_token_ids, device=log_probs.device)
    no_ids = torch.tensor(no_token_ids, device=log_probs.device)
    yes_lp = torch.logsumexp(log_probs.index_select(0, yes_ids), dim=0)
    no_lp = torch.logsumexp(log_probs.index_select(0, no_ids), dim=0)
    return yes_lp, no_lp


def processor_batch_call(processor: Any, texts: list[str], image_groups: list[list[Image.Image]]) -> Any:
    """Batch multimodal prompts while preserving independent option contexts."""
    flat_images = [image for images in image_groups for image in images]
    if flat_images:
        try:
            return processor(text=texts, images=flat_images, padding=True, return_tensors="pt")
        except Exception:
            return processor(text=texts, images=image_groups, padding=True, return_tensors="pt")
    return processor(text=texts, padding=True, return_tensors="pt")


def yesno_next_token_logprobs_batch(
    model: Any,
    processor: Any,
    prompts: list[str],
    image_groups: list[list[Image.Image]],
    yes_token_ids: list[int],
    no_token_ids: list[int],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Differentiable batched next-token Yes/No logprobs.

    Each row is still an independent prompt. Batching only changes how the GPU
    executes the forward pass.
    """
    inputs = processor_batch_call(processor, prompts, image_groups)
    device = next(model.parameters()).device
    inputs = to_device(inputs, device)
    outputs = model(**inputs)
    logits = outputs.logits.float()

    if "attention_mask" in inputs:
        last_indices = inputs["attention_mask"].sum(dim=1).long() - 1
        batch_indices = torch.arange(logits.size(0), device=logits.device)
        next_token_logits = logits[batch_indices, last_indices]
    else:
        next_token_logits = logits[:, -1]

    log_probs = torch.log_softmax(next_token_logits, dim=-1)
    yes_ids = torch.tensor(yes_token_ids, device=log_probs.device)
    no_ids = torch.tensor(no_token_ids, device=log_probs.device)
    yes_lps_tensor = torch.logsumexp(log_probs.index_select(1, yes_ids), dim=1)
    no_lps_tensor = torch.logsumexp(log_probs.index_select(1, no_ids), dim=1)
    return list(yes_lps_tensor.unbind(0)), list(no_lps_tensor.unbind(0))


def score_option_order(
    model: Any,
    processor: Any,
    question: str,
    option_texts: dict[str, str],
    option_order: list[str],
    images: list[Image.Image],
    yes_token_ids: list[int],
    no_token_ids: list[int],
    option_batch_size: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    yes_lps = []
    no_lps = []
    scores = []
    prompts = []
    for letter in option_order:
        option_text = option_body(f"{letter}: {option_texts[letter]}")
        prompts.append(build_chat_prompt(processor, build_yesno_question(question, option_text), images))

    start = 0
    batch_size = max(1, int(option_batch_size))
    while start < len(prompts):
        current_batch_size = min(batch_size, len(prompts) - start)
        while True:
            chunk_prompts = prompts[start : start + current_batch_size]
            chunk_images = [images for _ in chunk_prompts]
            try:
                chunk_yes_lps, chunk_no_lps = yesno_next_token_logprobs_batch(
                    model,
                    processor,
                    chunk_prompts,
                    chunk_images,
                    yes_token_ids,
                    no_token_ids,
                )
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if current_batch_size <= 1:
                    raise
                current_batch_size = max(1, current_batch_size // 2)
                print(f"[WARN] Option batch OOM; retrying with option_batch_size={current_batch_size}")
        yes_lps.extend(chunk_yes_lps)
        no_lps.extend(chunk_no_lps)
        scores.extend([yes_lp - no_lp for yes_lp, no_lp in zip(chunk_yes_lps, chunk_no_lps)])
        start += current_batch_size
    return yes_lps, no_lps, scores


def ranking_loss_from_scores(score_tensor: torch.Tensor, gold_idx: int, args: argparse.Namespace) -> tuple[torch.Tensor, dict[str, Any]]:
    if args.ranking_loss == "listwise_ce":
        target = torch.tensor([gold_idx], device=score_tensor.device)
        loss = F.cross_entropy(score_tensor, target)
        return loss, {"pairwise_active": 0}

    scores = score_tensor.squeeze(0)
    gold_score = scores[gold_idx]
    wrong_indices = [idx for idx in range(scores.numel()) if idx != gold_idx]
    wrong_scores = scores[torch.tensor(wrong_indices, device=scores.device)]
    violations = F.relu(args.pairwise_margin - (gold_score - wrong_scores))
    loss = violations.mean()
    active = int((violations.detach() > 0).sum().item())
    return loss, {"pairwise_active": active}


def base_score_kl_loss(
    model: Any,
    processor: Any,
    sample: dict[str, Any],
    option_texts: dict[str, str],
    option_order: list[str],
    images: list[Image.Image],
    score_tensor: torch.Tensor,
    args: argparse.Namespace,
    yes_token_ids: list[int],
    no_token_ids: list[int],
) -> tuple[torch.Tensor, dict[str, float]]:
    if args.base_kl_weight <= 0:
        return torch.zeros((), device=score_tensor.device), {}

    context = model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext()
    with torch.no_grad(), context:
        _, _, base_scores = score_option_order(
            model,
            processor,
            sample["question"],
            option_texts,
            option_order,
            images,
            yes_token_ids,
            no_token_ids,
            args.option_batch_size,
        )
    base_score_tensor = torch.stack([score.detach() for score in base_scores]).unsqueeze(0).to(score_tensor.device)
    temperature = max(float(args.base_kl_temperature), 1e-6)
    adapter_log_probs = F.log_softmax(score_tensor / temperature, dim=-1)
    base_probs = F.softmax(base_score_tensor / temperature, dim=-1)
    kl_loss = F.kl_div(adapter_log_probs, base_probs, reduction="batchmean") * (temperature * temperature)
    debug = {
        "base_kl_loss": float(kl_loss.detach().cpu().item()),
        "base_pred_idx": float(base_score_tensor.detach().argmax(dim=-1).item()),
    }
    return kl_loss, debug


def compute_group_loss(
    model: Any,
    processor: Any,
    sample: dict[str, Any],
    args: argparse.Namespace,
    yes_token_ids: list[int],
    no_token_ids: list[int],
) -> tuple[torch.Tensor, dict[str, Any]]:
    frame_paths = sample_uniform(sample["image_paths"], args.max_frames)
    images = open_images(frame_paths)
    try:
        option_texts = get_option_texts(sample["options"])
        option_order = list("ABCD")
        if args.shuffle_options:
            random.shuffle(option_order)
        gold_idx = option_order.index(sample["gold_answer"])
        scores = []
        yesno_losses = []
        debug_scores: dict[str, float] = {}
        yes_lps, no_lps, scores = score_option_order(
            model,
            processor,
            sample["question"],
            option_texts,
            option_order,
            images,
            yes_token_ids,
            no_token_ids,
            args.option_batch_size,
        )

        for idx, letter in enumerate(option_order):
            yes_lp = yes_lps[idx]
            no_lp = no_lps[idx]
            score = scores[idx]
            binary_logits = torch.stack([no_lp, yes_lp]).unsqueeze(0)
            binary_target = torch.tensor([1 if idx == gold_idx else 0], device=binary_logits.device)
            yesno_losses.append(F.cross_entropy(binary_logits, binary_target))
            debug_scores[letter] = float(score.detach().cpu().item())

        score_tensor = torch.stack(scores).unsqueeze(0)
        ranking_loss, ranking_info = ranking_loss_from_scores(score_tensor, gold_idx, args)
        base_kl_loss, base_kl_info = base_score_kl_loss(
            model,
            processor,
            sample,
            option_texts,
            option_order,
            images,
            score_tensor,
            args,
            yes_token_ids,
            no_token_ids,
        )
        yesno_loss = torch.stack(yesno_losses).mean()
        loss = args.yesno_weight * yesno_loss + args.listwise_weight * ranking_loss + args.base_kl_weight * base_kl_loss
        pred = "ABCD"[int(score_tensor.detach().argmax(dim=-1).item())]
        pred = option_order[int(score_tensor.detach().argmax(dim=-1).item())]

        return loss, {
            "pred": pred,
            "gold": sample["gold_answer"],
            "yesno_loss": float(yesno_loss.detach().cpu().item()),
            "listwise_loss": float(ranking_loss.detach().cpu().item()),
            "ranking_loss": float(ranking_loss.detach().cpu().item()),
            "base_kl_loss": float(base_kl_loss.detach().cpu().item()),
            "ranking_mode": args.ranking_loss,
            "scores": debug_scores,
            "option_order": "".join(option_order),
            "frame_count": len(frame_paths),
            **ranking_info,
            **base_kl_info,
        }
    finally:
        for image in images:
            image.close()


def save_adapter(model: Any, processor: Any, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)


def copy_adapter(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def save_training_metrics(metrics: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "training_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def save_training_plot(metrics: dict[str, Any], output_dir: Path) -> None:
    epochs = metrics.get("epochs", [])
    if not epochs:
        return

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[WARN] Could not save training plot: {exc}")
        return

    xs = [item["epoch"] for item in epochs]
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(xs, [item["avg_total_loss"] for item in epochs], marker="o", label="total")
    axes[0].plot(xs, [item["avg_yesno_loss"] for item in epochs], marker="o", label="yes/no")
    axes[0].plot(xs, [item["avg_ranking_loss"] for item in epochs], marker="o", label="ranking")
    axes[0].plot(xs, [item["avg_base_kl_loss"] for item in epochs], marker="o", label="base KL")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Training losses")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(xs, [item["train_acc"] for item in epochs], marker="o", label="train acc")
    axes[1].plot(xs, [item["last_lr"] for item in epochs], marker="o", label="last lr")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("value")
    axes[1].set_title("Training accuracy and learning rate")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    train_json = Path(args.train_json)
    output_dir = Path(args.output_dir)
    yes_candidates = parse_candidates(args.yes_candidates)
    no_candidates = parse_candidates(args.no_candidates)

    print(f"[INFO] base_model: {args.base_model}")
    print(f"[INFO] train_json: {train_json}")
    print(f"[INFO] output_dir: {output_dir}")
    print(f"[INFO] max_frames: {args.max_frames}")
    print(f"[INFO] epochs/lr/grad_accum: {args.epochs}/{args.lr}/{args.grad_accum}")
    print(f"[INFO] LoRA r/alpha/dropout: {args.lora_rank}/{args.lora_alpha}/{args.lora_dropout}")
    print(f"[INFO] LoRA targets: {args.lora_targets}")
    print(f"[INFO] option_batch_size: {args.option_batch_size}")
    print(
        "[INFO] ranking/base regularization: "
        f"mode={args.ranking_loss} margin={args.pairwise_margin} "
        f"base_kl_weight={args.base_kl_weight} base_kl_temperature={args.base_kl_temperature}"
    )
    print(f"[INFO] shuffle_options: {args.shuffle_options}")
    print(
        "[INFO] early stopping: "
        f"metric={args.early_stop_metric} patience={args.early_stop_patience} "
        f"min_delta={args.early_stop_min_delta}"
    )
    print(f"[INFO] yes_candidates: {yes_candidates}")
    print(f"[INFO] no_candidates: {no_candidates}")

    samples = load_training_samples(train_json, args.workspace_root)
    if not samples:
        raise RuntimeError(f"No valid training samples found in {train_json}")
    print(f"[INFO] Loaded {len(samples)} grouped samples")

    torch.backends.cuda.matmul.allow_tf32 = True
    model = _load_base_vl_model(args.base_model)
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    if getattr(processor, "tokenizer", None) is not None and processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[item.strip() for item in args.lora_targets.split(",") if item.strip()],
    )
    model = get_peft_model(model, lora_config)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    yes_token_ids = candidate_token_ids(processor, yes_candidates)
    no_token_ids = candidate_token_ids(processor, no_candidates)
    print(f"[INFO] yes_token_ids: {yes_token_ids}")
    print(f"[INFO] no_token_ids: {no_token_ids}")

    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(samples) / args.grad_accum)
    total_training_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_training_steps * args.warmup_ratio)
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )
    print(
        "[INFO] lr scheduler: "
        f"type={args.lr_scheduler_type} warmup_ratio={args.warmup_ratio} "
        f"warmup_steps={warmup_steps} total_steps={total_training_steps}"
    )
    metrics: dict[str, Any] = {
        "config": {
            "base_model": args.base_model,
            "train_json": str(train_json),
            "output_dir": str(output_dir),
            "max_frames": args.max_frames,
            "epochs": args.epochs,
            "lr": args.lr,
            "lr_scheduler_type": args.lr_scheduler_type,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "total_training_steps": total_training_steps,
            "weight_decay": args.weight_decay,
            "grad_accum": args.grad_accum,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "lora_targets": args.lora_targets,
            "option_batch_size": args.option_batch_size,
            "yesno_weight": args.yesno_weight,
            "listwise_weight": args.listwise_weight,
            "ranking_loss": args.ranking_loss,
            "pairwise_margin": args.pairwise_margin,
            "base_kl_weight": args.base_kl_weight,
            "base_kl_temperature": args.base_kl_temperature,
            "early_stop_patience": args.early_stop_patience,
            "early_stop_metric": args.early_stop_metric,
            "shuffle_options": args.shuffle_options,
            "num_samples": len(samples),
        },
        "steps": [],
        "epochs": [],
    }

    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    model.train()
    best_metric = -math.inf if args.early_stop_metric == "acc" else math.inf
    best_epoch = 0
    epochs_without_improve = 0
    best_dir = output_dir.with_name(output_dir.name + "_best_tmp")
    if best_dir.is_dir():
        shutil.rmtree(best_dir)

    for epoch in range(1, args.epochs + 1):
        random.shuffle(samples)
        epoch_loss = 0.0
        epoch_yesno_loss = 0.0
        epoch_ranking_loss = 0.0
        epoch_base_kl_loss = 0.0
        epoch_correct = 0
        for sample_idx, sample in enumerate(samples, start=1):
            loss, info = compute_group_loss(model, processor, sample, args, yes_token_ids, no_token_ids)
            (loss / args.grad_accum).backward()
            total_loss = float(loss.detach().cpu().item())
            yesno_loss = float(info["yesno_loss"])
            ranking_loss = float(info["ranking_loss"])
            base_kl_loss = float(info["base_kl_loss"])
            is_correct = int(info["pred"] == info["gold"])
            did_step = False
            epoch_loss += total_loss
            epoch_yesno_loss += yesno_loss
            epoch_ranking_loss += ranking_loss
            epoch_base_kl_loss += base_kl_loss
            epoch_correct += is_correct

            if sample_idx % args.grad_accum == 0 or sample_idx == len(samples):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), max_norm=1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                did_step = True

            metrics["steps"].append(
                {
                    "epoch": epoch,
                    "sample_idx": sample_idx,
                    "sample_id": sample.get("id"),
                    "global_step": global_step,
                    "did_optimizer_step": did_step,
                    "total_loss": total_loss,
                    "yesno_loss": yesno_loss,
                    "ranking_loss": ranking_loss,
                    "base_kl_loss": base_kl_loss,
                    "pred": info["pred"],
                    "gold": info["gold"],
                    "correct": is_correct,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "ranking_mode": info.get("ranking_mode", args.ranking_loss),
                    "scores": info.get("scores", {}),
                }
            )

            if sample_idx % args.log_every == 0:
                print(
                    f"[TRAIN] epoch={epoch} sample={sample_idx}/{len(samples)} "
                    f"loss={float(loss.detach().cpu().item()):.4f} "
                    f"yesno={info['yesno_loss']:.4f} rank={info['ranking_loss']:.4f} "
                    f"kl={info['base_kl_loss']:.4f} "
                    f"pred={info['pred']} gold={info['gold']} scores={info['scores']}"
                )

        avg_loss = epoch_loss / len(samples)
        avg_yesno_loss = epoch_yesno_loss / len(samples)
        avg_ranking_loss = epoch_ranking_loss / len(samples)
        avg_base_kl_loss = epoch_base_kl_loss / len(samples)
        acc = epoch_correct / len(samples)
        print(f"[EPOCH] epoch={epoch} avg_loss={avg_loss:.4f} train_acc={epoch_correct}/{len(samples)}={acc:.4f}")
        metrics["epochs"].append(
            {
                "epoch": epoch,
                "avg_total_loss": avg_loss,
                "avg_yesno_loss": avg_yesno_loss,
                "avg_ranking_loss": avg_ranking_loss,
                "avg_base_kl_loss": avg_base_kl_loss,
                "train_correct": epoch_correct,
                "num_samples": len(samples),
                "train_acc": acc,
                "last_lr": float(optimizer.param_groups[0]["lr"]),
                "global_step": global_step,
            }
        )
        save_training_metrics(metrics, output_dir)
        save_training_plot(metrics, output_dir)
        if args.save_every_epoch:
            save_adapter(model, processor, output_dir / f"epoch_{epoch}")

        if args.early_stop_patience > 0:
            current_metric = acc if args.early_stop_metric == "acc" else avg_loss
            if args.early_stop_metric == "acc":
                improved = current_metric > best_metric + args.early_stop_min_delta
            else:
                improved = current_metric < best_metric - args.early_stop_min_delta

            if improved:
                best_metric = current_metric
                best_epoch = epoch
                epochs_without_improve = 0
                save_adapter(model, processor, best_dir)
                print(f"[EARLY] New best epoch={best_epoch} {args.early_stop_metric}={best_metric:.4f}")
            else:
                epochs_without_improve += 1
                print(
                    f"[EARLY] No improvement for {epochs_without_improve}/"
                    f"{args.early_stop_patience} epochs; best_epoch={best_epoch} "
                    f"best_{args.early_stop_metric}={best_metric:.4f}"
                )
                if epochs_without_improve >= args.early_stop_patience:
                    print(f"[EARLY] Stopping at epoch={epoch}")
                    break

    if args.early_stop_patience > 0 and best_dir.is_dir():
        copy_adapter(best_dir, output_dir)
        shutil.rmtree(best_dir)
        print(f"[DONE] Restored best epoch={best_epoch} {args.early_stop_metric}={best_metric:.4f}")
    else:
        save_adapter(model, processor, output_dir)
    metrics["final"] = {
        "saved_adapter": str(output_dir),
        "global_step": global_step,
        "best_epoch": best_epoch if args.early_stop_patience > 0 else None,
        "best_metric": best_metric if args.early_stop_patience > 0 and best_epoch else None,
    }
    save_training_metrics(metrics, output_dir)
    save_training_plot(metrics, output_dir)
    print(f"[DONE] Saved Yes/No Listwise LoRA adapter to: {output_dir}")
    print(f"[DONE] Saved training metrics to: {output_dir / 'training_metrics.json'}")
    print(f"[DONE] Saved training curves to: {output_dir / 'training_curves.png'}")


if __name__ == "__main__":
    main()
