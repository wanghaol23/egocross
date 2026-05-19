#!/usr/bin/env python3
"""Train Yes/No listwise LoRA with optional RAG prompt enhancement."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoProcessor, get_scheduler

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
INFERENCE_DIR = WORKSPACE_ROOT / "inference"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

import train_yesno_listwise_lora as base  # noqa: E402
from yesno_rag_utils import (  # noqa: E402
    build_yesno_rag_question,
    default_cache_path,
    enrich_sample_with_rag,
    load_rag_caches,
    select_rag_frame_paths,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Yes/No listwise LoRA with RAG prompt enhancement.")
    parser.add_argument("--base-model", default="/share/home/group5/workspace_egocross/models/Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--train-json", default="/share/home/group5/workspace_egocross/data/support/train.json")
    parser.add_argument("--output-dir", default="/share/home/group5/workspace_egocross/output/yesno_listwise_lora_rag/epoch_3")
    parser.add_argument("--workspace-root", default="/share/home/group5/workspace_egocross")
    parser.add_argument("--max-frames", type=int, default=int(os.environ.get("YESNO_MAX_FRAMES", "8")))
    parser.add_argument("--global-frames", type=int, default=int(os.environ.get("YESNO_GLOBAL_FRAMES", "0")))
    parser.add_argument("--detail-frames", type=int, default=int(os.environ.get("YESNO_DETAIL_FRAMES", "0")))
    parser.add_argument("--temporal-frames", type=int, default=int(os.environ.get("YESNO_TEMPORAL_FRAMES", "0")))
    parser.add_argument("--prediction-frames", type=int, default=int(os.environ.get("YESNO_PREDICTION_FRAMES", "0")))
    parser.add_argument("--prompt-mode", choices=("raw", "type", "notes", "memory", "enhanced"), default=os.environ.get("YESNO_PROMPT_MODE", "enhanced"))
    parser.add_argument("--question-type-cache", default=os.environ.get("QUESTION_TYPE_CACHE", default_cache_path("question_types_support.json")))
    parser.add_argument("--visual-notes-cache", default=os.environ.get("VN_NOTES_CACHE", default_cache_path("visual_notes_train_all.json")))
    parser.add_argument(
        "--industry-memory-cache",
        default=os.environ.get("INDUSTRY_MEMORY_CACHE", default_cache_path("industry_memory_support", "industry_memory.json")),
    )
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
    parser.add_argument("--yesno-weight", type=float, default=float(os.environ.get("YESNO_LOSS_WEIGHT", "1.0")))
    parser.add_argument("--listwise-weight", type=float, default=float(os.environ.get("LISTWISE_LOSS_WEIGHT", "1.0")))
    parser.add_argument("--ranking-loss", choices=("listwise_ce", "pairwise_margin"), default=os.environ.get("YESNO_RANKING_LOSS", "listwise_ce"))
    parser.add_argument("--pairwise-margin", type=float, default=float(os.environ.get("YESNO_PAIRWISE_MARGIN", "2.0")))
    parser.add_argument("--base-kl-weight", type=float, default=float(os.environ.get("YESNO_BASE_KL_WEIGHT", "0.0")))
    parser.add_argument("--base-kl-temperature", type=float, default=float(os.environ.get("YESNO_BASE_KL_TEMPERATURE", "1.0")))
    parser.add_argument("--yes-candidates", default=os.environ.get("YESNO_TRAIN_YES_CANDIDATES", "Yes, Yes"))
    parser.add_argument("--no-candidates", default=os.environ.get("YESNO_TRAIN_NO_CANDIDATES", "No, No"))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("YESNO_SEED", "42")))
    parser.add_argument("--log-every", type=int, default=int(os.environ.get("YESNO_LOG_EVERY", "1")))
    parser.add_argument("--save-every-epoch", action="store_true", default=os.environ.get("YESNO_SAVE_EVERY_EPOCH", "0") == "1")
    parser.add_argument("--shuffle-options", action="store_true", default=os.environ.get("YESNO_SHUFFLE_OPTIONS", "1") == "1")
    parser.add_argument("--no-shuffle-options", action="store_false", dest="shuffle_options")
    parser.add_argument("--early-stop-patience", type=int, default=int(os.environ.get("YESNO_EARLY_STOP_PATIENCE", "2")))
    parser.add_argument("--early-stop-min-delta", type=float, default=float(os.environ.get("YESNO_EARLY_STOP_MIN_DELTA", "0.0")))
    parser.add_argument("--early-stop-metric", choices=("acc", "loss"), default=os.environ.get("YESNO_EARLY_STOP_METRIC", "acc"))
    return parser.parse_args()


def score_option_order(
    model: Any,
    processor: Any,
    sample: dict[str, Any],
    option_texts: dict[str, str],
    option_order: list[str],
    images: list[Any],
    yes_token_ids: list[int],
    no_token_ids: list[int],
    prompt_mode: str,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    yes_lps: list[torch.Tensor] = []
    no_lps: list[torch.Tensor] = []
    scores: list[torch.Tensor] = []
    for letter in option_order:
        option_text = base.option_body(f"{letter}: {option_texts[letter]}")
        prompt_text = build_yesno_rag_question(
            sample["question"],
            option_text,
            question_type=sample.get("question_type"),
            visual_notes=sample.get("visual_notes"),
            industry_memory=sample.get("industry_memory"),
            prompt_mode=prompt_mode,
        )
        prompt = base.build_chat_prompt(processor, prompt_text, images)
        yes_lp, no_lp = base.yesno_next_token_logprobs(
            model,
            processor,
            prompt,
            images,
            yes_token_ids,
            no_token_ids,
        )
        yes_lps.append(yes_lp)
        no_lps.append(no_lp)
        scores.append(yes_lp - no_lp)
    return yes_lps, no_lps, scores


def base_score_kl_loss_rag(
    model: Any,
    processor: Any,
    sample: dict[str, Any],
    option_texts: dict[str, str],
    option_order: list[str],
    images: list[Any],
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
            sample,
            option_texts,
            option_order,
            images,
            yes_token_ids,
            no_token_ids,
            args.prompt_mode,
        )
    base_score_tensor = torch.stack([score.detach() for score in base_scores]).unsqueeze(0).to(score_tensor.device)
    temperature = max(float(args.base_kl_temperature), 1e-6)
    adapter_log_probs = F.log_softmax(score_tensor / temperature, dim=-1)
    base_probs = F.softmax(base_score_tensor / temperature, dim=-1)
    kl_loss = F.kl_div(adapter_log_probs, base_probs, reduction="batchmean") * (temperature * temperature)
    return kl_loss, {
        "base_kl_loss": float(kl_loss.detach().cpu().item()),
        "base_pred_idx": float(base_score_tensor.detach().argmax(dim=-1).item()),
    }


def compute_group_loss(
    model: Any,
    processor: Any,
    sample: dict[str, Any],
    args: argparse.Namespace,
    yes_token_ids: list[int],
    no_token_ids: list[int],
) -> tuple[torch.Tensor, dict[str, Any]]:
    frame_paths = select_rag_frame_paths(
        sample,
        max_frames=args.max_frames,
        global_frames=args.global_frames,
        detail_frames=args.detail_frames,
        temporal_frames=args.temporal_frames,
        prediction_frames=args.prediction_frames,
    )
    images = base.open_images(frame_paths)
    try:
        option_texts = base.get_option_texts(sample["options"])
        option_order = list("ABCD")
        if args.shuffle_options:
            random.shuffle(option_order)
        gold_idx = option_order.index(sample["gold_answer"])
        yes_lps, no_lps, scores = score_option_order(
            model,
            processor,
            sample,
            option_texts,
            option_order,
            images,
            yes_token_ids,
            no_token_ids,
            args.prompt_mode,
        )

        yesno_losses: list[torch.Tensor] = []
        debug_scores: dict[str, float] = {}
        for idx, letter in enumerate(option_order):
            yes_lp = yes_lps[idx]
            no_lp = no_lps[idx]
            score = scores[idx]
            binary_logits = torch.stack([no_lp, yes_lp]).unsqueeze(0)
            binary_target = torch.tensor([1 if idx == gold_idx else 0], device=binary_logits.device)
            yesno_losses.append(F.cross_entropy(binary_logits, binary_target))
            debug_scores[letter] = float(score.detach().cpu().item())

        score_tensor = torch.stack(scores).unsqueeze(0)
        ranking_loss, ranking_info = base.ranking_loss_from_scores(score_tensor, gold_idx, args)
        base_kl_loss, base_kl_info = base_score_kl_loss_rag(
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
            "question_type": sample.get("question_type"),
            "prompt_mode": args.prompt_mode,
            **ranking_info,
            **base_kl_info,
        }
    finally:
        for image in images:
            image.close()


def main() -> None:
    args = parse_args()
    base.set_seed(args.seed)
    train_json = Path(args.train_json)
    output_dir = Path(args.output_dir)
    yes_candidates = base.parse_candidates(args.yes_candidates)
    no_candidates = base.parse_candidates(args.no_candidates)

    print(f"[INFO] base_model: {args.base_model}")
    print(f"[INFO] train_json: {train_json}")
    print(f"[INFO] output_dir: {output_dir}")
    print(f"[INFO] prompt_mode: {args.prompt_mode}")
    print(f"[INFO] question_type_cache: {args.question_type_cache or '(none)'}")
    print(f"[INFO] visual_notes_cache: {args.visual_notes_cache or '(none)'}")
    print(f"[INFO] industry_memory_cache: {args.industry_memory_cache or '(none)'}")
    print(
        "[INFO] frame policy: "
        f"max={args.max_frames} global={args.global_frames} detail={args.detail_frames} "
        f"temporal={args.temporal_frames} prediction={args.prediction_frames}"
    )
    print(f"[INFO] epochs/lr/grad_accum: {args.epochs}/{args.lr}/{args.grad_accum}")
    print(f"[INFO] LoRA r/alpha/dropout: {args.lora_rank}/{args.lora_alpha}/{args.lora_dropout}")
    print(f"[INFO] LoRA targets: {args.lora_targets}")

    samples = base.load_training_samples(train_json, args.workspace_root)
    if not samples:
        raise RuntimeError(f"No valid training samples found in {train_json}")
    qtype_cache, notes_cache, memory_cache = load_rag_caches(
        args.question_type_cache,
        args.visual_notes_cache,
        args.industry_memory_cache,
    )
    for sample in samples:
        enrich_sample_with_rag(sample, qtype_cache, notes_cache, memory_cache)
    print(f"[INFO] Loaded {len(samples)} grouped samples")

    torch.backends.cuda.matmul.allow_tf32 = True
    model = base._load_base_vl_model(args.base_model)
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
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
    yes_token_ids = base.candidate_token_ids(processor, yes_candidates)
    no_token_ids = base.candidate_token_ids(processor, no_candidates)
    print(f"[INFO] yes_token_ids: {yes_token_ids}")
    print(f"[INFO] no_token_ids: {no_token_ids}")

    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(samples) / args.grad_accum)
    total_training_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_training_steps * args.warmup_ratio)
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )

    metrics: dict[str, Any] = {
        "config": {
            "base_model": args.base_model,
            "train_json": str(train_json),
            "output_dir": str(output_dir),
            "prompt_mode": args.prompt_mode,
            "question_type_cache": args.question_type_cache,
            "visual_notes_cache": args.visual_notes_cache,
            "industry_memory_cache": args.industry_memory_cache,
            "max_frames": args.max_frames,
            "global_frames": args.global_frames,
            "detail_frames": args.detail_frames,
            "temporal_frames": args.temporal_frames,
            "prediction_frames": args.prediction_frames,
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
                    "question_type": info.get("question_type"),
                    "prompt_mode": info.get("prompt_mode", args.prompt_mode),
                    "scores": info.get("scores", {}),
                }
            )

            if sample_idx % args.log_every == 0:
                print(
                    f"[TRAIN] epoch={epoch} sample={sample_idx}/{len(samples)} "
                    f"loss={total_loss:.4f} yesno={yesno_loss:.4f} rank={ranking_loss:.4f} "
                    f"kl={base_kl_loss:.4f} pred={info['pred']} gold={info['gold']} "
                    f"type={info.get('question_type')} scores={info['scores']}"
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
        base.save_training_metrics(metrics, output_dir)
        base.save_training_plot(metrics, output_dir)
        if args.save_every_epoch:
            base.save_adapter(model, processor, output_dir / f"epoch_{epoch}")

        if args.early_stop_patience > 0:
            current_metric = acc if args.early_stop_metric == "acc" else avg_loss
            improved = (
                current_metric > best_metric + args.early_stop_min_delta
                if args.early_stop_metric == "acc"
                else current_metric < best_metric - args.early_stop_min_delta
            )
            if improved:
                best_metric = current_metric
                best_epoch = epoch
                epochs_without_improve = 0
                base.save_adapter(model, processor, best_dir)
                print(f"[EARLY] New best epoch={best_epoch} {args.early_stop_metric}={best_metric:.4f}")
            else:
                epochs_without_improve += 1
                print(
                    f"[EARLY] No improvement for {epochs_without_improve}/{args.early_stop_patience} epochs; "
                    f"best_epoch={best_epoch} best_{args.early_stop_metric}={best_metric:.4f}"
                )
                if epochs_without_improve >= args.early_stop_patience:
                    print(f"[EARLY] Stopping at epoch={epoch}")
                    break

    if args.early_stop_patience > 0 and best_dir.is_dir():
        base.copy_adapter(best_dir, output_dir)
        shutil.rmtree(best_dir)
        print(f"[DONE] Restored best epoch={best_epoch} {args.early_stop_metric}={best_metric:.4f}")
    else:
        base.save_adapter(model, processor, output_dir)

    metrics["final"] = {
        "saved_adapter": str(output_dir),
        "global_step": global_step,
        "best_epoch": best_epoch if args.early_stop_patience > 0 else None,
        "best_metric": best_metric if args.early_stop_patience > 0 and best_epoch else None,
    }
    base.save_training_metrics(metrics, output_dir)
    base.save_training_plot(metrics, output_dir)
    print(f"[DONE] Saved Yes/No Listwise LoRA RAG adapter to: {output_dir}")


if __name__ == "__main__":
    main()
