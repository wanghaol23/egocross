#!/usr/bin/env python3
"""Train template-aware candidate ranking LoRA for EgoCross.

For each multiple-choice sample this trainer verbalizes A/B/C/D into full
candidate answers, scores avg logP(candidate | video, question, type), and
optimizes listwise CE plus a SimPO-style pairwise margin loss.
"""

from __future__ import annotations

import argparse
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
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from PIL import Image
from transformers import AutoProcessor

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
INFERENCE_DIR = WORKSPACE_ROOT / "inference"
sys.path.insert(0, str(WORKSPACE_ROOT))
sys.path.insert(0, str(INFERENCE_DIR))

from egocross_candidate_ranking import (  # noqa: E402
    CHOICES,
    build_candidate_prompt,
    candidate_responses,
    classify_question,
    extract_gold_answer,
    get_question_type_for_sample,
    get_industry_memory_for_sample,
    get_visual_notes_for_sample,
    load_industry_memory_cache,
    load_question_type_cache,
    load_visual_notes_cache,
    select_frames_by_question_type,
)
from inference_tta_logprob import _load_base_vl_model, normalize_sample  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EgoCross template-aware candidate ranking LoRA.")
    parser.add_argument("--base-model", default=str(WORKSPACE_ROOT / "models/Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--train-json", default=str(WORKSPACE_ROOT / "data/support/train.json"))
    parser.add_argument("--output-dir", default=str(WORKSPACE_ROOT / "output/candidate_ranking/shared"))
    parser.add_argument("--workspace-root", default=str(WORKSPACE_ROOT))
    parser.add_argument("--init-adapter", default=os.environ.get("CANDRANK_INIT_ADAPTER", ""))
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("CANDRANK_EPOCHS", "2")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("CANDRANK_LR", "5e-6")))
    parser.add_argument("--weight-decay", type=float, default=float(os.environ.get("CANDRANK_WEIGHT_DECAY", "0.01")))
    parser.add_argument("--grad-accum", type=int, default=int(os.environ.get("CANDRANK_GRAD_ACCUM", "2")))
    parser.add_argument("--lora-rank", type=int, default=int(os.environ.get("CANDRANK_LORA_RANK", "8")))
    parser.add_argument("--lora-alpha", type=int, default=int(os.environ.get("CANDRANK_LORA_ALPHA", "16")))
    parser.add_argument("--lora-dropout", type=float, default=float(os.environ.get("CANDRANK_LORA_DROPOUT", "0.05")))
    parser.add_argument("--lora-targets", default=os.environ.get("CANDRANK_LORA_TARGETS", "q_proj,k_proj,v_proj,o_proj"))
    parser.add_argument("--global-frames", type=int, default=int(os.environ.get("CANDRANK_GLOBAL_FRAMES", "10")))
    parser.add_argument("--detail-frames", type=int, default=int(os.environ.get("CANDRANK_DETAIL_FRAMES", "16")))
    parser.add_argument("--temporal-frames", type=int, default=int(os.environ.get("CANDRANK_TEMPORAL_FRAMES", "24")))
    parser.add_argument("--prediction-frames", type=int, default=int(os.environ.get("CANDRANK_PREDICTION_FRAMES", "24")))
    parser.add_argument("--visual-notes-cache", default=os.environ.get("VN_NOTES_CACHE", ""))
    parser.add_argument("--notes-dropout", type=float, default=float(os.environ.get("VN_NOTES_DROPOUT", "0.3")))
    parser.add_argument("--question-type-cache", default=os.environ.get("QUESTION_TYPE_CACHE", ""))
    parser.add_argument("--industry-memory-cache", default=os.environ.get("INDUSTRY_MEMORY_CACHE", ""))
    parser.add_argument("--response-mode", default=os.environ.get("CANDRANK_RESPONSE_MODE", "verbalized"))
    parser.add_argument("--listwise-weight", type=float, default=float(os.environ.get("CANDRANK_LISTWISE_WEIGHT", "1.0")))
    parser.add_argument("--pairwise-weight", type=float, default=float(os.environ.get("CANDRANK_PAIRWISE_WEIGHT", "0.5")))
    parser.add_argument("--pairwise-beta", type=float, default=float(os.environ.get("CANDRANK_PAIRWISE_BETA", "1.0")))
    parser.add_argument("--pairwise-margin", type=float, default=float(os.environ.get("CANDRANK_PAIRWISE_MARGIN", "0.2")))
    parser.add_argument("--shuffle-options", action="store_true", default=os.environ.get("CANDRANK_SHUFFLE_OPTIONS", "1") == "1")
    parser.add_argument("--no-shuffle-options", action="store_false", dest="shuffle_options")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("CANDRANK_SEED", "42")))
    parser.add_argument("--log-every", type=int, default=int(os.environ.get("CANDRANK_LOG_EVERY", "1")))
    parser.add_argument("--save-every-epoch", action="store_true", default=os.environ.get("CANDRANK_SAVE_EVERY_EPOCH", "0") == "1")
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
        if gold and sample["image_paths"]:
            sample["gold_answer"] = gold
            sample["question_type"] = classify_question(sample["question"])
            samples.append(sample)
    return samples


def open_images(paths: list[str]) -> list[Image.Image]:
    return [Image.open(path).convert("RGB") for path in paths]


def to_device(inputs: Any, device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}


def common_prefix_len(left: list[int], right: list[int]) -> int:
    limit = min(len(left), len(right))
    i = 0
    while i < limit and left[i] == right[i]:
        i += 1
    return i


def processor_call(processor: Any, text: str, images: list[Image.Image]) -> Any:
    return processor(text=[text], images=images, return_tensors="pt")


def avg_completion_logprob(model: Any, processor: Any, prompt: str, images: list[Image.Image], completion: str) -> torch.Tensor:
    full_completion = completion.strip()
    if not full_completion.startswith(" "):
        full_completion = " " + full_completion
    prompt_inputs = processor_call(processor, prompt, images)
    full_inputs = processor_call(processor, prompt + full_completion, images)
    prompt_ids = prompt_inputs["input_ids"][0].tolist()
    full_ids = full_inputs["input_ids"][0].tolist()
    start = common_prefix_len(prompt_ids, full_ids)
    if start >= len(full_ids):
        return torch.tensor(-math.inf, device=next(model.parameters()).device)
    if start == 0:
        raise ValueError("Prompt and completion tokenizations have no shared prefix.")

    device = next(model.parameters()).device
    full_inputs = to_device(full_inputs, device)
    keep_logits = len(full_ids) - start + 1
    try:
        outputs = model(**full_inputs, logits_to_keep=keep_logits)
        logits = outputs.logits[0]
        logits_offset = len(full_ids) - logits.shape[0]
    except TypeError:
        outputs = model(**full_inputs)
        logits = outputs.logits[0]
        logits_offset = 0

    pieces = []
    for pos in range(start, len(full_ids)):
        token_id = full_ids[pos]
        logit_index = pos - 1 - logits_offset
        log_probs = torch.log_softmax(logits[logit_index].float(), dim=-1)
        pieces.append(log_probs[token_id])
    return torch.stack(pieces).mean()


def build_chat_prompt(processor: Any, prompt_text: str, images: list[Image.Image]) -> str:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def compute_pairwise_loss(scores: torch.Tensor, gold_idx: int, beta: float, margin: float) -> torch.Tensor:
    flat = scores.squeeze(0)
    gold = flat[gold_idx]
    wrong_indices = [idx for idx in range(flat.numel()) if idx != gold_idx]
    wrong = flat[torch.tensor(wrong_indices, device=flat.device)]
    return -F.logsigmoid(beta * (gold - wrong - margin)).mean()


def compute_group_loss(model: Any, processor: Any, sample: dict[str, Any], args: argparse.Namespace) -> tuple[torch.Tensor, dict[str, Any]]:
    qtype = sample["question_type"]
    frame_paths = select_frames_by_question_type(
        sample["image_paths"],
        qtype,
        global_frames=args.global_frames,
        detail_frames=args.detail_frames,
        temporal_frames=args.temporal_frames,
        prediction_frames=args.prediction_frames,
    )
    images = open_images(frame_paths)
    try:
        candidates = candidate_responses(sample["question"], sample["options"], qtype, args.response_mode)
        order = list(CHOICES)
        if args.shuffle_options:
            random.shuffle(order)
        gold_idx = order.index(sample["gold_answer"])
        visual_notes = sample.get("visual_notes")
        notes_used = visual_notes is not None and random.random() >= args.notes_dropout
        prompt_text = build_candidate_prompt(
            sample["question"],
            sample["options"],
            qtype,
            visual_notes=visual_notes if notes_used else None,
            industry_memory=sample.get("industry_memory"),
            response_mode=args.response_mode,
        )
        prompt = build_chat_prompt(processor, prompt_text, images)
        score_values = [avg_completion_logprob(model, processor, prompt, images, candidates[letter]) for letter in order]
        score_tensor = torch.stack(score_values).unsqueeze(0)
        target = torch.tensor([gold_idx], device=score_tensor.device)
        listwise = F.cross_entropy(score_tensor, target)
        pairwise = compute_pairwise_loss(score_tensor, gold_idx, args.pairwise_beta, args.pairwise_margin)
        loss = args.listwise_weight * listwise + args.pairwise_weight * pairwise
        pred = order[int(score_tensor.detach().argmax(dim=-1).item())]
        debug_scores = {letter: float(score_values[idx].detach().cpu().item()) for idx, letter in enumerate(order)}
        return loss, {
            "pred": pred,
            "gold": sample["gold_answer"],
            "question_type": qtype,
            "question_type_source": sample.get("question_type_source", "regex"),
            "listwise_loss": float(listwise.detach().cpu().item()),
            "pairwise_loss": float(pairwise.detach().cpu().item()),
            "scores": debug_scores,
            "option_order": "".join(order),
            "frame_count": len(frame_paths),
            "notes_used": notes_used,
            "industry_memory_used": sample.get("industry_memory") is not None,
            "response_mode": args.response_mode,
        }
    finally:
        for image in images:
            image.close()


def save_adapter(model: Any, processor: Any, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.base_model = str(Path(args.base_model).expanduser().resolve())
    if args.init_adapter:
        args.init_adapter = str(Path(args.init_adapter).expanduser().resolve())
    output_dir = Path(args.output_dir).expanduser().resolve()
    train_json = Path(args.train_json).expanduser().resolve()
    args.workspace_root = str(Path(args.workspace_root).expanduser().resolve())

    print(f"[INFO] base_model: {args.base_model}")
    print(f"[INFO] train_json: {train_json}")
    print(f"[INFO] output_dir: {output_dir}")
    print(f"[INFO] init_adapter: {args.init_adapter or '(none)'}")
    print(f"[INFO] frames global/detail/temporal/prediction: {args.global_frames}/{args.detail_frames}/{args.temporal_frames}/{args.prediction_frames}")
    print(f"[INFO] visual_notes_cache: {args.visual_notes_cache or '(none)'}")
    print(f"[INFO] notes_dropout: {args.notes_dropout}")
    print(f"[INFO] question_type_cache: {args.question_type_cache or '(none)'}")
    print(f"[INFO] industry_memory_cache: {args.industry_memory_cache or '(none)'}")
    print(f"[INFO] response_mode: {args.response_mode}")
    print(f"[INFO] epochs/lr/grad_accum: {args.epochs}/{args.lr}/{args.grad_accum}")
    print(f"[INFO] lora r/alpha/dropout/targets: {args.lora_rank}/{args.lora_alpha}/{args.lora_dropout}/{args.lora_targets}")
    print(f"[INFO] loss weights listwise/pairwise beta margin: {args.listwise_weight}/{args.pairwise_weight} {args.pairwise_beta} {args.pairwise_margin}")

    samples = load_training_samples(train_json, args.workspace_root)
    if not samples:
        raise RuntimeError(f"No valid training samples found in {train_json}")
    question_type_cache = load_question_type_cache(args.question_type_cache)
    if question_type_cache:
        matched = 0
        for sample in samples:
            qtype, source = get_question_type_for_sample(question_type_cache, sample)
            if qtype is not None:
                sample["question_type"] = qtype
                sample["question_type_source"] = source
                matched += 1
        print(f"[INFO] attached cached question types for {matched}/{len(samples)} samples")
    notes_cache = load_visual_notes_cache(args.visual_notes_cache)
    if notes_cache:
        matched = 0
        for sample in samples:
            notes = get_visual_notes_for_sample(notes_cache, sample)
            if notes is not None:
                sample["visual_notes"] = notes
                matched += 1
        print(f"[INFO] attached visual notes for {matched}/{len(samples)} samples")
    industry_memory_cache = load_industry_memory_cache(args.industry_memory_cache)
    if industry_memory_cache:
        matched = 0
        for sample in samples:
            memory = get_industry_memory_for_sample(industry_memory_cache, sample)
            if memory is not None:
                sample["industry_memory"] = memory
                matched += 1
        print(f"[INFO] attached industry memory for {matched}/{len(samples)} samples")
    print(f"[INFO] loaded {len(samples)} samples")

    torch.backends.cuda.matmul.allow_tf32 = True
    model = _load_base_vl_model(args.base_model)
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)

    if args.init_adapter:
        print(f"[INFO] loading trainable init adapter from {args.init_adapter}")
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[item.strip() for item in args.lora_targets.split(",") if item.strip()],
        )
        model = get_peft_model(model, lora_config)

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        random.shuffle(samples)
        epoch_loss = 0.0
        epoch_correct = 0
        for sample_idx, sample in enumerate(samples, start=1):
            loss, info = compute_group_loss(model, processor, sample, args)
            (loss / args.grad_accum).backward()
            epoch_loss += float(loss.detach().cpu().item())
            epoch_correct += int(info["pred"] == info["gold"])
            if sample_idx % args.grad_accum == 0 or sample_idx == len(samples):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if sample_idx % args.log_every == 0:
                print(
                    f"[TRAIN] epoch={epoch} sample={sample_idx}/{len(samples)} "
                    f"loss={float(loss.detach().cpu().item()):.4f} "
                    f"listwise={info['listwise_loss']:.4f} pairwise={info['pairwise_loss']:.4f} "
                    f"type={info['question_type']}:{info['question_type_source']} frames={info['frame_count']} "
                    f"mode={info['response_mode']} notes={int(info['notes_used'])} industry_mem={int(info['industry_memory_used'])} "
                    f"pred={info['pred']} gold={info['gold']} scores={info['scores']}"
                )
        avg_loss = epoch_loss / len(samples)
        acc = epoch_correct / len(samples)
        print(f"[EPOCH] epoch={epoch} avg_loss={avg_loss:.4f} train_acc={epoch_correct}/{len(samples)}={acc:.4f}")
        if args.save_every_epoch:
            save_adapter(model, processor, output_dir / f"epoch_{epoch}")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    save_adapter(model, processor, output_dir)
    print(f"[DONE] saved candidate ranking LoRA adapter to: {output_dir}")


if __name__ == "__main__":
    main()
