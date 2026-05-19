#!/usr/bin/env python3
"""Letter-logit inference for EgoCross enhanced SFT models."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from egocross_candidate_ranking import (  # noqa: E402
    CHOICES,
    build_letter_prompt,
    classify_question,
    get_industry_memory_for_sample,
    get_question_type_for_sample,
    get_visual_notes_for_sample,
    load_industry_memory_cache,
    load_question_type_cache,
    load_visual_notes_cache,
    select_frames_by_question_type,
)
from inference_tta_logprob import (  # noqa: E402
    load_id_filter,
    load_question_id_fallbacks,
    load_vl_model,
    normalize_sample,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A/B/C/D next-token logit ensemble inference.")
    parser.add_argument("model_dir", nargs="?", default=str(WORKSPACE_ROOT / "models/industry"))
    parser.add_argument("input_json", nargs="?", default=str(WORKSPACE_ROOT / "EgoCross_test/test.json"))
    parser.add_argument("output_json", nargs="?", default=str(WORKSPACE_ROOT / "predictions_letter_logits.json"))
    parser.add_argument("--workspace-root", default=str(WORKSPACE_ROOT))
    parser.add_argument("--max-samples", type=int, default=int(os.environ.get("MAX_SAMPLES", "0")))
    parser.add_argument("--id-list", default=os.environ.get("ID_LIST", ""))
    parser.add_argument("--dataset-filter", default=os.environ.get("DATASET_FILTER", ""))
    parser.add_argument("--global-frames", type=int, default=int(os.environ.get("LETTER_GLOBAL_FRAMES", "10")))
    parser.add_argument("--detail-frames", type=int, default=int(os.environ.get("LETTER_DETAIL_FRAMES", "16")))
    parser.add_argument("--temporal-frames", type=int, default=int(os.environ.get("LETTER_TEMPORAL_FRAMES", "24")))
    parser.add_argument("--prediction-frames", type=int, default=int(os.environ.get("LETTER_PREDICTION_FRAMES", "24")))
    parser.add_argument("--question-type-cache", default=os.environ.get("QUESTION_TYPE_CACHE", ""))
    parser.add_argument("--visual-notes-cache", default=os.environ.get("VN_NOTES_CACHE", ""))
    parser.add_argument("--industry-memory-cache", default=os.environ.get("INDUSTRY_MEMORY_CACHE", ""))
    parser.add_argument("--prompt-weights", default=os.environ.get("LETTER_PROMPT_WEIGHTS", "raw:0.5,type:0.2,enhanced:0.3"))
    parser.add_argument("--save-details", action="store_true", default=os.environ.get("LETTER_SAVE_DETAILS", "0") == "1")
    return parser.parse_args()


def resolve_model_dir(path: Path) -> Path:
    if (path / "config.json").is_file() or (path / "adapter_config.json").is_file():
        return path
    adapter_children = sorted(child for child in path.iterdir() if child.is_dir() and (child / "adapter_config.json").is_file())
    if len(adapter_children) == 1:
        print(f"[INFO] model_dir has no config; using child adapter dir: {adapter_children[0]}")
        return adapter_children[0]
    model_children = sorted(child for child in path.iterdir() if child.is_dir() and (child / "config.json").is_file())
    if len(model_children) == 1:
        print(f"[INFO] model_dir has no config; using child model dir: {model_children[0]}")
        return model_children[0]
    return path


def parse_weights(text: str) -> dict[str, float]:
    weights = {}
    for part in str(text or "").split(","):
        if not part.strip():
            continue
        name, _, value = part.partition(":")
        try:
            weights[name.strip().lower()] = float(value)
        except ValueError:
            continue
    total = sum(max(0.0, v) for v in weights.values())
    if total <= 0:
        return {"raw": 1.0}
    return {key: max(0.0, value) / total for key, value in weights.items()}


def open_images(paths: list[str]) -> list[Image.Image]:
    return [Image.open(path).convert("RGB") for path in paths]


def to_device(inputs: Any, device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}


def build_chat_prompt(processor: Any, prompt_text: str, images: list[Image.Image]) -> str:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def letter_token_ids(processor: Any) -> dict[str, list[int]]:
    tokenizer = processor.tokenizer
    ids = {}
    for letter in CHOICES:
        candidates = []
        for text in (letter, f" {letter}", f"{letter}.", f" {letter}."):
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if encoded:
                candidates.append(encoded[-1])
        ids[letter] = sorted(set(candidates))
    return ids


def score_letters_for_prompt(model: Any, processor: Any, prompt_text: str, images: list[Image.Image], token_ids: dict[str, list[int]]) -> dict[str, float]:
    prompt = build_chat_prompt(processor, prompt_text, images)
    inputs = processor(text=[prompt], images=images, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = to_device(inputs, device)
    with torch.inference_mode():
        outputs = model(**inputs)
    logits = outputs.logits[0, -1].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    scores = {}
    for letter in CHOICES:
        values = [float(log_probs[token_id].item()) for token_id in token_ids[letter]]
        scores[letter] = max(values) if values else -math.inf
    return scores


def fuse_prompt_scores(per_variant: dict[str, dict[str, float]], weights: dict[str, float]) -> dict[str, float]:
    fused = {letter: 0.0 for letter in CHOICES}
    used = 0.0
    for variant, weight in weights.items():
        scores = per_variant.get(variant)
        if not scores:
            continue
        used += weight
        for letter in CHOICES:
            fused[letter] += weight * scores[letter]
    if used <= 0:
        return next(iter(per_variant.values()))
    return {letter: value / used for letter, value in fused.items()}


def score_sample(model: Any, processor: Any, sample: dict[str, Any], args: argparse.Namespace, token_ids: dict[str, list[int]], weights: dict[str, float]) -> tuple[str, dict[str, Any]]:
    qtype = sample.get("question_type") or classify_question(sample["question"])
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
        per_variant = {}
        for variant in weights:
            prompt = build_letter_prompt(
                sample["question"],
                sample["options"],
                question_type=qtype,
                visual_notes=sample.get("visual_notes"),
                industry_memory=sample.get("industry_memory"),
                variant=variant,
            )
            per_variant[variant] = score_letters_for_prompt(model, processor, prompt, images, token_ids)
        fused = fuse_prompt_scores(per_variant, weights)
        answer = max(CHOICES, key=lambda letter: fused[letter])
        return answer, {
            "question_type": qtype,
            "question_type_source": sample.get("question_type_source", "regex"),
            "frame_count": len(frame_paths),
            "prompt_weights": weights,
            "variant_scores": per_variant,
            "scores": fused,
            "visual_notes": sample.get("visual_notes"),
            "industry_memory": sample.get("industry_memory"),
        }
    finally:
        for image in images:
            image.close()


def main() -> None:
    args = parse_args()
    model_dir = resolve_model_dir(Path(args.model_dir).expanduser().resolve())
    input_json = Path(args.input_json).expanduser().resolve()
    output_json = Path(args.output_json).expanduser().resolve()
    args.workspace_root = str(Path(args.workspace_root).expanduser().resolve())
    weights = parse_weights(args.prompt_weights)

    print(f"[INFO] model_dir: {model_dir}")
    print(f"[INFO] input_json: {input_json}")
    print(f"[INFO] output_json: {output_json}")
    print(f"[INFO] prompt_weights: {weights}")
    print(f"[INFO] question_type_cache: {args.question_type_cache or '(none)'}")
    print(f"[INFO] visual_notes_cache: {args.visual_notes_cache or '(none)'}")
    print(f"[INFO] industry_memory_cache: {args.industry_memory_cache or '(none)'}")

    with input_json.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]
    id_filter = load_id_filter(args.id_list)
    samples = [normalize_sample(raw, idx, str(input_json), args.workspace_root) for idx, raw in enumerate(raw_samples, start=1)]
    if args.dataset_filter:
        allowed = {item.strip() for item in args.dataset_filter.split(",") if item.strip()}
        samples = [sample for sample in samples if sample.get("dataset", "") in allowed]
        print(f"[INFO] Samples after dataset filter {sorted(allowed)}: {len(samples)}")
    if id_filter is not None:
        samples = [sample for sample in samples if sample["id"] in id_filter]
        print(f"[INFO] Samples after id filter: {len(samples)}")

    qtype_cache = load_question_type_cache(args.question_type_cache)
    if qtype_cache:
        matched = 0
        for sample in samples:
            qtype, source = get_question_type_for_sample(qtype_cache, sample)
            if qtype:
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

    memory_cache = load_industry_memory_cache(args.industry_memory_cache)
    if memory_cache:
        matched = 0
        for sample in samples:
            memory = get_industry_memory_for_sample(memory_cache, sample)
            if memory is not None:
                sample["industry_memory"] = memory
                matched += 1
        print(f"[INFO] attached industry memory for {matched}/{len(samples)} samples")

    fallbacks = load_question_id_fallbacks(args.workspace_root, output_json)
    for sample in samples:
        fallback = fallbacks.get(sample["id"])
        if fallback and not sample["question_id"]:
            sample["question_id"] = fallback

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    model, processor_dir = load_vl_model(str(model_dir))
    processor = AutoProcessor.from_pretrained(processor_dir, trust_remote_code=True)
    model.eval()
    token_ids = letter_token_ids(processor)
    print(f"[INFO] letter token ids: {token_ids}")

    results = []
    details = []
    for idx, sample in enumerate(samples, start=1):
        if not sample["image_paths"]:
            answer = ""
            detail = {"error": "No resolved image paths", "scores": {}}
        else:
            answer, detail = score_sample(model, processor, sample, args, token_ids, weights)
        row = {"id": sample["id"], "question_id": sample["question_id"], "dataset": sample["dataset"], "answer": answer}
        results.append(row)
        if args.save_details:
            details.append({**row, **detail})
        score_summary = {letter: round(detail.get("scores", {}).get(letter, float("nan")), 4) for letter in CHOICES}
        print(f"[LETTER] id={sample['id']} type={detail.get('question_type')} pred={answer} scores={score_summary}")
        if idx % 10 == 0 or idx == len(samples):
            save_json(output_json, results)
            if args.save_details:
                save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)
            print(f"[INFO] processed {idx}/{len(samples)}")

    save_json(output_json, results)
    if args.save_details:
        save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)
    print(f"[DONE] wrote {output_json}")


if __name__ == "__main__":
    main()
