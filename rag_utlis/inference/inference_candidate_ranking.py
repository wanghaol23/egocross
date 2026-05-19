#!/usr/bin/env python3
"""Template-aware candidate ranking inference for EgoCross."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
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
    build_candidate_prompt,
    candidate_responses,
    classify_question,
    extract_gold_answer,
    get_question_type_for_sample,
    get_industry_memory_for_sample,
    get_visual_notes_for_sample,
    industry_expected_count,
    load_industry_memory_cache,
    load_question_type_cache,
    load_visual_notes_cache,
    normalize_options,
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
    parser = argparse.ArgumentParser(description="Run EgoCross candidate-answer average-logprob ranking.")
    parser.add_argument("models_dir", nargs="?", default=str(WORKSPACE_ROOT / "output/candidate_ranking/shared"))
    parser.add_argument("input_json", nargs="?", default=str(WORKSPACE_ROOT / "EgoCross_test/test.json"))
    parser.add_argument("output_json", nargs="?", default=str(WORKSPACE_ROOT / "predictions_candidate_ranking.json"))
    parser.add_argument("--workspace-root", default=str(WORKSPACE_ROOT))
    parser.add_argument("--max-samples", type=int, default=int(os.environ.get("MAX_SAMPLES", "0")))
    parser.add_argument("--id-list", default=os.environ.get("ID_LIST", ""))
    parser.add_argument("--global-frames", type=int, default=int(os.environ.get("CANDRANK_GLOBAL_FRAMES", "10")))
    parser.add_argument("--detail-frames", type=int, default=int(os.environ.get("CANDRANK_DETAIL_FRAMES", "16")))
    parser.add_argument("--temporal-frames", type=int, default=int(os.environ.get("CANDRANK_TEMPORAL_FRAMES", "24")))
    parser.add_argument("--prediction-frames", type=int, default=int(os.environ.get("CANDRANK_PREDICTION_FRAMES", "24")))
    parser.add_argument("--visual-notes-cache", default=os.environ.get("VN_NOTES_CACHE", ""))
    parser.add_argument("--notes-weight", type=float, default=float(os.environ.get("VN_NOTES_WEIGHT", "0.7")))
    parser.add_argument("--question-type-cache", default=os.environ.get("QUESTION_TYPE_CACHE", ""))
    parser.add_argument("--industry-memory-cache", default=os.environ.get("INDUSTRY_MEMORY_CACHE", ""))
    parser.add_argument("--industry-count-prior-weight", type=float, default=float(os.environ.get("INDUSTRY_COUNT_PRIOR_WEIGHT", "0.0")))
    parser.add_argument("--response-mode", default=os.environ.get("CANDRANK_RESPONSE_MODE", "verbalized"))
    parser.add_argument("--save-details", action="store_true", default=os.environ.get("CANDRANK_SAVE_DETAILS", "0") == "1")
    return parser.parse_args()


def dataset_to_domain(dataset_name: str) -> str:
    mapping = {
        "EgoPet": "animal",
        "ENIGMA": "industry",
        "ExtrameSportFPV": "xsports",
        "CholecTrack20": "surgery",
        "EgoSurgery": "surgery",
        "animal": "animal",
        "industry": "industry",
        "xsports": "xsports",
        "surgery": "surgery",
    }
    return mapping.get(dataset_name, "industry")


def build_domain_model_dirs(models_base: Path) -> dict[str, Path] | None:
    domain_dirs = {domain: models_base / domain for domain in ("animal", "industry", "surgery", "xsports")}
    if not any(path.is_dir() for path in domain_dirs.values()):
        return None
    missing = [f"{domain}={path}" for domain, path in domain_dirs.items() if not path.is_dir()]
    if missing:
        raise FileNotFoundError("Missing domain model directories: " + ", ".join(missing))
    return domain_dirs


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


def build_chat_prompt(processor: Any, prompt_text: str, images: list[Image.Image]) -> str:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def avg_completion_logprob(model: Any, processor: Any, prompt: str, images: list[Image.Image], completion: str) -> float:
    full_completion = completion.strip()
    if not full_completion.startswith(" "):
        full_completion = " " + full_completion
    prompt_inputs = processor_call(processor, prompt, images)
    full_inputs = processor_call(processor, prompt + full_completion, images)
    prompt_ids = prompt_inputs["input_ids"][0].tolist()
    full_ids = full_inputs["input_ids"][0].tolist()
    start = common_prefix_len(prompt_ids, full_ids)
    if start >= len(full_ids):
        return -math.inf
    if start == 0:
        raise ValueError("Prompt and completion tokenizations have no shared prefix.")

    device = next(model.parameters()).device
    full_inputs = to_device(full_inputs, device)
    with torch.inference_mode():
        keep_logits = len(full_ids) - start + 1
        try:
            outputs = model(**full_inputs, logits_to_keep=keep_logits)
            logits = outputs.logits[0]
            logits_offset = len(full_ids) - logits.shape[0]
        except TypeError:
            outputs = model(**full_inputs)
            logits = outputs.logits[0]
            logits_offset = 0
    total = 0.0
    count = 0
    for pos in range(start, len(full_ids)):
        token_id = full_ids[pos]
        logit_index = pos - 1 - logits_offset
        log_probs = torch.log_softmax(logits[logit_index].float(), dim=-1)
        total += float(log_probs[token_id].item())
        count += 1
    return total / max(count, 1)


def score_candidates_for_prompt(
    model: Any,
    processor: Any,
    prompt_text: str,
    images: list[Image.Image],
    candidates: dict[str, str],
) -> tuple[dict[str, float], dict[str, str]]:
    prompt = build_chat_prompt(processor, prompt_text, images)
    scores = {}
    errors = {}
    for letter in CHOICES:
        try:
            scores[letter] = avg_completion_logprob(model, processor, prompt, images, candidates[letter])
            errors[letter] = ""
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            scores[letter] = -math.inf
            errors[letter] = "OOM"
        except Exception as exc:  # noqa: BLE001
            scores[letter] = -math.inf
            errors[letter] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return scores, errors


def fuse_scores(with_notes: dict[str, float], without_notes: dict[str, float], notes_weight: float) -> dict[str, float]:
    if not with_notes:
        return without_notes
    if not without_notes:
        return with_notes
    w = max(0.0, min(1.0, float(notes_weight)))
    return {letter: w * with_notes[letter] + (1.0 - w) * without_notes[letter] for letter in CHOICES}


def option_number(value: str) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def apply_industry_count_prior(scores: dict[str, float], sample: dict[str, Any], qtype: str, weight: float) -> tuple[dict[str, float], dict[str, Any]]:
    if weight <= 0 or qtype != "counting" or not sample.get("industry_memory"):
        return scores, {}
    expected = industry_expected_count(sample.get("industry_memory"))
    if expected is None:
        return scores, {}
    options = normalize_options(sample["options"])
    adjusted = dict(scores)
    penalties = {}
    for letter in CHOICES:
        value = option_number(options[letter])
        if value is None:
            continue
        penalty = float(weight) * abs(value - expected)
        adjusted[letter] = adjusted[letter] - penalty
        penalties[letter] = -penalty
    return adjusted, {"expected_count": expected, "weight": weight, "score_deltas": penalties}


def score_sample(model: Any, processor: Any, sample: dict[str, Any], args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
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
        candidates = candidate_responses(sample["question"], sample["options"], qtype, args.response_mode)
        prompt_without_notes = build_candidate_prompt(
            sample["question"],
            sample["options"],
            qtype,
            industry_memory=sample.get("industry_memory"),
            response_mode=args.response_mode,
        )
        scores_without_notes, errors_without_notes = score_candidates_for_prompt(
            model, processor, prompt_without_notes, images, candidates
        )
        visual_notes = sample.get("visual_notes")
        if visual_notes is not None:
            prompt_with_notes = build_candidate_prompt(
                sample["question"],
                sample["options"],
                qtype,
                visual_notes=visual_notes,
                industry_memory=sample.get("industry_memory"),
                response_mode=args.response_mode,
            )
            scores_with_notes, errors_with_notes = score_candidates_for_prompt(
                model, processor, prompt_with_notes, images, candidates
            )
            scores = fuse_scores(scores_with_notes, scores_without_notes, args.notes_weight)
        else:
            scores_with_notes = {}
            errors_with_notes = {}
            scores = scores_without_notes
        scores_before_prior = dict(scores)
        scores, industry_count_prior = apply_industry_count_prior(scores, sample, qtype, args.industry_count_prior_weight)
        answer = max(CHOICES, key=lambda letter: scores[letter])
        return answer, {
            "question_type": qtype,
            "question_type_source": sample.get("question_type_source", "regex"),
            "frame_count": len(frame_paths),
            "scores": scores,
            "scores_before_industry_prior": scores_before_prior,
            "scores_with_notes": scores_with_notes,
            "scores_without_notes": scores_without_notes,
            "candidates": candidates,
            "errors_with_notes": errors_with_notes,
            "errors_without_notes": errors_without_notes,
            "notes_weight": args.notes_weight,
            "response_mode": args.response_mode,
            "visual_notes": visual_notes,
            "industry_memory": sample.get("industry_memory"),
            "industry_count_prior": industry_count_prior,
        }
    finally:
        for image in images:
            image.close()


def normalize_sample_with_gold(raw: dict[str, Any], idx: int, input_json_path: str, workspace_root: str) -> dict[str, Any]:
    sample = normalize_sample(raw, idx, input_json_path, workspace_root)
    sample["gold_answer"] = extract_gold_answer(raw)
    return sample


def main() -> None:
    args = parse_args()
    model_dir = Path(args.models_dir).expanduser().resolve()
    input_json = Path(args.input_json).expanduser().resolve()
    output_json = Path(args.output_json).expanduser().resolve()
    args.workspace_root = str(Path(args.workspace_root).expanduser().resolve())
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    if not input_json.is_file():
        raise FileNotFoundError(f"Input JSON not found: {input_json}")

    domain_model_dirs = build_domain_model_dirs(model_dir)
    print(f"[INFO] models_dir: {model_dir}")
    print(f"[INFO] input_json: {input_json}")
    print(f"[INFO] output_json: {output_json}")
    print(f"[INFO] domain routing: {'on' if domain_model_dirs else 'off'}")
    print(f"[INFO] frames global/detail/temporal/prediction: {args.global_frames}/{args.detail_frames}/{args.temporal_frames}/{args.prediction_frames}")
    print(f"[INFO] visual_notes_cache: {args.visual_notes_cache or '(none)'}")
    print(f"[INFO] notes_weight: {args.notes_weight}")
    print(f"[INFO] question_type_cache: {args.question_type_cache or '(none)'}")
    print(f"[INFO] industry_memory_cache: {args.industry_memory_cache or '(none)'}")
    print(f"[INFO] industry_count_prior_weight: {args.industry_count_prior_weight}")
    print(f"[INFO] response_mode: {args.response_mode}")

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    with input_json.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]

    id_filter = load_id_filter(args.id_list)
    samples = [normalize_sample_with_gold(raw, idx, str(input_json), args.workspace_root) for idx, raw in enumerate(raw_samples, start=1)]
    if id_filter is not None:
        samples = [sample for sample in samples if sample["id"] in id_filter]
        print(f"[INFO] Samples after id filter: {len(samples)}")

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

    question_id_fallbacks = load_question_id_fallbacks(args.workspace_root, output_json)
    for sample in samples:
        fallback = question_id_fallbacks.get(sample["id"])
        if fallback and not sample["question_id"]:
            sample["question_id"] = fallback

    active_domain = ""
    model = None
    processor = None
    results = []
    details = []
    correct = 0
    labeled = 0

    for idx, sample in enumerate(samples, start=1):
        domain = dataset_to_domain(str(sample["dataset"])) if domain_model_dirs else "single"
        selected_model_dir = domain_model_dirs[domain] if domain_model_dirs else model_dir
        if domain != active_domain:
            if model is not None:
                del model
                del processor
                torch.cuda.empty_cache()
            print(f"[INFO] Loading domain={domain} model from {selected_model_dir}")
            model, processor_dir = load_vl_model(str(selected_model_dir))
            processor = AutoProcessor.from_pretrained(processor_dir, trust_remote_code=True)
            model.eval()
            active_domain = domain

        if not sample["image_paths"]:
            answer = ""
            detail = {
                "question_type": sample.get("question_type") or classify_question(sample["question"]),
                "question_type_source": sample.get("question_type_source", "regex"),
                "frame_count": 0,
                "scores": {},
                "error": "No resolved image paths",
            }
        else:
            answer, detail = score_sample(model, processor, sample, args)

        row = {"id": sample["id"], "question_id": sample["question_id"], "dataset": sample["dataset"], "answer": answer}
        results.append(row)
        gold = sample.get("gold_answer", "")
        if gold:
            labeled += 1
            correct += int(answer == gold)
        if args.save_details:
            details.append({**row, "domain": domain, "model_dir": str(selected_model_dir), "gold_answer": gold, **detail})
        score_summary = {letter: round(detail.get("scores", {}).get(letter, float("nan")), 4) for letter in CHOICES}
        if gold:
            print(
                f"[CANDRANK] id={sample['id']} domain={domain} "
                f"type={detail.get('question_type')}:{detail.get('question_type_source')} "
                f"pred={answer} gold={gold} scores={score_summary}"
            )
        else:
            print(
                f"[CANDRANK] id={sample['id']} domain={domain} "
                f"type={detail.get('question_type')}:{detail.get('question_type_source')} "
                f"pred={answer} scores={score_summary}"
            )

        if idx % 10 == 0 or idx == len(samples):
            save_json(output_json, results)
            if args.save_details:
                save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)
            if labeled:
                print(f"[INFO] processed {idx}/{len(samples)} support_acc={correct}/{labeled}={correct / labeled:.4f}")
            else:
                print(f"[INFO] processed {idx}/{len(samples)}")

    save_json(output_json, results)
    if args.save_details:
        save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)
    if labeled:
        print(f"[DONE] wrote {output_json}; support_acc={correct}/{labeled}={correct / labeled:.4f}")
    else:
        print(f"[DONE] wrote {output_json}")


if __name__ == "__main__":
    main()
