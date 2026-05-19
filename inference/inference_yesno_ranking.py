#!/usr/bin/env python3
"""Option-conditioned Yes/No ranking inference for EgoCross.

This script scores each answer option independently:

    score(option) = logP(Yes | video, question, option) - logP(No | video, question, option)

It optionally subtracts a text-only prior:

    final_score = video_score - alpha * text_only_score

No model training is performed here. By default this routes test samples to
the four merged Yes/No listwise expert models and writes submission-format JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor

from inference_tta_logprob import (
    CHOICES,
    load_id_filter,
    load_question_id_fallbacks,
    load_vl_model,
    normalize_options,
    normalize_sample,
    option_body,
    sample_uniform,
    save_json,
)


DEFAULT_YES_CANDIDATES = "Yes, Yes"
DEFAULT_NO_CANDIDATES = "No, No"
DETAIL_DOMAINS = {"industry", "surgery", "xsports"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EgoCross option-conditioned Yes/No ranking inference.")
    parser.add_argument("models_dir", nargs="?", default="/share/home/group5/workspace_egocross/output/yesno_listwise_experts")
    parser.add_argument("input_json", nargs="?", default="/share/home/group5/workspace_egocross/EgoCross_test/test.json")
    parser.add_argument("output_json", nargs="?", default="/share/home/group5/workspace_egocross/predictions_yesno_listwise_experts.json")
    parser.add_argument("--workspace-root", default="/share/home/group5/workspace_egocross")
    parser.add_argument("--max-samples", type=int, default=int(os.environ.get("MAX_SAMPLES", "0")))
    parser.add_argument("--id-list", default=os.environ.get("ID_LIST", ""), help="Optional JSON file containing ids or {'hard_ids': [...]}.")
    parser.add_argument("--max-frames", type=int, default=int(os.environ.get("YESNO_MAX_FRAMES", "8")))
    parser.add_argument("--detail-max-frames", type=int, default=int(os.environ.get("YESNO_DETAIL_MAX_FRAMES", "16")))
    parser.add_argument("--alpha", type=float, default=float(os.environ.get("YESNO_ALPHA", "0.5")))
    parser.add_argument("--no-text-prior", action="store_true", default=os.environ.get("YESNO_TEXT_PRIOR", "1") == "0")
    parser.add_argument("--yes-candidates", default=os.environ.get("YESNO_YES_CANDIDATES", DEFAULT_YES_CANDIDATES))
    parser.add_argument("--no-candidates", default=os.environ.get("YESNO_NO_CANDIDATES", DEFAULT_NO_CANDIDATES))
    parser.add_argument(
        "--score-mode",
        choices=("next-token", "completion"),
        default=os.environ.get("YESNO_SCORE_MODE", "next-token"),
        help="Use the same next-token Yes/No scorer as training by default.",
    )
    parser.add_argument(
        "--save-details",
        action="store_true",
        default=os.environ.get("YESNO_SAVE_DETAILS", "0") == "1",
        help="Write a .details.json sidecar with per-option scores.",
    )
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
    domain_dirs = {
        "animal": models_base / "animal",
        "industry": models_base / "industry",
        "surgery": models_base / "surgery",
        "xsports": models_base / "xsports",
    }
    if not any(path.is_dir() for path in domain_dirs.values()):
        return None
    missing = [f"{domain}={path}" for domain, path in domain_dirs.items() if not path.is_dir()]
    if missing:
        raise FileNotFoundError("Missing domain model directories: " + ", ".join(missing))
    return domain_dirs


def domain_max_frames(domain: str, args: argparse.Namespace) -> int:
    return args.detail_max_frames if domain in DETAIL_DOMAINS else args.max_frames


def parse_candidates(raw: str) -> list[str]:
    candidates = []
    seen = set()
    for item in raw.split(","):
        text = item
        if text == "":
            continue
        if text not in seen:
            seen.add(text)
            candidates.append(text)
    return candidates


def extract_gold_answer(raw: dict[str, Any]) -> str:
    messages = raw.get("messages", [])
    if len(messages) < 2:
        return ""
    answer = str(messages[1].get("content", "")).strip().upper()
    match = re.search(r"\b([ABCD])\b", answer)
    if match:
        return match.group(1)
    return answer[:1] if answer[:1] in CHOICES else ""


def normalize_sample_with_gold(raw: dict[str, Any], idx: int, input_json_path: str, workspace_root: str) -> dict[str, Any]:
    sample = normalize_sample(raw, idx, input_json_path, workspace_root)
    sample["gold_answer"] = extract_gold_answer(raw)
    return sample


def build_yesno_question(question: str, option_text: str) -> str:
    return (
        "You are given an egocentric video represented by chronologically ordered frames and a question.\n"
        "Decide whether the candidate answer correctly answers the question according to the video.\n\n"
        f"Question:\n{question}\n\n"
        f"Candidate answer:\n{option_text}\n\n"
        "Is the candidate answer correct according to the video?\n"
        "Answer only Yes or No.\n"
        "Answer:"
    )


def build_text_only_question(question: str, option_text: str) -> str:
    return (
        "You are given a question and a candidate answer.\n"
        "Estimate whether the candidate answer is likely to answer the question using text only.\n\n"
        f"Question:\n{question}\n\n"
        f"Candidate answer:\n{option_text}\n\n"
        "Is the candidate answer correct?\n"
        "Answer only Yes or No.\n"
        "Answer:"
    )


def build_chat_prompt(processor: Any, prompt_text: str, images: list[Image.Image]) -> str:
    content: list[dict[str, Any]] = []
    for image in images:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def to_device(inputs: Any, device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}


def common_prefix_len(left: list[int], right: list[int]) -> int:
    limit = min(len(left), len(right))
    i = 0
    while i < limit and left[i] == right[i]:
        i += 1
    return i


def logsumexp(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return -math.inf
    max_value = max(finite)
    return max_value + math.log(sum(math.exp(value - max_value) for value in finite))


def processor_call(processor: Any, text: str, images: list[Image.Image] | None) -> Any:
    if images:
        return processor(text=[text], images=images, return_tensors="pt")
    return processor(text=[text], return_tensors="pt")


def completion_logprob(
    model: Any,
    processor: Any,
    prompt: str,
    images: list[Image.Image] | None,
    completion: str,
) -> float:
    """Return logP(completion | prompt), scoring all completion tokens."""
    prompt_inputs = processor_call(processor, prompt, images)
    full_inputs = processor_call(processor, prompt + completion, images)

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
        outputs = model(**full_inputs)

    logits = outputs.logits[0].float()
    total = 0.0
    for pos in range(start, len(full_ids)):
        token_id = full_ids[pos]
        log_probs = torch.log_softmax(logits[pos - 1], dim=-1)
        total += float(log_probs[token_id].item())
    return total


def yesno_score_from_prompt(
    model: Any,
    processor: Any,
    prompt: str,
    images: list[Image.Image] | None,
    yes_candidates: list[str],
    no_candidates: list[str],
) -> dict[str, Any]:
    yes_logprobs = [completion_logprob(model, processor, prompt, images, cand) for cand in yes_candidates]
    no_logprobs = [completion_logprob(model, processor, prompt, images, cand) for cand in no_candidates]
    yes_score = logsumexp(yes_logprobs)
    no_score = logsumexp(no_logprobs)
    return {
        "score": yes_score - no_score,
        "yes_logprob": yes_score,
        "no_logprob": no_score,
        "yes_candidates": dict(zip(yes_candidates, yes_logprobs)),
        "no_candidates": dict(zip(no_candidates, no_logprobs)),
    }


def candidate_token_ids(processor: Any, candidates: list[str]) -> list[int]:
    token_ids: list[int] = []
    for candidate in candidates:
        encoded = processor.tokenizer.encode(candidate, add_special_tokens=False)
        if encoded:
            token_ids.append(encoded[0])
    if not token_ids:
        raise ValueError(f"No token ids found for candidates: {candidates}")
    return sorted(set(token_ids))


def yesno_next_token_score_from_prompt(
    model: Any,
    processor: Any,
    prompt: str,
    images: list[Image.Image] | None,
    yes_token_ids: list[int],
    no_token_ids: list[int],
) -> dict[str, Any]:
    inputs = processor_call(processor, prompt, images)
    device = next(model.parameters()).device
    inputs = to_device(inputs, device)
    with torch.inference_mode():
        outputs = model(**inputs)
    logits = outputs.logits[0, -1].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    yes_ids = torch.tensor(yes_token_ids, device=log_probs.device)
    no_ids = torch.tensor(no_token_ids, device=log_probs.device)
    yes_score = float(torch.logsumexp(log_probs.index_select(0, yes_ids), dim=0).item())
    no_score = float(torch.logsumexp(log_probs.index_select(0, no_ids), dim=0).item())
    return {
        "score": yes_score - no_score,
        "yes_logprob": yes_score,
        "no_logprob": no_score,
        "yes_token_ids": yes_token_ids,
        "no_token_ids": no_token_ids,
    }


def open_images(frame_paths: list[str]) -> list[Image.Image]:
    return [Image.open(path).convert("RGB") for path in frame_paths]


def score_option_with_video(
    model: Any,
    processor: Any,
    frame_paths: list[str],
    question: str,
    option_text: str,
    max_frames: int,
    yes_candidates: list[str],
    no_candidates: list[str],
    score_mode: str,
    yes_token_ids: list[int],
    no_token_ids: list[int],
) -> tuple[dict[str, Any], str]:
    trial_counts = []
    n = min(max_frames, len(frame_paths))
    while n >= 1:
        trial_counts.append(n)
        next_n = n // 2
        if next_n == n:
            break
        n = next_n

    last_error = ""
    for n_try in trial_counts:
        images: list[Image.Image] = []
        try:
            chosen_paths = sample_uniform(frame_paths, n_try)
            images = open_images(chosen_paths)
            prompt = build_chat_prompt(processor, build_yesno_question(question, option_text), images)
            if score_mode == "next-token":
                result = yesno_next_token_score_from_prompt(model, processor, prompt, images, yes_token_ids, no_token_ids)
            else:
                result = yesno_score_from_prompt(model, processor, prompt, images, yes_candidates, no_candidates)
            result["frame_count"] = len(chosen_paths)
            return result, ""
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            last_error = f"OOM at {n_try} frames"
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            break
        finally:
            for image in images:
                image.close()
    return {"score": -math.inf, "yes_logprob": -math.inf, "no_logprob": -math.inf, "frame_count": 0}, last_error


def score_option_text_only(
    model: Any,
    processor: Any,
    question: str,
    option_text: str,
    yes_candidates: list[str],
    no_candidates: list[str],
    score_mode: str,
    yes_token_ids: list[int],
    no_token_ids: list[int],
) -> tuple[dict[str, Any], str]:
    try:
        prompt = build_chat_prompt(processor, build_text_only_question(question, option_text), [])
        if score_mode == "next-token":
            result = yesno_next_token_score_from_prompt(model, processor, prompt, None, yes_token_ids, no_token_ids)
        else:
            result = yesno_score_from_prompt(model, processor, prompt, None, yes_candidates, no_candidates)
        return result, ""
    except Exception as exc:  # noqa: BLE001
        return {"score": 0.0, "yes_logprob": 0.0, "no_logprob": 0.0}, f"{type(exc).__name__}: {str(exc)[:200]}"


def get_option_texts(options: list[str]) -> dict[str, str]:
    normalized = normalize_options(options)
    return {letter: option_body(f"{letter}: {normalized[letter]}") for letter in CHOICES}


def score_sample(
    model: Any,
    processor: Any,
    sample: dict[str, Any],
    args: argparse.Namespace,
    yes_candidates: list[str],
    no_candidates: list[str],
    yes_token_ids: list[int],
    no_token_ids: list[int],
    max_frames: int,
) -> tuple[str, dict[str, Any]]:
    option_texts = get_option_texts(sample["options"])
    per_option: dict[str, Any] = {}
    final_scores: dict[str, float] = {}

    for letter in CHOICES:
        option_text = option_texts[letter]
        video_result, video_error = score_option_with_video(
            model=model,
            processor=processor,
            frame_paths=sample["image_paths"],
            question=sample["question"],
            option_text=option_text,
            max_frames=max_frames,
            yes_candidates=yes_candidates,
            no_candidates=no_candidates,
            score_mode=args.score_mode,
            yes_token_ids=yes_token_ids,
            no_token_ids=no_token_ids,
        )
        if args.no_text_prior:
            text_result = {"score": 0.0, "yes_logprob": 0.0, "no_logprob": 0.0}
            text_error = ""
        else:
            text_result, text_error = score_option_text_only(
                model=model,
                processor=processor,
                question=sample["question"],
                option_text=option_text,
                yes_candidates=yes_candidates,
                no_candidates=no_candidates,
                score_mode=args.score_mode,
                yes_token_ids=yes_token_ids,
                no_token_ids=no_token_ids,
            )

        final_score = float(video_result["score"]) - float(args.alpha) * float(text_result["score"])
        final_scores[letter] = final_score
        per_option[letter] = {
            "option_text": option_text,
            "video_score": float(video_result["score"]),
            "text_only_score": float(text_result["score"]),
            "final_score": final_score,
            "video_yes_logprob": float(video_result["yes_logprob"]),
            "video_no_logprob": float(video_result["no_logprob"]),
            "text_yes_logprob": float(text_result["yes_logprob"]),
            "text_no_logprob": float(text_result["no_logprob"]),
            "frame_count": int(video_result.get("frame_count", 0)),
            "video_error": video_error,
            "text_error": text_error,
        }

    answer = max(CHOICES, key=lambda letter: final_scores[letter])
    return answer, {"scores": final_scores, "options": per_option}


def main() -> None:
    args = parse_args()
    model_dir = Path(args.models_dir)
    input_json = Path(args.input_json)
    output_json = Path(args.output_json)
    yes_candidates = parse_candidates(args.yes_candidates)
    no_candidates = parse_candidates(args.no_candidates)

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    if not input_json.is_file():
        raise FileNotFoundError(f"Input JSON not found: {input_json}")
    domain_model_dirs = build_domain_model_dirs(model_dir)

    print(f"[INFO] models_dir: {model_dir}")
    print(f"[INFO] input_json: {input_json}")
    print(f"[INFO] output_json: {output_json}")
    print(f"[INFO] max_frames: {args.max_frames}")
    print(f"[INFO] detail_max_frames: {args.detail_max_frames}")
    print(f"[INFO] alpha: {args.alpha}")
    print(f"[INFO] text_prior: {'off' if args.no_text_prior else 'on'}")
    print(f"[INFO] score_mode: {args.score_mode}")
    print(f"[INFO] yes_candidates: {yes_candidates}")
    print(f"[INFO] no_candidates: {no_candidates}")
    if domain_model_dirs:
        print(f"[INFO] domain model dirs: {domain_model_dirs}")

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True

    with input_json.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]

    id_filter = load_id_filter(args.id_list)
    samples = [
        normalize_sample_with_gold(raw, idx, str(input_json), args.workspace_root)
        for idx, raw in enumerate(raw_samples, start=1)
    ]
    if id_filter is not None:
        samples = [sample for sample in samples if sample["id"] in id_filter]
        print(f"[INFO] Samples after id filter: {len(samples)}")

    question_id_fallbacks = load_question_id_fallbacks(args.workspace_root, output_json)
    for sample in samples:
        fallback = question_id_fallbacks.get(sample["id"])
        if fallback and not sample["question_id"]:
            sample["question_id"] = fallback

    results = []
    details = []
    correct = 0
    labeled = 0
    active_domain = ""
    model = None
    processor = None
    yes_token_ids: list[int] = []
    no_token_ids: list[int] = []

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
            yes_token_ids = candidate_token_ids(processor, yes_candidates)
            no_token_ids = candidate_token_ids(processor, no_candidates)
            print(f"[INFO] yes_token_ids: {yes_token_ids}")
            print(f"[INFO] no_token_ids: {no_token_ids}")
            active_domain = domain

        max_frames = domain_max_frames(domain, args)
        if not sample["image_paths"]:
            answer = ""
            detail = {"scores": {}, "options": {}, "error": "No resolved image paths"}
        else:
            answer, detail = score_sample(
                model=model,
                processor=processor,
                sample=sample,
                args=args,
                yes_candidates=yes_candidates,
                no_candidates=no_candidates,
                yes_token_ids=yes_token_ids,
                no_token_ids=no_token_ids,
                max_frames=max_frames,
            )

        row = {
            "id": sample["id"],
            "question_id": sample["question_id"],
            "dataset": sample["dataset"],
            "answer": answer,
        }
        results.append(row)

        gold = sample.get("gold_answer", "")
        if gold:
            labeled += 1
            correct += int(answer == gold)
        if args.save_details:
            details.append(
                {
                    **row,
                    "category": sample["category"],
                    "domain": domain,
                    "model_dir": str(selected_model_dir),
                    "max_frames": max_frames,
                    "gold_answer": gold,
                    "alpha": args.alpha,
                    "text_prior": not args.no_text_prior,
                    "score_mode": args.score_mode,
                    **detail,
                }
            )

        score_summary = {letter: round(detail.get("scores", {}).get(letter, float("nan")), 4) for letter in CHOICES}
        if gold:
            print(
                f"[YESNO] id={sample['id']} dataset={sample['dataset']} domain={domain} "
                f"frames={max_frames} pred={answer} gold={gold} scores={score_summary}"
            )
        else:
            print(
                f"[YESNO] id={sample['id']} dataset={sample['dataset']} domain={domain} "
                f"frames={max_frames} pred={answer} scores={score_summary}"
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
        print(f"[DONE] Wrote Yes/No ranking predictions to: {output_json}; support_acc={correct}/{labeled}={correct / labeled:.4f}")
    else:
        print(f"[DONE] Wrote Yes/No ranking predictions to: {output_json}")


if __name__ == "__main__":
    main()
