#!/usr/bin/env python3
"""Single-pass generate inference for EgoCross.

This is the plain baseline counterpart for support/test comparisons:

- one uniform frame sample
- one prompt
- greedy generate
- regex extract A/B/C/D

It supports both official test JSON format and support train JSON format.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor

from inference_tta_logprob import (
    CHOICES,
    load_question_id_fallbacks,
    load_vl_model,
    normalize_sample,
    sample_uniform,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run simple single-pass generate inference for EgoCross.")
    parser.add_argument("models_dir", nargs="?", default="/share/home/group5/workspace_egocross/output/sweep_all/epoch_10")
    parser.add_argument("input_json", nargs="?", default="/share/home/group5/workspace_egocross/EgoCross_test/test.json")
    parser.add_argument("output_json", nargs="?", default="/share/home/group5/workspace_egocross/predictions_simple_generate.json")
    parser.add_argument("--workspace-root", default="/share/home/group5/workspace_egocross")
    parser.add_argument("--max-frames", type=int, default=int(os.environ.get("MAX_FRAMES", "16")))
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("MAX_NEW_TOKENS", "8")))
    parser.add_argument("--max-samples", type=int, default=int(os.environ.get("MAX_SAMPLES", "0")))
    parser.add_argument(
        "--save-details",
        action="store_true",
        default=os.environ.get("SIMPLE_SAVE_DETAILS", "0") == "1",
    )
    return parser.parse_args()


def extract_choice(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    upper = text.strip().upper()
    matches = re.findall(r"\b([ABCD])\b", upper)
    if matches:
        return matches[-1]
    matches = re.findall(r"([ABCD])", upper)
    return matches[-1] if matches else ""


def extract_gold_answer(raw: dict[str, Any]) -> str:
    messages = raw.get("messages", [])
    if len(messages) < 2:
        return ""
    answer = str(messages[1].get("content", "")).strip().upper()
    match = re.search(r"\b([ABCD])\b", answer)
    if match:
        return match.group(1)
    return answer[:1] if answer[:1] in CHOICES else ""


def build_prompt(question: str, options: list[str]) -> str:
    return (
        "You are solving a multiple-choice question from egocentric video frames. "
        "Return ONLY one letter from {A, B, C, D}.\n\n"
        f"Question: {question}\n"
        f"Options:\n{chr(10).join(options)}\n"
        "Answer:"
    )


def generate_once(
    model: Any,
    processor: Any,
    frame_paths: list[str],
    question: str,
    options: list[str],
    max_frames: int,
    max_new_tokens: int,
) -> tuple[str, str, str, int]:
    frame_paths = sample_uniform(frame_paths, max_frames)
    trial_counts = []
    n = len(frame_paths)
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
            try_paths = sample_uniform(frame_paths, n_try)
            images = [Image.open(path).convert("RGB") for path in try_paths]
            messages = [
                {
                    "role": "user",
                    "content": (
                        [{"type": "image", "image": image} for image in images]
                        + [{"type": "text", "text": build_prompt(question, options)}]
                    ),
                }
            ]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=images, return_tensors="pt")
            device = next(model.parameters()).device
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            input_len = inputs["input_ids"].shape[1]
            output_ids = generated[:, input_len:]
            raw_text = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            return extract_choice(raw_text), raw_text, "", len(try_paths)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            last_error = f"OOM at {n_try} frames"
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            break
        finally:
            for image in images:
                image.close()
    return "", "", last_error or "Inference failed", 0


def main() -> None:
    args = parse_args()
    model_dir = Path(args.models_dir)
    input_json = Path(args.input_json)
    output_json = Path(args.output_json)

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    if not input_json.is_file():
        raise FileNotFoundError(f"Input JSON not found: {input_json}")

    print(f"[INFO] models_dir: {model_dir}")
    print(f"[INFO] input_json: {input_json}")
    print(f"[INFO] output_json: {output_json}")
    print(f"[INFO] max_frames: {args.max_frames}")
    print(f"[INFO] max_new_tokens: {args.max_new_tokens}")

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True

    with input_json.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]

    question_id_fallbacks = load_question_id_fallbacks(args.workspace_root, output_json)
    samples = []
    for idx, raw in enumerate(raw_samples, start=1):
        sample = normalize_sample(raw, idx, str(input_json), args.workspace_root)
        fallback = question_id_fallbacks.get(sample["id"])
        if fallback and not sample["question_id"]:
            sample["question_id"] = fallback
        sample["gold_answer"] = extract_gold_answer(raw)
        samples.append(sample)

    print("[INFO] Loading model")
    model, processor_dir = load_vl_model(str(model_dir))
    processor = AutoProcessor.from_pretrained(processor_dir, trust_remote_code=True)
    model.eval()

    results = []
    details = []
    correct = 0
    labeled = 0
    for idx, sample in enumerate(samples, start=1):
        answer, raw_text, error, frame_count = generate_once(
            model=model,
            processor=processor,
            frame_paths=sample["image_paths"],
            question=sample["question"],
            options=sample["options"],
            max_frames=args.max_frames,
            max_new_tokens=args.max_new_tokens,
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
                    "gold_answer": gold,
                    "raw_output": raw_text,
                    "frame_count": frame_count,
                    "error": error,
                }
            )

        if gold:
            print(f"[SIMPLE] id={sample['id']} dataset={sample['dataset']} pred={answer} gold={gold} raw={raw_text!r} error={error}")
        else:
            print(f"[SIMPLE] id={sample['id']} dataset={sample['dataset']} pred={answer} raw={raw_text!r} error={error}")

        if idx % 20 == 0 or idx == len(samples):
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
        print(f"[DONE] Wrote simple generate predictions to: {output_json}; support_acc={correct}/{labeled}={correct / labeled:.4f}")
    else:
        print(f"[DONE] Wrote simple generate predictions to: {output_json}")


if __name__ == "__main__":
    main()
