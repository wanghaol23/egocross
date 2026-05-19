#!/usr/bin/env python3
"""Generate question-aware visual notes for EgoCross samples.

The note generator sees frames + question only. It does not receive options or
labels, and the prompt explicitly asks for neutral visual observations rather
than an answer rationale.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
INFERENCE_DIR = WORKSPACE_ROOT / "inference"
sys.path.insert(0, str(WORKSPACE_ROOT))
sys.path.insert(0, str(INFERENCE_DIR))

from egocross_candidate_ranking import (  # noqa: E402
    build_visual_note_prompt,
    classify_question,
    extract_json_object,
    normalize_visual_notes,
    sample_uniform,
)
from inference_tta_logprob import _load_base_vl_model, normalize_sample, save_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute visual notes for EgoCross train/test JSON.")
    parser.add_argument("--model-dir", default=str(WORKSPACE_ROOT / "models/Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--input-json", default=str(WORKSPACE_ROOT / "data/support/train.json"))
    parser.add_argument("--output-json", default=str(WORKSPACE_ROOT / "cache/visual_notes_train_all.json"))
    parser.add_argument("--workspace-root", default=str(WORKSPACE_ROOT))
    parser.add_argument("--max-samples", type=int, default=int(os.environ.get("MAX_SAMPLES", "0")))
    parser.add_argument("--max-frames", type=int, default=int(os.environ.get("VN_MAX_FRAMES", "12")))
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("VN_MAX_NEW_TOKENS", "256")))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("VN_TEMPERATURE", "0.0")))
    parser.add_argument("--resume", action="store_true", default=os.environ.get("VN_RESUME", "1") == "1")
    return parser.parse_args()


def open_images(paths: list[str]) -> list[Image.Image]:
    return [Image.open(path).convert("RGB") for path in paths]


def to_device(inputs: Any, device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}


def build_chat_prompt(processor: Any, prompt_text: str, images: list[Image.Image]) -> str:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_existing(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def generate_notes_for_sample(
    model: Any,
    processor: Any,
    sample: dict[str, Any],
    max_frames: int,
    max_new_tokens: int,
    temperature: float,
) -> tuple[dict[str, Any], str]:
    frame_paths = sample_uniform(sample["image_paths"], max_frames)
    images = open_images(frame_paths)
    try:
        prompt_text = build_visual_note_prompt(sample["question"])
        prompt = build_chat_prompt(processor, prompt_text, images)
        inputs = processor(text=[prompt], images=images, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = to_device(inputs, device)
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "temperature": temperature if temperature > 0 else None,
        }
        generation_kwargs = {key: value for key, value in generation_kwargs.items() if value is not None}
        with torch.inference_mode():
            output_ids = model.generate(**inputs, **generation_kwargs)
        prompt_len = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[0, prompt_len:]
        raw_text = processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        notes = normalize_visual_notes(extract_json_object(raw_text))
        return notes, raw_text
    finally:
        for image in images:
            image.close()


def main() -> None:
    args = parse_args()
    input_json = Path(args.input_json).expanduser().resolve()
    output_json = Path(args.output_json).expanduser().resolve()
    args.model_dir = str(Path(args.model_dir).expanduser().resolve())
    args.workspace_root = str(Path(args.workspace_root).expanduser().resolve())

    print(f"[INFO] model_dir: {args.model_dir}")
    print(f"[INFO] input_json: {input_json}")
    print(f"[INFO] output_json: {output_json}")
    print(f"[INFO] max_frames/max_new_tokens: {args.max_frames}/{args.max_new_tokens}")

    with input_json.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]

    cache = load_existing(output_json) if args.resume else {}
    samples = [
        normalize_sample(raw, idx, str(input_json), args.workspace_root)
        for idx, raw in enumerate(raw_samples, start=1)
    ]

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = _load_base_vl_model(args.model_dir)
    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
    model.eval()

    for idx, sample in enumerate(samples, start=1):
        key = str(sample["id"])
        if key in cache and args.resume:
            print(f"[VN] skip id={key} already cached")
            continue
        if not sample["image_paths"]:
            notes = {"uncertainty": "no resolved image paths"}
            raw_text = ""
        else:
            notes, raw_text = generate_notes_for_sample(
                model,
                processor,
                sample,
                args.max_frames,
                args.max_new_tokens,
                args.temperature,
            )
        cache[key] = {
            "id": sample["id"],
            "question_id": sample.get("question_id", ""),
            "domain": sample.get("dataset", ""),
            "question_type": classify_question(sample["question"]),
            "question": sample["question"],
            "visual_notes": notes,
            "raw_output": raw_text,
        }
        print(f"[VN] id={key} type={cache[key]['question_type']} notes={notes}")
        if idx % 10 == 0 or idx == len(samples):
            save_json(output_json, cache)
            print(f"[INFO] saved {len(cache)} notes")

    save_json(output_json, cache)
    print(f"[DONE] wrote visual notes to: {output_json}")


if __name__ == "__main__":
    main()
