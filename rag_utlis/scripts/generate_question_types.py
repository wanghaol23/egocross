#!/usr/bin/env python3
"""Generate fixed-schema question_type labels for EgoCross support data.

Use this for support/train metadata only. The classifier receives question text
only: no images, no options, no answers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
INFERENCE_DIR = WORKSPACE_ROOT / "inference"
sys.path.insert(0, str(WORKSPACE_ROOT))
sys.path.insert(0, str(INFERENCE_DIR))

from egocross_candidate_ranking import (  # noqa: E402
    build_question_type_prompt,
    classify_question,
    extract_json_object,
    normalize_question_type,
)
from inference_tta_logprob import _load_base_vl_model, normalize_sample, save_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate schema-constrained question_type cache.")
    parser.add_argument("--model-dir", default=str(WORKSPACE_ROOT / "models/Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--input-json", default=str(WORKSPACE_ROOT / "data/support/train.json"))
    parser.add_argument("--output-json", default=str(WORKSPACE_ROOT / "cache/question_types_support.json"))
    parser.add_argument("--workspace-root", default=str(WORKSPACE_ROOT))
    parser.add_argument("--mode", choices=("regex_only", "model_only", "hybrid"), default=os.environ.get("QT_MODE", "hybrid"))
    parser.add_argument("--max-samples", type=int, default=int(os.environ.get("MAX_SAMPLES", "0")))
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("QT_MAX_NEW_TOKENS", "96")))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("QT_TEMPERATURE", "0.0")))
    parser.add_argument("--resume", action="store_true", default=os.environ.get("QT_RESUME", "1") == "1")
    return parser.parse_args()


def to_device(inputs: Any, device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}


def build_chat_prompt(processor: Any, prompt_text: str) -> str:
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_existing(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def model_classify_question(
    model: Any,
    processor: Any,
    question: str,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, dict[str, Any], str]:
    prompt = build_chat_prompt(processor, build_question_type_prompt(question))
    inputs = processor(text=[prompt], return_tensors="pt")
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
    raw_text = processor.tokenizer.decode(output_ids[0, prompt_len:], skip_special_tokens=True).strip()
    parsed = extract_json_object(raw_text)
    qtype = normalize_question_type(parsed.get("question_type"))
    return qtype, parsed, raw_text


def main() -> None:
    args = parse_args()
    input_json = Path(args.input_json).expanduser().resolve()
    output_json = Path(args.output_json).expanduser().resolve()
    args.model_dir = str(Path(args.model_dir).expanduser().resolve())
    args.workspace_root = str(Path(args.workspace_root).expanduser().resolve())

    print(f"[INFO] mode: {args.mode}")
    print(f"[INFO] input_json: {input_json}")
    print(f"[INFO] output_json: {output_json}")
    print("[INFO] This script should be used for support/train metadata, not for training on test labels.")

    with input_json.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]
    samples = [
        normalize_sample(raw, idx, str(input_json), args.workspace_root)
        for idx, raw in enumerate(raw_samples, start=1)
    ]

    cache = load_existing(output_json) if args.resume else {}
    needs_model = args.mode == "model_only" or (args.mode == "hybrid" and any(classify_question(s["question"]) == "generic" for s in samples))
    model = None
    processor = None
    if needs_model:
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        model = _load_base_vl_model(args.model_dir)
        processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
        model.eval()

    for idx, sample in enumerate(samples, start=1):
        key = str(sample["id"])
        if key in cache and args.resume:
            print(f"[QT] skip id={key} already cached")
            continue
        regex_type = classify_question(sample["question"])
        source = "regex"
        parsed: dict[str, Any] = {}
        raw_output = ""
        qtype = regex_type
        if args.mode == "model_only" or (args.mode == "hybrid" and regex_type == "generic"):
            assert model is not None and processor is not None
            qtype, parsed, raw_output = model_classify_question(
                model, processor, sample["question"], args.max_new_tokens, args.temperature
            )
            source = "model"
        cache[key] = {
            "id": sample["id"],
            "question_id": sample.get("question_id", ""),
            "domain": sample.get("dataset", ""),
            "question": sample["question"],
            "question_type": qtype,
            "regex_question_type": regex_type,
            "source": source,
            "model_output": parsed,
            "raw_output": raw_output,
        }
        print(f"[QT] id={key} source={source} regex={regex_type} final={qtype}")
        if idx % 20 == 0 or idx == len(samples):
            save_json(output_json, cache)
    save_json(output_json, cache)
    print(f"[DONE] wrote question type cache to: {output_json}")


if __name__ == "__main__":
    main()
