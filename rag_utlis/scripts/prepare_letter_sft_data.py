#!/usr/bin/env python3
"""Prepare enhanced single-letter SFT data for EgoCross.

This keeps the official answer format: assistant content is only A/B/C/D.
Input prompts can add question type, visual notes, industry memory, and option
shuffle augmentation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
INFERENCE_DIR = WORKSPACE_ROOT / "inference"
sys.path.insert(0, str(WORKSPACE_ROOT))
sys.path.insert(0, str(INFERENCE_DIR))

from egocross_candidate_ranking import (  # noqa: E402
    CHOICES,
    build_letter_prompt,
    classify_question,
    extract_gold_answer,
    get_industry_memory_for_sample,
    get_question_type_for_sample,
    get_visual_notes_for_sample,
    load_industry_memory_cache,
    load_question_type_cache,
    load_visual_notes_cache,
    normalize_options,
)
from inference_tta_logprob import normalize_sample, save_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build enhanced letter-output SFT JSON.")
    parser.add_argument("--input-json", default=str(WORKSPACE_ROOT / "data/support/train_industry.json"))
    parser.add_argument("--output-json", default=str(WORKSPACE_ROOT / "data/support/train_industry_letter_enhanced.json"))
    parser.add_argument("--workspace-root", default=str(WORKSPACE_ROOT))
    parser.add_argument("--question-type-cache", default=os.environ.get("QUESTION_TYPE_CACHE", ""))
    parser.add_argument("--visual-notes-cache", default=os.environ.get("VN_NOTES_CACHE", ""))
    parser.add_argument("--industry-memory-cache", default=os.environ.get("INDUSTRY_MEMORY_CACHE", ""))
    parser.add_argument("--variants", default=os.environ.get("LETTER_SFT_VARIANTS", "raw,type,enhanced"))
    parser.add_argument("--shuffle-copies", type=int, default=int(os.environ.get("LETTER_SFT_SHUFFLE_COPIES", "4")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("LETTER_SFT_SEED", "42")))
    parser.add_argument("--absolute-images", action="store_true", default=os.environ.get("LETTER_SFT_ABS_IMAGES", "0") == "1")
    return parser.parse_args()


def image_prefix(count: int) -> str:
    return "<image>" * count


def shuffled_options(
    original_options: dict[str, str],
    gold_letter: str,
    rng: random.Random,
    copy_idx: int,
) -> tuple[list[str], str, dict[str, str]]:
    old_order = list(CHOICES)
    if copy_idx > 0:
        rng.shuffle(old_order)
    new_options = {}
    new_gold = ""
    mapping = {}
    for new_letter, old_letter in zip(CHOICES, old_order):
        new_options[new_letter] = original_options[old_letter]
        mapping[new_letter] = old_letter
        if old_letter == gold_letter:
            new_gold = new_letter
    return [f"{letter}: {new_options[letter]}" for letter in CHOICES], new_gold, mapping


def maybe_absolute_images(images: list[str], sample: dict[str, Any], absolute: bool) -> list[str]:
    if not absolute:
        return list(images)
    # normalize_sample has already resolved image paths for training/debug use.
    return list(sample.get("image_paths", images))


def main() -> None:
    args = parse_args()
    input_json = Path(args.input_json).expanduser().resolve()
    output_json = Path(args.output_json).expanduser().resolve()
    args.workspace_root = str(Path(args.workspace_root).expanduser().resolve())
    variants = [item.strip().lower() for item in args.variants.split(",") if item.strip()]
    rng = random.Random(args.seed)

    with input_json.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)

    question_type_cache = load_question_type_cache(args.question_type_cache)
    notes_cache = load_visual_notes_cache(args.visual_notes_cache)
    memory_cache = load_industry_memory_cache(args.industry_memory_cache)

    output = []
    manifest = []
    for idx, raw in enumerate(raw_samples, start=1):
        sample = normalize_sample(raw, idx, str(input_json), args.workspace_root)
        gold = extract_gold_answer(raw)
        if not gold:
            continue
        qtype, source = get_question_type_for_sample(question_type_cache, sample)
        qtype = qtype or classify_question(sample["question"])
        notes = get_visual_notes_for_sample(notes_cache, sample)
        memory = get_industry_memory_for_sample(memory_cache, sample)
        original_options = normalize_options(sample["options"])
        images = maybe_absolute_images(list(raw.get("images", [])), sample, args.absolute_images)
        for variant in variants:
            for copy_idx in range(max(1, args.shuffle_copies)):
                options, new_gold, mapping = shuffled_options(original_options, gold, rng, copy_idx)
                prompt = build_letter_prompt(
                    sample["question"],
                    options,
                    question_type=qtype,
                    visual_notes=notes,
                    industry_memory=memory,
                    variant=variant,
                )
                item = deepcopy(raw)
                item["messages"] = [
                    {"role": "user", "content": image_prefix(len(images)) + prompt},
                    {"role": "assistant", "content": new_gold},
                ]
                item["images"] = images
                item["domain"] = raw.get("domain", sample.get("dataset", ""))
                item["augmentation"] = {
                    "source_id": sample["id"],
                    "variant": variant,
                    "shuffle_copy": copy_idx,
                    "original_answer": gold,
                    "answer": new_gold,
                    "new_label_to_old_label": mapping,
                    "question_type": qtype,
                    "question_type_source": source,
                    "has_visual_notes": notes is not None,
                    "has_industry_memory": memory is not None,
                }
                output.append(item)
                manifest.append(item["augmentation"])

    output_json.parent.mkdir(parents=True, exist_ok=True)
    save_json(output_json, output)
    save_json(output_json.with_suffix(output_json.suffix + ".manifest.json"), manifest)
    print(f"[DONE] wrote {len(output)} enhanced SFT samples to {output_json}")
    print(f"[DONE] wrote manifest to {output_json.with_suffix(output_json.suffix + '.manifest.json')}")


if __name__ == "__main__":
    main()
