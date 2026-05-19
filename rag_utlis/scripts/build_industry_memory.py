#!/usr/bin/env python3
"""Build support/test industry scene memory for EgoCross.

The generator sees frames + question only. Support labels are used only to
calibrate counting memories when they are present in the input JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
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
    build_industry_memory_prompt,
    canonicalize_industry_object,
    classify_question,
    extract_gold_answer,
    extract_industry_objects_from_text,
    extract_json_object,
    extract_scene_id_from_paths,
    is_industry_sample,
    normalize_industry_memory,
    normalize_options,
    sample_uniform,
)
from inference_tta_logprob import _load_base_vl_model, normalize_sample, save_json  # noqa: E402


DEFAULT_MERGE_RULES = [
    "Repeated instances do not increase the distinct type count.",
    "All board components may be merged as one components category unless the question separates them.",
    "All buttons may be merged as one button category.",
    "All wires and cables may be merged as one wire/cable category.",
    "Clearly visible background instruments should be counted when the question asks visible object types.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build industry scene/task memory cache.")
    parser.add_argument("--model-dir", default=str(WORKSPACE_ROOT / "models/Qwen/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--input-json", default=str(WORKSPACE_ROOT / "data/support/train_industry.json"))
    parser.add_argument("--output-dir", default=str(WORKSPACE_ROOT / "cache/industry_memory_support"))
    parser.add_argument("--workspace-root", default=str(WORKSPACE_ROOT))
    parser.add_argument("--max-samples", type=int, default=int(os.environ.get("MAX_SAMPLES", "0")))
    parser.add_argument("--max-frames", type=int, default=int(os.environ.get("INDMEM_MAX_FRAMES", "16")))
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("INDMEM_MAX_NEW_TOKENS", "512")))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("INDMEM_TEMPERATURE", "0.0")))
    parser.add_argument("--resume", action="store_true", default=os.environ.get("INDMEM_RESUME", "1") == "1")
    parser.add_argument("--no-generate", action="store_true", default=os.environ.get("INDMEM_NO_GENERATE", "0") == "1")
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
        value = json.load(f)
    return value if isinstance(value, dict) else {}


def option_number(value: str) -> int | None:
    text = str(value).strip()
    return int(text) if text.isdigit() else None


def infer_gold_option_text(raw: dict[str, Any], sample: dict[str, Any]) -> str:
    gold = extract_gold_answer(raw)
    if not gold:
        return ""
    return normalize_options(sample["options"]).get(gold, "")


def generate_memory_for_sample(
    model: Any,
    processor: Any,
    sample: dict[str, Any],
    ontology_objects: list[str],
    max_frames: int,
    max_new_tokens: int,
    temperature: float,
) -> tuple[dict[str, Any], str]:
    frame_paths = sample_uniform(sample["image_paths"], max_frames)
    images = open_images(frame_paths)
    try:
        qtype = sample.get("question_type") or classify_question(sample["question"])
        prompt_text = build_industry_memory_prompt(sample["question"], qtype, ontology_objects)
        prompt = build_chat_prompt(processor, prompt_text, images)
        inputs = processor(text=[prompt], images=images, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = to_device(inputs, device)
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "temperature": temperature if temperature > 0 else None,
        }
        kwargs = {key: value for key, value in kwargs.items() if value is not None}
        with torch.inference_mode():
            output_ids = model.generate(**inputs, **kwargs)
        prompt_len = inputs["input_ids"].shape[-1]
        raw_text = processor.tokenizer.decode(output_ids[0, prompt_len:], skip_special_tokens=True).strip()
        return normalize_industry_memory(extract_json_object(raw_text)), raw_text
    finally:
        for image in images:
            image.close()


def build_ontology(samples: list[dict[str, Any]]) -> dict[str, Any]:
    counter = Counter()
    for sample in samples:
        for obj in extract_industry_objects_from_text(sample["question"], sample["options"]):
            counter[canonicalize_industry_object(obj)] += 1
    return {
        "objects": sorted(counter, key=lambda item: (-counter[item], item)),
        "object_counts_in_support_questions": dict(counter),
        "merge_rules": DEFAULT_MERGE_RULES,
    }


def update_scene_stats(scene_stats: dict[str, Any], scene_id: str, evidence: dict[str, Any]) -> None:
    if not scene_id:
        return
    stats = scene_stats[scene_id]
    for name in evidence.get("visible_objects", []):
        canonical = canonicalize_industry_object(name)
        if canonical:
            stats["objects"][canonical] += 1
    for item in evidence.get("object_regions", []):
        name = canonicalize_industry_object(item.get("name", ""))
        region = str(item.get("region", "")).strip()
        if name and region:
            stats["regions"][name][region] += 1


def finalize_scene_atlas(scene_stats: dict[str, Any]) -> dict[str, Any]:
    atlas = {}
    for scene_id, stats in scene_stats.items():
        stable = []
        for name, count in stats["objects"].most_common(16):
            regions = stats["regions"].get(name, Counter())
            typical_region = regions.most_common(1)[0][0] if regions else ""
            stable.append({"name": name, "typical_region": typical_region, "support_mentions": count})
        atlas[scene_id] = {"stable_objects": stable}
    return atlas


def main() -> None:
    args = parse_args()
    input_json = Path(args.input_json).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    args.model_dir = str(Path(args.model_dir).expanduser().resolve())
    args.workspace_root = str(Path(args.workspace_root).expanduser().resolve())
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] model_dir: {args.model_dir}")
    print(f"[INFO] input_json: {input_json}")
    print(f"[INFO] output_dir: {output_dir}")
    print(f"[INFO] max_frames/max_new_tokens: {args.max_frames}/{args.max_new_tokens}")
    print(f"[INFO] generate visual evidence: {not args.no_generate}")

    with input_json.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]
    samples = [normalize_sample(raw, idx, str(input_json), args.workspace_root) for idx, raw in enumerate(raw_samples, start=1)]
    pairs = [(raw, sample) for raw, sample in zip(raw_samples, samples) if is_industry_sample(sample)]
    print(f"[INFO] industry samples: {len(pairs)}/{len(samples)}")

    ontology = build_ontology([sample for _, sample in pairs])
    ontology_objects = ontology["objects"]
    sample_memory_path = output_dir / "industry_sample_memory.json"
    sample_memory = load_existing(sample_memory_path) if args.resume else {}

    model = None
    processor = None
    if not args.no_generate:
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        model = _load_base_vl_model(args.model_dir)
        processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
        model.eval()

    scene_stats: dict[str, Any] = defaultdict(lambda: {"objects": Counter(), "regions": defaultdict(Counter)})
    counting_memory = {}
    contact_memory = {}

    for raw, sample in pairs:
        key = str(sample["id"])
        qtype = classify_question(sample["question"])
        scene_id = extract_scene_id_from_paths(sample["image_paths"])
        gold_text = infer_gold_option_text(raw, sample)
        gold_count = option_number(gold_text) if qtype == "counting" else None
        if key in sample_memory and args.resume:
            entry = sample_memory[key]
            evidence = normalize_industry_memory(entry.get("visual_evidence", {}))
            raw_output = entry.get("raw_output", "")
            print(f"[INDMEM] skip id={key} scene={scene_id} type={qtype}")
        elif args.no_generate or not sample["image_paths"]:
            evidence = normalize_industry_memory({})
            raw_output = ""
        else:
            evidence, raw_output = generate_memory_for_sample(
                model,
                processor,
                sample,
                ontology_objects,
                args.max_frames,
                args.max_new_tokens,
                args.temperature,
            )
        clear = evidence.get("counting_inventory", {}).get("clear_categories", [])
        possible = evidence.get("counting_inventory", {}).get("possible_categories", [])
        estimated_count = len(clear) + 0.5 * len(possible) if (clear or possible) else None
        entry = {
            "id": sample["id"],
            "question_id": sample.get("question_id", ""),
            "domain": sample.get("dataset", ""),
            "scene_id": scene_id,
            "question": sample["question"],
            "question_type": qtype,
            "gold_answer": extract_gold_answer(raw),
            "gold_option_text": gold_text,
            "gold_count": gold_count,
            "estimated_count": estimated_count,
            "calibrated_count": gold_count if gold_count is not None else estimated_count,
            "visual_evidence": evidence,
            "raw_output": raw_output,
        }
        sample_memory[key] = entry
        update_scene_stats(scene_stats, scene_id, evidence)
        if qtype == "counting":
            counting_memory[key] = entry
        if qtype in {"timestamp_localization", "next_interaction_prediction", "spatial_region"}:
            contact_memory[key] = entry
        print(f"[INDMEM] id={key} scene={scene_id} type={qtype} gold_count={gold_count} est={estimated_count}")
        if len(sample_memory) % 5 == 0:
            save_json(sample_memory_path, sample_memory)

    for entry in sample_memory.values():
        if isinstance(entry, dict):
            update_scene_stats(scene_stats, entry.get("scene_id", ""), normalize_industry_memory(entry.get("visual_evidence", {})))
            if entry.get("question_type") == "counting":
                counting_memory[str(entry.get("id"))] = entry
            if entry.get("question_type") in {"timestamp_localization", "next_interaction_prediction", "spatial_region"}:
                contact_memory[str(entry.get("id"))] = entry

    scene_atlas = finalize_scene_atlas(scene_stats)
    counting_policy = {"merge_rules": DEFAULT_MERGE_RULES, "strategy": "Use clear categories plus cautious possible categories; keep support gold only for calibration."}
    combined = {
        "object_ontology": ontology,
        "scene_atlas": scene_atlas,
        "counting_policy": counting_policy,
        "sample_memory": sample_memory,
    }
    save_json(output_dir / "industry_object_ontology.json", ontology)
    save_json(output_dir / "industry_scene_atlas.json", scene_atlas)
    save_json(output_dir / "industry_counting_memory.json", counting_memory)
    save_json(output_dir / "industry_contact_memory.json", contact_memory)
    save_json(sample_memory_path, sample_memory)
    save_json(output_dir / "industry_memory.json", combined)
    print(f"[DONE] wrote industry memory to: {output_dir / 'industry_memory.json'}")


if __name__ == "__main__":
    main()
