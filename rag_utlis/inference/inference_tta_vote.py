#!/usr/bin/env python3
"""TTA inference with multi-frame sampling and majority voting for EgoCross."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor


CHOICES = {"A", "B", "C", "D"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EgoCross inference with frame-sampling TTA and vote aggregation.")
    parser.add_argument("models_dir", nargs="?", default="/share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10")
    parser.add_argument("test_json", nargs="?", default="/share/home/group5/workspace_egocross/EgoCross_test/test.json")
    parser.add_argument("output_json", nargs="?", default="/share/home/group5/workspace_egocross/predictions_tta_vote.json")
    parser.add_argument("--workspace-root", default="/share/home/group5/workspace_egocross")
    parser.add_argument("--max-frames", type=int, default=int(os.environ.get("MAX_FRAMES", "24")))
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("MAX_NEW_TOKENS", "1024")))
    parser.add_argument("--max-samples", type=int, default=int(os.environ.get("MAX_SAMPLES", "0")))
    parser.add_argument(
        "--tta-strategies",
        default=os.environ.get("TTA_STRATEGIES", "uniform,early,late,first_middle_last"),
        help="Comma-separated strategies: uniform, early, late, middle, first_middle_last.",
    )
    parser.add_argument(
        "--tta-windows",
        type=int,
        default=int(os.environ.get("TTA_WINDOWS", "0")),
        help="Add N sliding-window variants. 0 disables sliding windows.",
    )
    parser.add_argument(
        "--save-details",
        action="store_true",
        default=os.environ.get("TTA_SAVE_DETAILS", "0") == "1",
        help="Write a sidecar .details.json with per-strategy outputs.",
    )
    return parser.parse_args()


def _load_base_vl_model(model_dir: str):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    model_type = getattr(config, "model_type", "")
    text_config = getattr(config, "text_config", None)
    if model_type == "qwen3_vl" and text_config is not None and getattr(text_config, "rope_scaling", None) is None:
        text_config.rope_scaling = {
            "mrope_interleaved": True,
            "mrope_section": [24, 20, 20],
            "rope_type": "default",
        }

    if model_type == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration

        return Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir,
            config=config,
            dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )

    if model_type == "qwen2_5_vl":
        from transformers import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_dir,
            config=config,
            dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )

    raise ValueError(f"Unsupported VL model_type={model_type!r} for {model_dir}")


def load_vl_model(model_dir: str):
    adapter_cfg = os.path.join(model_dir, "adapter_config.json")
    if not os.path.isfile(adapter_cfg):
        return _load_base_vl_model(model_dir), model_dir

    with open(adapter_cfg, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    base_model_dir = cfg.get("base_model_name_or_path")
    if not base_model_dir:
        raise ValueError(f"Missing base_model_name_or_path in {adapter_cfg}")

    print(f"[INFO] Loading base model for LoRA from {base_model_dir}")
    base_model = _load_base_vl_model(base_model_dir)

    from peft import PeftModel

    model = PeftModel.from_pretrained(base_model, model_dir, is_trainable=False)
    model = model.merge_and_unload()
    return model, model_dir


def extract_choice_letter(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = text.strip().upper()
    matches = re.findall(r"\b([ABCD])\b", text)
    if matches:
        return matches[-1]
    matches = re.findall(r"([ABCD])", text)
    return matches[-1] if matches else ""


def resolve_image_path(raw_path: str, workspace_root: str, test_json_path: str) -> str:
    if os.path.exists(raw_path):
        return raw_path

    marker = "EgoCross_test/"
    if marker in raw_path:
        suffix = raw_path.split(marker, 1)[1]
        candidate = os.path.join(workspace_root, "EgoCross_test", suffix)
        if os.path.exists(candidate):
            return candidate

    marker2 = "egocross_testbed/"
    if marker2 in raw_path:
        suffix = raw_path.split(marker2, 1)[1]
        candidate = os.path.join(os.path.dirname(test_json_path), "egocross_testbed", suffix)
        if os.path.exists(candidate):
            return candidate

    return raw_path


def sample_uniform(paths: list[str], max_frames: int) -> list[str]:
    if max_frames <= 0 or len(paths) <= max_frames:
        return list(paths)
    if max_frames == 1:
        return [paths[len(paths) // 2]]
    step = (len(paths) - 1) / float(max_frames - 1)
    idxs = [round(i * step) for i in range(max_frames)]
    return [paths[i] for i in idxs]


def sample_segment(paths: list[str], max_frames: int, start_frac: float, end_frac: float) -> list[str]:
    if not paths:
        return []
    n = len(paths)
    start = max(0, min(n - 1, int(round((n - 1) * start_frac))))
    end = max(start, min(n - 1, int(round((n - 1) * end_frac))))
    return sample_uniform(paths[start : end + 1], max_frames)


def unique_keep_order(paths: list[str]) -> list[str]:
    seen = set()
    out = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            out.append(path)
    return out


def build_tta_frame_sets(
    image_paths: list[str],
    max_frames: int,
    strategies: list[str],
    window_count: int,
) -> list[tuple[str, list[str]]]:
    frame_sets: list[tuple[str, list[str]]] = []
    n = len(image_paths)
    if n == 0:
        return frame_sets

    for strategy in strategies:
        if strategy == "uniform":
            frames = sample_uniform(image_paths, max_frames)
        elif strategy == "early":
            frames = sample_segment(image_paths, max_frames, 0.0, 0.70)
        elif strategy == "late":
            frames = sample_segment(image_paths, max_frames, 0.30, 1.0)
        elif strategy == "middle":
            frames = sample_segment(image_paths, max_frames, 0.15, 0.85)
        elif strategy == "first_middle_last":
            frames = [image_paths[0], image_paths[n // 2], image_paths[-1]]
        else:
            print(f"[WARN] Unknown TTA strategy ignored: {strategy}")
            continue
        frame_sets.append((strategy, unique_keep_order(frames)))

    if window_count > 1:
        for i in range(window_count):
            start_frac = i / float(window_count)
            end_frac = (i + 1) / float(window_count)
            frames = sample_segment(image_paths, max_frames, start_frac, end_frac)
            frame_sets.append((f"window_{i + 1}_of_{window_count}", unique_keep_order(frames)))

    deduped: list[tuple[str, list[str]]] = []
    seen_keys = set()
    for name, frames in frame_sets:
        key = tuple(frames)
        if frames and key not in seen_keys:
            seen_keys.add(key)
            deduped.append((name, frames))
    return deduped


def build_user_text(question: str, options: list[str]) -> str:
    opts = "\n".join(options)
    return (
        "You are solving a multiple-choice question from egocentric video frames. "
        "Return ONLY one letter from {A, B, C, D}.\n\n"
        f"Question: {question}\n"
        f"Options:\n{opts}\n"
        "Answer:"
    )


def infer_one_frame_set(
    model: Any,
    processor: Any,
    frame_paths: list[str],
    question: str,
    options: list[str],
    max_new_tokens: int,
) -> tuple[str, str, str]:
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
        try_paths = sample_uniform(frame_paths, n_try)
        pil_images = []
        try:
            pil_images = [Image.open(path).convert("RGB") for path in try_paths]
            messages = [
                {
                    "role": "user",
                    "content": (
                        [{"type": "image", "image": image} for image in pil_images]
                        + [{"type": "text", "text": build_user_text(question, options)}]
                    ),
                }
            ]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=pil_images, return_tensors="pt")
            device = next(model.parameters()).device
            inputs = {key: value.to(device) for key, value in inputs.items()}

            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

            input_len = inputs["input_ids"].shape[1]
            output_ids = generated[:, input_len:]
            pred_text = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            return extract_choice_letter(pred_text), pred_text, ""
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            last_error = f"OOM at {n_try} frames"
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            break
        finally:
            for image in pil_images:
                image.close()

    return "", "", last_error or "Inference failed"


def choose_vote(votes: list[dict[str, Any]]) -> str:
    letters = [vote["answer"] for vote in votes if vote.get("answer") in CHOICES]
    if not letters:
        return ""

    counts = Counter(letters)
    best_count = max(counts.values())
    tied = {letter for letter, count in counts.items() if count == best_count}
    for vote in votes:
        answer = vote.get("answer")
        if answer in tied:
            return answer
    return letters[0]


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_existing_results(path: Path) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            rows = json.load(f)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Failed to read existing output {path}: {exc}")
        return {}

    if not isinstance(rows, list):
        return {}
    return {row["id"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("id"), int)}


def load_question_id_fallbacks(output_json_path: Path, workspace_root: str) -> dict[int, str]:
    candidates = [
        Path(workspace_root) / "predictions.json",
        output_json_path.parent / "predictions.json",
    ]
    fallbacks: dict[int, str] = {}
    seen = set()
    for candidate in candidates:
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        try:
            with candidate.open("r", encoding="utf-8") as f:
                rows = json.load(f)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Failed to read question_id fallback file {candidate}: {exc}")
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            row_id = row.get("id")
            question_id = row.get("question_id")
            if isinstance(row_id, int) and isinstance(question_id, str) and question_id.strip():
                fallbacks[row_id] = question_id.strip()
    return fallbacks


def get_question_id(item: dict[str, Any], fallback_map: dict[int, str]) -> str:
    question_id = item.get("question_id")
    if isinstance(question_id, str) and question_id.strip():
        return question_id.strip()
    item_id = item.get("id")
    fallback = fallback_map.get(item_id)
    if isinstance(fallback, str) and fallback.strip():
        return fallback.strip()
    return str(item_id) if item_id is not None else ""


def is_completed_prediction(row: dict[str, Any] | None, dataset: str) -> bool:
    if not isinstance(row, dict):
        return False
    if row.get("dataset") != dataset:
        return False
    return extract_choice_letter(str(row.get("answer", ""))) in CHOICES


def main() -> None:
    args = parse_args()
    models_dir = Path(args.models_dir)
    test_json = Path(args.test_json)
    output_json = Path(args.output_json)
    strategies = [item.strip() for item in args.tta_strategies.split(",") if item.strip()]

    if not models_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {models_dir}")
    if not test_json.is_file():
        raise FileNotFoundError(f"Test JSON not found: {test_json}")
    if args.max_frames < 1:
        raise ValueError("--max-frames must be >= 1")

    print(f"[INFO] models_dir: {models_dir}")
    print(f"[INFO] test_json: {test_json}")
    print(f"[INFO] output_json: {output_json}")
    print(f"[INFO] max_frames: {args.max_frames}")
    print(f"[INFO] max_new_tokens: {args.max_new_tokens}")
    print(f"[INFO] max_samples: {args.max_samples}")
    print(f"[INFO] tta_strategies: {','.join(strategies)}")
    print(f"[INFO] tta_windows: {args.tta_windows}")

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True

    with test_json.open("r", encoding="utf-8") as f:
        samples = json.load(f)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    existing_results = load_existing_results(output_json)
    question_id_fallbacks = load_question_id_fallbacks(output_json, args.workspace_root)
    results: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    resume_hits = 0

    for item in samples:
        item_id = item.get("id")
        dataset = item.get("dataset", "")
        existing_row = existing_results.get(item_id) if isinstance(item_id, int) else None
        question_id = get_question_id(item, question_id_fallbacks)
        if is_completed_prediction(existing_row, dataset):
            row = dict(existing_row)
            row["id"] = item_id
            row["question_id"] = row.get("question_id") or question_id
            row["dataset"] = dataset
            row["answer"] = extract_choice_letter(str(row.get("answer", "")))
            resume_hits += 1
        else:
            row = {"id": item_id, "question_id": question_id, "dataset": dataset, "answer": ""}
        results.append(row)

    if resume_hits:
        print(f"[INFO] Resuming from existing output: {resume_hits} completed samples will be reused")
    save_json(output_json, results)

    print("[INFO] Loading model")
    model, processor_dir = load_vl_model(str(models_dir))
    processor = AutoProcessor.from_pretrained(processor_dir, trust_remote_code=True)

    for idx, item in enumerate(samples, start=1):
        if extract_choice_letter(str(results[idx - 1].get("answer", ""))) in CHOICES:
            if idx % 20 == 0 or idx == len(samples):
                print(f"[INFO] processed {idx}/{len(samples)}")
                save_json(output_json, results)
            continue

        dataset = item.get("dataset", "")
        question = item.get("question_text", "")
        options = item.get("options", [])
        image_paths = [
            resolve_image_path(path, args.workspace_root, str(test_json))
            for path in item.get("video_path", [])
        ]
        image_paths = [path for path in image_paths if os.path.exists(path)]
        frame_sets = build_tta_frame_sets(image_paths, args.max_frames, strategies, args.tta_windows)
        votes: list[dict[str, Any]] = []

        if not frame_sets:
            votes.append({"strategy": "none", "answer": "", "raw_output": "", "error": "No valid frames found"})
        else:
            for strategy, frames in frame_sets:
                answer, raw_output, error = infer_one_frame_set(
                    model=model,
                    processor=processor,
                    frame_paths=frames,
                    question=question,
                    options=options,
                    max_new_tokens=args.max_new_tokens,
                )
                votes.append(
                    {
                        "strategy": strategy,
                        "frame_count": len(frames),
                        "answer": answer,
                        "raw_output": raw_output,
                        "error": error,
                    }
                )

        final_answer = choose_vote(votes)
        results[idx - 1] = {
            "id": item.get("id"),
            "question_id": get_question_id(item, question_id_fallbacks),
            "dataset": dataset,
            "answer": final_answer,
        }

        if args.save_details:
            details.append(
                {
                    "id": item.get("id"),
                    "question_id": get_question_id(item, question_id_fallbacks),
                    "dataset": dataset,
                    "answer": final_answer,
                    "votes": votes,
                }
            )

        vote_summary = Counter(vote["answer"] for vote in votes if vote.get("answer") in CHOICES)
        print(f"[TTA] id={item.get('id')} dataset={dataset} answer={final_answer} votes={dict(vote_summary)}")

        if idx % 20 == 0 or idx == len(samples):
            print(f"[INFO] processed {idx}/{len(samples)}")
            save_json(output_json, results)
            if args.save_details:
                save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)

    save_json(output_json, results)
    if args.save_details:
        save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)
    print(f"[DONE] Wrote TTA-voted predictions to: {output_json}")


if __name__ == "__main__":
    main()
