#!/usr/bin/env python3
"""Temporal TTA inference with A/B/C/D logprob fusion for EgoCross."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageChops
from transformers import AutoProcessor


CHOICES = ("A", "B", "C", "D")
DEFAULT_WEIGHTS = {
    "identification": {"global": 0.40, "motion": 0.15, "type": 0.25, "crop": 0.20},
    "localization": {"global": 0.25, "motion": 0.15, "type": 0.35, "crop": 0.25},
    "prediction": {"global": 0.25, "motion": 0.25, "type": 0.40, "crop": 0.10},
    "counting": {"global": 0.20, "motion": 0.25, "type": 0.35, "crop": 0.20},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EgoCross temporal TTA with next-token logprob fusion.")
    parser.add_argument("models_dir", nargs="?", default="/share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10")
    parser.add_argument("input_json", nargs="?", default="/share/home/group5/workspace_egocross/EgoCross_test/test.json")
    parser.add_argument("output_json", nargs="?", default="/share/home/group5/workspace_egocross/predictions_tta_logprob.json")
    parser.add_argument("--workspace-root", default="/share/home/group5/workspace_egocross")
    parser.add_argument("--max-samples", type=int, default=int(os.environ.get("MAX_SAMPLES", "0")))
    parser.add_argument("--id-list", default=os.environ.get("ID_LIST", ""), help="Optional JSON file containing ids or {'hard_ids': [...]}.")
    parser.add_argument("--global-frames", type=int, default=int(os.environ.get("GLOBAL_FRAMES", "32")))
    parser.add_argument("--motion-frames", type=int, default=int(os.environ.get("MOTION_FRAMES", "16")))
    parser.add_argument("--type-frames", type=int, default=int(os.environ.get("TYPE_FRAMES", "24")))
    parser.add_argument("--crop-frames", type=int, default=int(os.environ.get("CROP_FRAMES", "8")))
    parser.add_argument("--motion-windows", type=int, default=int(os.environ.get("MOTION_WINDOWS", "2")))
    parser.add_argument(
        "--crop-mode",
        choices=("off", "auto", "center"),
        default=os.environ.get("CROP_MODE", "auto"),
        help="Use crop route. auto enables it for detail-heavy categories/domains.",
    )
    parser.add_argument(
        "--weights-json",
        default=os.environ.get("ROUTE_WEIGHTS_JSON", ""),
        help="Optional JSON string overriding category route weights.",
    )
    default_option_perms = "ABCD,BADC,CDAB,DCBA" if os.environ.get("OPTION_TTA", "0") == "1" else "ABCD"
    parser.add_argument(
        "--option-tta-perms",
        default=os.environ.get("OPTION_TTA_PERMS", default_option_perms),
        help="Comma-separated old-label orders displayed as A/B/C/D, e.g. ABCD,BADC,CDAB,DCBA.",
    )
    parser.add_argument(
        "--save-details",
        action="store_true",
        default=os.environ.get("LOGPROB_SAVE_DETAILS", "0") == "1",
        help="Write a .details.json sidecar with per-route scores.",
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


def resolve_image_path(raw_path: str, workspace_root: str, input_json_path: str) -> str:
    if os.path.exists(raw_path):
        return raw_path

    raw = Path(raw_path)
    candidates = []
    if not raw.is_absolute():
        candidates.extend(
            [
                Path(input_json_path).parent / raw,
                Path(workspace_root) / raw,
                Path(workspace_root) / "data" / "support" / raw,
            ]
        )

    marker = "EgoCross_test/"
    if marker in raw_path:
        candidates.append(Path(workspace_root) / "EgoCross_test" / raw_path.split(marker, 1)[1])

    marker2 = "egocross_testbed/"
    if marker2 in raw_path:
        candidates.append(Path(input_json_path).parent / "egocross_testbed" / raw_path.split(marker2, 1)[1])

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return raw_path


def sample_uniform(paths: list[str], max_frames: int) -> list[str]:
    if max_frames <= 0 or len(paths) <= max_frames:
        return list(paths)
    if max_frames == 1:
        return [paths[len(paths) // 2]]
    step = (len(paths) - 1) / float(max_frames - 1)
    return [paths[round(i * step)] for i in range(max_frames)]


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


def frame_diff_score(prev_path: str, cur_path: str) -> float:
    with Image.open(prev_path) as prev_img, Image.open(cur_path) as cur_img:
        prev = prev_img.convert("L").resize((64, 64))
        cur = cur_img.convert("L").resize((64, 64))
        diff = ImageChops.difference(prev, cur)
        hist = diff.histogram()
        total = sum(value * count for value, count in enumerate(hist))
        return total / float(64 * 64)


def motion_dense_sets(paths: list[str], max_frames: int, window_count: int) -> list[list[str]]:
    if len(paths) <= 2 or window_count <= 0:
        return []

    scored = []
    for i in range(1, len(paths)):
        try:
            scored.append((frame_diff_score(paths[i - 1], paths[i]), i))
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] frame diff failed for index {i}: {exc}")

    if not scored:
        return []

    scored.sort(reverse=True)
    centers = []
    min_gap = max(1, len(paths) // max(3, window_count * 3))
    for _, center in scored:
        if all(abs(center - chosen) >= min_gap for chosen in centers):
            centers.append(center)
        if len(centers) >= window_count:
            break

    half_width = max(2, min(len(paths) // 4, max_frames))
    frame_sets = []
    for center in centers:
        start = max(0, center - half_width)
        end = min(len(paths) - 1, center + half_width)
        frame_sets.append(unique_keep_order(sample_uniform(paths[start : end + 1], max_frames)))
    return frame_sets


def classify_category(item: dict[str, Any], question: str) -> str:
    category = str(item.get("primary_category", "") or "").strip().lower()
    if category in {"counting", "localization", "identification", "prediction"}:
        return category

    q = question.lower()
    if any(word in q for word in ["how many", "number of", "count"]):
        return "counting"
    if any(word in q for word in ["where", "which side", "left", "right", "front", "behind", "near"]):
        return "localization"
    if any(word in q for word in ["next", "after", "will", "likely", "happen", "then", "future"]):
        return "prediction"
    return "identification"


def parse_support_question_options(content: str) -> tuple[str, list[str]]:
    text = re.sub(r"(?:<image>)+", "", content or "").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    question_lines = []
    options = []
    for line in lines:
        if re.match(r"^[ABCD][\.:]\s+", line, flags=re.IGNORECASE):
            options.append(re.sub(r"^([ABCD])\.", r"\1:", line, flags=re.IGNORECASE))
        elif not options:
            question_lines.append(line)
    return " ".join(question_lines).strip(), options


def normalize_sample(raw: dict[str, Any], idx: int, input_json_path: str, workspace_root: str) -> dict[str, Any]:
    if "question_text" in raw:
        question = str(raw.get("question_text", ""))
        options = list(raw.get("options", []))
        image_paths = raw.get("video_path", [])
        item_id = raw.get("id", idx)
        dataset = raw.get("dataset", "")
        question_id = raw.get("question_id", "")
        category = classify_category(raw, question)
    else:
        messages = raw.get("messages", [])
        user_content = messages[0].get("content", "") if messages else ""
        question, options = parse_support_question_options(user_content)
        image_paths = raw.get("images", [])
        item_id = raw.get("id", idx)
        dataset = raw.get("domain", "")
        question_id = str(item_id)
        category = classify_category(raw, question)

    resolved_paths = [resolve_image_path(str(path), workspace_root, input_json_path) for path in image_paths]
    resolved_paths = [path for path in resolved_paths if os.path.exists(path)]
    return {
        "id": item_id,
        "question_id": question_id,
        "dataset": dataset,
        "category": category,
        "question": question,
        "options": options,
        "image_paths": resolved_paths,
    }


def build_prompt(category: str, question: str, options: list[str]) -> str:
    opts = "\n".join(options)
    prefix = "You are given a first-person egocentric video represented by chronologically ordered frames."
    if category == "counting":
        focus = "Count only visible occurrences relevant to the question. Avoid double-counting the same object or event across adjacent frames."
    elif category == "localization":
        focus = "Focus on spatial relations and object positions such as left/right, front/back, and near/far."
    elif category == "prediction":
        focus = "Pay special attention to the later frames and infer what is most likely to happen next."
    else:
        focus = "Focus on the main visible objects, actions, and scene context."
    return (
        f"{prefix}\n"
        "The frames are ordered chronologically.\n"
        f"{focus}\n\n"
        f"Question:\n{question}\n\n"
        f"Options:\n{opts}\n\n"
        "Choose the single best answer. Respond with only one letter: A, B, C, or D.\n"
        "Answer:"
    )


def parse_option_permutations(raw: str) -> list[str]:
    perms = []
    seen = set()
    for item in (raw or "ABCD").split(","):
        perm = item.strip().upper()
        if not perm:
            continue
        if len(perm) != 4 or set(perm) != set(CHOICES):
            raise ValueError(f"Invalid option permutation: {item!r}. Expected a permutation of ABCD.")
        if perm not in seen:
            seen.add(perm)
            perms.append(perm)
    return perms or ["ABCD"]


def option_body(option: str) -> str:
    return re.sub(r"^\s*[ABCD][\.:]\s*", "", str(option), flags=re.IGNORECASE).strip()


def normalize_options(options: list[str]) -> dict[str, str]:
    by_label: dict[str, str] = {}
    unlabeled = []
    for option in options:
        text = str(option)
        match = re.match(r"^\s*([ABCD])[\.:]\s*(.*)$", text, flags=re.IGNORECASE)
        if match:
            by_label[match.group(1).upper()] = match.group(2).strip()
        else:
            unlabeled.append(text.strip())

    for idx, letter in enumerate(CHOICES):
        if letter not in by_label:
            by_label[letter] = unlabeled[idx] if idx < len(unlabeled) else ""
    return by_label


def reorder_options(options: list[str], permutation: str) -> tuple[list[str], dict[str, str]]:
    """Return displayed options and a map from displayed label to original label."""
    original = normalize_options(options)
    displayed_options = []
    display_to_original = {}
    for display_label, original_label in zip(CHOICES, permutation):
        displayed_options.append(f"{display_label}: {original[original_label]}")
        display_to_original[display_label] = original_label
    return displayed_options, display_to_original


def center_crop(image: Image.Image, scale: float = 0.72) -> Image.Image:
    width, height = image.size
    crop_w = max(1, int(width * scale))
    crop_h = max(1, int(height * scale))
    left = max(0, (width - crop_w) // 2)
    top = max(0, (height - crop_h) // 2)
    return image.crop((left, top, left + crop_w, top + crop_h)).resize((width, height))


def open_route_images(paths: list[str], crop: bool) -> list[Image.Image]:
    images = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        if crop:
            cropped = center_crop(image)
            image.close()
            image = cropped
        images.append(image)
    return images


def choice_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    ids: dict[str, list[int]] = {}
    for letter in CHOICES:
        variants = [letter, f" {letter}", f"\n{letter}"]
        letter_ids = []
        for variant in variants:
            encoded = tokenizer.encode(variant, add_special_tokens=False)
            if encoded:
                letter_ids.append(encoded[0])
        ids[letter] = sorted(set(letter_ids))
    return ids


def score_route_once(
    model: Any,
    processor: Any,
    token_ids: dict[str, list[int]],
    frame_paths: list[str],
    question: str,
    options: list[str],
    category: str,
    crop: bool,
) -> tuple[dict[str, float], str]:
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
        images: list[Image.Image] = []
        try:
            images = open_route_images(try_paths, crop=crop)
            messages = [
                {
                    "role": "user",
                    "content": (
                        [{"type": "image", "image": image} for image in images]
                        + [{"type": "text", "text": build_prompt(category, question, options)}]
                    ),
                }
            ]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=images, return_tensors="pt")
            device = next(model.parameters()).device
            inputs = {key: value.to(device) for key, value in inputs.items()}

            with torch.inference_mode():
                outputs = model(**inputs)

            logits = outputs.logits[0, -1].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            scores = {}
            for letter in CHOICES:
                candidate_ids = token_ids[letter]
                if not candidate_ids:
                    scores[letter] = -math.inf
                else:
                    scores[letter] = max(float(log_probs[token_id].item()) for token_id in candidate_ids)

            # Normalize over the four options so route magnitudes are comparable.
            route_tensor = torch.tensor([scores[letter] for letter in CHOICES], dtype=torch.float32)
            route_tensor = torch.log_softmax(route_tensor, dim=-1)
            return {letter: float(route_tensor[i].item()) for i, letter in enumerate(CHOICES)}, ""
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            last_error = f"OOM at {n_try} frames"
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            break
        finally:
            for image in images:
                image.close()

    return {}, last_error or "Inference failed"


def average_score_dicts(score_dicts: list[dict[str, float]]) -> dict[str, float]:
    if not score_dicts:
        return {}
    averaged = {}
    for letter in CHOICES:
        averaged[letter] = sum(scores[letter] for scores in score_dicts) / len(score_dicts)
    route_tensor = torch.tensor([averaged[letter] for letter in CHOICES], dtype=torch.float32)
    route_tensor = torch.log_softmax(route_tensor, dim=-1)
    return {letter: float(route_tensor[i].item()) for i, letter in enumerate(CHOICES)}


def score_route(
    model: Any,
    processor: Any,
    token_ids: dict[str, list[int]],
    frame_paths: list[str],
    question: str,
    options: list[str],
    category: str,
    crop: bool,
    option_permutations: list[str],
) -> tuple[dict[str, float], str, list[dict[str, Any]]]:
    mapped_score_dicts = []
    permutation_results = []
    errors = []

    for permutation in option_permutations:
        displayed_options, display_to_original = reorder_options(options, permutation)
        display_scores, error = score_route_once(
            model=model,
            processor=processor,
            token_ids=token_ids,
            frame_paths=frame_paths,
            question=question,
            options=displayed_options,
            category=category,
            crop=crop,
        )
        mapped_scores = {}
        if display_scores:
            for display_label, original_label in display_to_original.items():
                mapped_scores[original_label] = display_scores[display_label]
            mapped_score_dicts.append(mapped_scores)
        if error:
            errors.append(f"{permutation}: {error}")
        permutation_results.append(
            {
                "permutation": permutation,
                "display_answer": max(display_scores, key=display_scores.get) if display_scores else "",
                "mapped_answer": max(mapped_scores, key=mapped_scores.get) if mapped_scores else "",
                "mapped_scores": mapped_scores,
                "error": error,
            }
        )

    return average_score_dicts(mapped_score_dicts), "; ".join(errors), permutation_results


def should_use_crop(dataset: str, category: str, crop_mode: str) -> bool:
    if crop_mode == "off":
        return False
    if crop_mode == "center":
        return True
    detail_domains = {"CholecTrack20", "EgoSurgery", "ENIGMA", "surgery", "industry"}
    return category in {"counting", "localization"} or dataset in detail_domains


def build_routes(sample: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    paths = sample["image_paths"]
    category = sample["category"]
    dataset = sample["dataset"]
    routes: list[dict[str, Any]] = []
    if not paths:
        return routes

    routes.append({"name": "global_uniform", "kind": "global", "frames": sample_uniform(paths, args.global_frames), "crop": False})

    for i, frames in enumerate(motion_dense_sets(paths, args.motion_frames, args.motion_windows), start=1):
        routes.append({"name": f"motion_dense_{i}", "kind": "motion", "frames": frames, "crop": False})

    if category == "prediction":
        early = sample_segment(paths, max(2, args.type_frames // 4), 0.0, 0.25)
        late = sample_segment(paths, max(1, args.type_frames - len(early)), 0.55, 1.0)
        type_frames = unique_keep_order(early + late)
    elif category == "localization":
        type_frames = sample_segment(paths, args.type_frames, 0.10, 0.90)
    elif category == "counting":
        type_frames = sample_uniform(paths, args.type_frames)
    else:
        type_frames = sample_uniform(paths, args.type_frames)
    routes.append({"name": f"type_{category}", "kind": "type", "frames": type_frames, "crop": False})

    if should_use_crop(str(dataset), category, args.crop_mode):
        crop_frames = sample_uniform(paths, args.crop_frames)
        routes.append({"name": "center_crop", "kind": "crop", "frames": crop_frames, "crop": True})

    deduped = []
    seen = set()
    for route in routes:
        route["frames"] = unique_keep_order(route["frames"])
        key = (route["kind"], route["crop"], tuple(route["frames"]))
        if route["frames"] and key not in seen:
            seen.add(key)
            deduped.append(route)
    return deduped


def merge_weights(weights_json: str) -> dict[str, dict[str, float]]:
    weights = json.loads(json.dumps(DEFAULT_WEIGHTS))
    if not weights_json:
        return weights
    override = json.loads(weights_json)
    for category, route_weights in override.items():
        weights.setdefault(category, {}).update(route_weights)
    return weights


def aggregate_scores(
    category: str,
    route_results: list[dict[str, Any]],
    weights: dict[str, dict[str, float]],
) -> tuple[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for result in route_results:
        if result.get("scores"):
            grouped[result["kind"]].append(result["scores"])

    if not grouped:
        return "", {letter: -math.inf for letter in CHOICES}

    final = {letter: 0.0 for letter in CHOICES}
    used_weight = 0.0
    category_weights = weights.get(category, weights["identification"])
    for kind, scores_list in grouped.items():
        weight = float(category_weights.get(kind, 0.0))
        if weight <= 0:
            continue
        used_weight += weight
        for letter in CHOICES:
            final[letter] += weight * sum(scores[letter] for scores in scores_list) / len(scores_list)

    if used_weight <= 0:
        for scores_list in grouped.values():
            for scores in scores_list:
                for letter in CHOICES:
                    final[letter] += scores[letter]

    answer = max(CHOICES, key=lambda letter: final[letter])
    return answer, final


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_question_id_fallbacks(workspace_root: str, output_json: Path) -> dict[int, str]:
    candidates = [
        Path(workspace_root) / "final_perdictions.json",
        Path(workspace_root) / "predictions.json",
        output_json.parent / "predictions.json",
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


def load_id_filter(path: str) -> set[int] | None:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        ids = data.get("hard_ids") or data.get("ids") or []
    else:
        ids = data
    id_set = {int(item) for item in ids}
    print(f"[INFO] Loaded id filter: {len(id_set)} ids from {path}")
    return id_set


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


def valid_answer(answer: Any) -> bool:
    return str(answer or "").strip().upper() in CHOICES


def main() -> None:
    args = parse_args()
    model_dir = Path(args.models_dir)
    input_json = Path(args.input_json)
    output_json = Path(args.output_json)
    weights = merge_weights(args.weights_json)
    option_permutations = parse_option_permutations(args.option_tta_perms)

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    if not input_json.is_file():
        raise FileNotFoundError(f"Input JSON not found: {input_json}")

    print(f"[INFO] models_dir: {model_dir}")
    print(f"[INFO] input_json: {input_json}")
    print(f"[INFO] output_json: {output_json}")
    print(f"[INFO] global/type/motion/crop frames: {args.global_frames}/{args.type_frames}/{args.motion_frames}/{args.crop_frames}")
    print(f"[INFO] motion_windows: {args.motion_windows}")
    print(f"[INFO] crop_mode: {args.crop_mode}")
    print(f"[INFO] option_tta_perms: {','.join(option_permutations)}")

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True

    with input_json.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]

    id_filter = load_id_filter(args.id_list)
    samples = [
        normalize_sample(raw, idx, str(input_json), args.workspace_root)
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

    existing = load_existing_results(output_json)
    results = []
    details = []
    resume_hits = 0
    for sample in samples:
        old = existing.get(sample["id"]) if isinstance(sample["id"], int) else None
        if old and old.get("dataset") == sample["dataset"] and valid_answer(old.get("answer")):
            results.append(
                {
                    "id": sample["id"],
                    "question_id": old.get("question_id") or sample["question_id"],
                    "dataset": sample["dataset"],
                    "answer": str(old["answer"]).strip().upper(),
                }
            )
            resume_hits += 1
        else:
            results.append({"id": sample["id"], "question_id": sample["question_id"], "dataset": sample["dataset"], "answer": ""})
    if resume_hits:
        print(f"[INFO] Resuming from existing output: {resume_hits} completed samples will be reused")
    save_json(output_json, results)

    print("[INFO] Loading model")
    model, processor_dir = load_vl_model(str(model_dir))
    processor = AutoProcessor.from_pretrained(processor_dir, trust_remote_code=True)
    token_ids = choice_token_ids(processor.tokenizer)
    print(f"[INFO] choice token ids: {token_ids}")

    for idx, sample in enumerate(samples, start=1):
        if valid_answer(results[idx - 1].get("answer")):
            if idx % 20 == 0 or idx == len(samples):
                print(f"[INFO] processed {idx}/{len(samples)}")
                save_json(output_json, results)
            continue

        routes = build_routes(sample, args)
        route_results = []
        for route in routes:
            scores, error, option_tta_results = score_route(
                model=model,
                processor=processor,
                token_ids=token_ids,
                frame_paths=route["frames"],
                question=sample["question"],
                options=sample["options"],
                category=sample["category"],
                crop=route["crop"],
                option_permutations=option_permutations,
            )
            route_answer = max(scores, key=scores.get) if scores else ""
            route_results.append(
                {
                    "name": route["name"],
                    "kind": route["kind"],
                    "frame_count": len(route["frames"]),
                    "crop": route["crop"],
                    "answer": route_answer,
                    "scores": scores,
                    "error": error,
                    "option_tta_perms": option_permutations,
                    "option_tta_results": option_tta_results,
                }
            )

        answer, final_scores = aggregate_scores(sample["category"], route_results, weights)
        results[idx - 1] = {
            "id": sample["id"],
            "question_id": sample["question_id"],
            "dataset": sample["dataset"],
            "answer": answer,
        }

        if args.save_details:
            details.append(
                {
                    "id": sample["id"],
                    "question_id": sample["question_id"],
                    "dataset": sample["dataset"],
                    "category": sample["category"],
                    "answer": answer,
                    "final_scores": final_scores,
                    "routes": route_results,
                }
            )

        route_summary = {result["name"]: result["answer"] for result in route_results}
        print(
            f"[LOGPROB] id={sample['id']} dataset={sample['dataset']} "
            f"category={sample['category']} answer={answer} routes={route_summary}"
        )

        if idx % 20 == 0 or idx == len(samples):
            print(f"[INFO] processed {idx}/{len(samples)}")
            save_json(output_json, results)
            if args.save_details:
                save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)

    save_json(output_json, results)
    if args.save_details:
        save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)
    print(f"[DONE] Wrote logprob-fused predictions to: {output_json}")


if __name__ == "__main__":
    main()
