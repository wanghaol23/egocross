#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash inference_baselora.sh
#   bash inference_baselora.sh /path/to/lora_adapter_dir /path/to/EgoCross_test/test.json /path/to/output.json
#   bash inference_baselora.sh /path/to/full_model_dir /path/to/EgoCross_test/test.json /path/to/output.json
# Optional env vars:
#   CUDA_VISIBLE_DEVICES=4,5,6,7  # default in this script if not set
#   MAX_FRAMES=8                  # max frames per question
#   MAX_NEW_TOKENS=8              # generation length
#   MAX_SAMPLES=0                 # 0 means run all; >0 means only first N samples

MODELS_DIR="${1:-/share/home/group5/workspace_egocross/output/merged_qwen3vl_4b_v2}"
TEST_JSON="${2:-/share/home/group5/workspace_egocross/EgoCross_test/test.json}"
OUTPUT_JSON="${3:-/share/home/group5/workspace_egocross/predictions_v2.json}"
WORKSPACE_ROOT="/share/home/group5/workspace_egocross"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"

MAX_FRAMES="${MAX_FRAMES:-24}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

echo "[INFO] models_dir: ${MODELS_DIR}"
echo "[INFO] test_json:   ${TEST_JSON}"
echo "[INFO] output_json: ${OUTPUT_JSON}"
echo "[INFO] cuda_visible_devices: ${CUDA_VISIBLE_DEVICES}"
echo "[INFO] max_frames: ${MAX_FRAMES}"
echo "[INFO] max_new_tokens: ${MAX_NEW_TOKENS}"
echo "[INFO] max_samples: ${MAX_SAMPLES}"

python - "$MODELS_DIR" "$TEST_JSON" "$OUTPUT_JSON" "$WORKSPACE_ROOT" "$MAX_FRAMES" "$MAX_NEW_TOKENS" "$MAX_SAMPLES" <<'PY'
import json
import os
import re
import sys
from typing import Dict, List, Optional

import torch
from PIL import Image
from transformers import AutoProcessor


def _load_base_vl_model(model_dir: str):
    # Compatibility for different transformers versions.
    try:
        from transformers import Qwen3VLForConditionalGeneration

        return Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )
    except Exception:
        from transformers import Qwen2_5_VLForConditionalGeneration

        return Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )


def load_vl_model(model_dir: str):
    """Load either a full VL model directory or a LoRA adapter directory."""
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
    # Merge for stable and faster inference path.
    model = model.merge_and_unload()
    return model, model_dir


def extract_choice_letter(text: str) -> str:
    if not text:
        return ""
    
    # 移除 <think>...</think> 思维链的内容，防止被冠词 "a" / "A" 干扰
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    
    t = text.strip().upper()
    
    # 提取最后的选项
    m = re.findall(r"\b([ABCD])\b", t)
    if m:
        return m[-1]
    m = re.findall(r"([ABCD])", t)
    return m[-1] if m else ""


def resolve_image_path(raw_path: str, workspace_root: str, test_json_path: str) -> str:
    # 1) Original path valid.
    if os.path.exists(raw_path):
        return raw_path

    # 2) Replace external prefix and keep suffix from EgoCross_test.
    marker = "EgoCross_test/"
    if marker in raw_path:
        suffix = raw_path.split(marker, 1)[1]
        candidate = os.path.join(workspace_root, "EgoCross_test", suffix)
        if os.path.exists(candidate):
            return candidate

    # 3) Rebuild from egocross_testbed suffix.
    marker2 = "egocross_testbed/"
    if marker2 in raw_path:
        suffix = raw_path.split(marker2, 1)[1]
        candidate = os.path.join(os.path.dirname(test_json_path), "egocross_testbed", suffix)
        if os.path.exists(candidate):
            return candidate

    return raw_path


def sample_frames(paths: List[str], max_frames: int) -> List[str]:
    if max_frames <= 0 or len(paths) <= max_frames:
        return paths
    if max_frames == 1:
        return [paths[len(paths) // 2]]
    step = (len(paths) - 1) / float(max_frames - 1)
    idxs = [round(i * step) for i in range(max_frames)]
    return [paths[i] for i in idxs]


def build_user_text(question: str, options: List[str]) -> str:
    opts = "\n".join(options)
    return (
        "You are solving a multiple-choice question from egocentric video frames. "
        "Return ONLY one letter from {A, B, C, D}.\n\n"
        f"Question: {question}\n"
        f"Options:\n{opts}\n"
        "Answer:"
    )


def save_results(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def load_existing_results(path: str) -> Dict[int, dict]:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            rows = json.load(f)
    except Exception as exc:
        print(f"[WARN] Failed to read existing output {path}: {exc}")
        return {}

    if not isinstance(rows, list):
        print(f"[WARN] Existing output {path} is not a JSON list, ignoring it.")
        return {}

    existing = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_id = row.get("id")
        if isinstance(row_id, int):
            existing[row_id] = row
    return existing


def load_question_id_fallbacks(output_json_path: str, workspace_root: str) -> Dict[int, str]:
    candidates = [
        os.path.join(workspace_root, "predictions.json"),
        os.path.join(os.path.dirname(output_json_path), "predictions.json"),
    ]
    fallbacks: Dict[int, str] = {}
    seen = set()

    for candidate in candidates:
        if candidate in seen or not os.path.isfile(candidate):
            continue
        seen.add(candidate)
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                rows = json.load(f)
        except Exception as exc:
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
                fallbacks[row_id] = question_id

    return fallbacks


def get_question_id(item: dict, fallback_map: Dict[int, str]) -> str:
    item_id = item.get("id")
    explicit_question_id = item.get("question_id")
    if isinstance(explicit_question_id, str) and explicit_question_id.strip():
        return explicit_question_id.strip()

    fallback_question_id = fallback_map.get(item_id)
    if isinstance(fallback_question_id, str) and fallback_question_id.strip():
        return fallback_question_id.strip()

    if item_id is not None:
        return str(item_id)

    return ""


def normalize_answer(answer: str) -> str:
    return extract_choice_letter(answer or "")


def is_completed_prediction(row: Optional[dict], dataset: str) -> bool:
    if not isinstance(row, dict):
        return False
    if row.get("dataset") != dataset:
        return False
    return bool(normalize_answer(row.get("answer", "")))


def main():
    models_dir, test_json_path, output_json_path, workspace_root, max_frames_str, max_new_tokens_str, max_samples_str = sys.argv[1:8]
    max_frames = max(1, int(max_frames_str))
    max_new_tokens = max(1, int(max_new_tokens_str))
    max_samples = max(0, int(max_samples_str))

    if not os.path.isdir(models_dir):
        raise FileNotFoundError(f"Model directory not found: {models_dir}")

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True

    with open(test_json_path, "r", encoding="utf-8") as f:
        samples = json.load(f)
    if max_samples > 0:
        samples = samples[:max_samples]

    existing_results = load_existing_results(output_json_path)
    question_id_fallbacks = load_question_id_fallbacks(output_json_path, workspace_root)
    results: List[dict] = []
    resume_hits = 0

    for item in samples:
        item_id = item.get("id")
        dataset = item.get("dataset", "")
        existing_row = existing_results.get(item_id) if isinstance(item_id, int) else None
        question_id = get_question_id(item, question_id_fallbacks)

        if is_completed_prediction(existing_row, dataset):
            row = dict(existing_row)
            row["id"] = item_id
            row["dataset"] = dataset
            row["answer"] = normalize_answer(row.get("answer", ""))
            row["question_id"] = row.get("question_id") or question_id
            results.append(row)
            resume_hits += 1
        else:
            results.append(
                {
                    "id": item_id,
                    "question_id": question_id,
                    "dataset": dataset,
                    "answer": "",
                }
            )

    if resume_hits:
        print(f"[INFO] Resuming from existing output: {resume_hits} completed samples will be reused")
    if results:
        save_results(output_json_path, results)

    print(f"[INFO] Loading single model for all datasets from {models_dir}")
    model, processor_dir = load_vl_model(models_dir)
    processor = AutoProcessor.from_pretrained(processor_dir, trust_remote_code=True)

    for idx, item in enumerate(samples, start=1):
        if normalize_answer(results[idx - 1].get("answer", "")):
            if idx % 20 == 0 or idx == len(samples):
                print(f"[INFO] processed {idx}/{len(samples)}")
                save_results(output_json_path, results)
            continue

        dataset = item.get("dataset", "")
        question = item.get("question_text", "")
        options = item.get("options", [])
        image_paths = [resolve_image_path(p, workspace_root, test_json_path) for p in item.get("video_path", [])]
        image_paths = [p for p in image_paths if os.path.exists(p)]
        image_paths = sample_frames(image_paths, max_frames)

        pred_letter = ""
        pred_text = ""
        error = ""

        if not image_paths:
            error = "No valid frames found"
        else:
            # OOM-safe retries: progressively reduce frame count for hard samples.
            trial_counts = []
            n = len(image_paths)
            while n >= 1:
                trial_counts.append(n)
                n = n // 2
                if n == trial_counts[-1]:
                    break

            success = False
            for n_try in trial_counts:
                try_paths = sample_frames(image_paths, n_try)
                pil_images = []
                try:
                    pil_images = [Image.open(p).convert("RGB") for p in try_paths]
                    messages = [
                        {
                            "role": "user",
                            "content": ([{"type": "image", "image": im} for im in pil_images] + [{"type": "text", "text": build_user_text(question, options)}]),
                        }
                    ]
                    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[prompt], images=pil_images, return_tensors="pt")
                    device = next(model.parameters()).device
                    inputs = {k: v.to(device) for k, v in inputs.items()}

                    with torch.inference_mode():
                        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

                    input_len = inputs["input_ids"].shape[1]
                    output_ids = generated[:, input_len:]
                    pred_text = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
                    pred_letter = extract_choice_letter(pred_text)
                    # 屏蔽了命令行思维链和答案的调试打印
                    # print(f"[RAW] id={item.get('id')} question_id={get_question_id(item, question_id_fallbacks)} dataset={dataset} output={pred_text}")
                    success = True
                    break
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    error = f"OOM at {n_try} frames"
                finally:
                    for im in pil_images:
                        im.close()

            if not success and not error:
                error = "Inference failed"

        results[idx - 1] = {
            "id": item.get("id"),
            "question_id": get_question_id(item, question_id_fallbacks),
            "dataset": dataset,
            "answer": pred_letter,
        }

        if idx % 20 == 0 or idx == len(samples):
            print(f"[INFO] processed {idx}/{len(samples)}")
            save_results(output_json_path, results)

    save_results(output_json_path, results)
    print(f"[DONE] Wrote predictions to: {output_json_path}")


if __name__ == "__main__":
    main()
PY
