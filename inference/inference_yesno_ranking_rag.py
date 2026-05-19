#!/usr/bin/env python3
"""Yes/No ranking inference with optional RAG prompt enhancement."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import inference_yesno_ranking as base  # noqa: E402
from yesno_rag_utils import (  # noqa: E402
    build_yesno_rag_question,
    default_cache_path,
    enrich_sample_with_rag,
    load_rag_caches,
    select_rag_frame_paths,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EgoCross Yes/No ranking inference with RAG prompt enhancement.")
    parser.add_argument("models_dir", nargs="?", default="/share/home/group5/workspace_egocross/output/yesno_experts_merged_rag")
    parser.add_argument("input_json", nargs="?", default="/share/home/group5/workspace_egocross/EgoCross_test/test.json")
    parser.add_argument("output_json", nargs="?", default="/share/home/group5/workspace_egocross/predictions_yesno_listwise_experts_rag.json")
    parser.add_argument("--workspace-root", default="/share/home/group5/workspace_egocross")
    parser.add_argument("--max-samples", type=int, default=int(os.environ.get("MAX_SAMPLES", "0")))
    parser.add_argument("--id-list", default=os.environ.get("ID_LIST", ""))
    parser.add_argument("--max-frames", type=int, default=int(os.environ.get("YESNO_MAX_FRAMES", "8")))
    parser.add_argument("--detail-max-frames", type=int, default=int(os.environ.get("YESNO_DETAIL_MAX_FRAMES", "16")))
    parser.add_argument("--global-frames", type=int, default=int(os.environ.get("YESNO_GLOBAL_FRAMES", "0")))
    parser.add_argument("--detail-frames", type=int, default=int(os.environ.get("YESNO_DETAIL_FRAMES", "0")))
    parser.add_argument("--temporal-frames", type=int, default=int(os.environ.get("YESNO_TEMPORAL_FRAMES", "0")))
    parser.add_argument("--prediction-frames", type=int, default=int(os.environ.get("YESNO_PREDICTION_FRAMES", "0")))
    parser.add_argument("--prompt-mode", choices=("raw", "type", "notes", "memory", "enhanced"), default=os.environ.get("YESNO_PROMPT_MODE", "enhanced"))
    parser.add_argument("--question-type-cache", default=os.environ.get("QUESTION_TYPE_CACHE", default_cache_path("question_types_support.json")))
    parser.add_argument("--visual-notes-cache", default=os.environ.get("VN_NOTES_CACHE", ""))
    parser.add_argument("--industry-memory-cache", default=os.environ.get("INDUSTRY_MEMORY_CACHE", ""))
    parser.add_argument("--alpha", type=float, default=float(os.environ.get("YESNO_ALPHA", "0.5")))
    parser.add_argument("--no-text-prior", action="store_true", default=os.environ.get("YESNO_TEXT_PRIOR", "1") == "0")
    parser.add_argument("--yes-candidates", default=os.environ.get("YESNO_YES_CANDIDATES", base.DEFAULT_YES_CANDIDATES))
    parser.add_argument("--no-candidates", default=os.environ.get("YESNO_NO_CANDIDATES", base.DEFAULT_NO_CANDIDATES))
    parser.add_argument("--score-mode", choices=("next-token", "completion"), default=os.environ.get("YESNO_SCORE_MODE", "next-token"))
    parser.add_argument("--save-details", action="store_true", default=os.environ.get("YESNO_SAVE_DETAILS", "0") == "1")
    return parser.parse_args()


def score_sample(
    model: Any,
    processor: Any,
    sample: dict[str, Any],
    args: argparse.Namespace,
    yes_candidates: list[str],
    no_candidates: list[str],
    yes_token_ids: list[int],
    no_token_ids: list[int],
) -> tuple[str, dict[str, Any]]:
    option_texts = base.get_option_texts(sample["options"])
    planned_frame_paths = select_rag_frame_paths(
        sample,
        max_frames=args.max_frames,
        global_frames=args.global_frames,
        detail_frames=args.detail_frames if args.detail_frames > 0 else args.detail_max_frames,
        temporal_frames=args.temporal_frames,
        prediction_frames=args.prediction_frames,
    )
    if not planned_frame_paths:
        return "", {"scores": {}, "options": {}, "error": "No resolved image paths"}

    trial_counts: list[int] = []
    n = len(planned_frame_paths)
    while n >= 1:
        trial_counts.append(n)
        next_n = n // 2
        if next_n == n:
            break
        n = next_n

    last_error = ""
    for n_try in trial_counts:
        images: list[Any] = []
        try:
            chosen_paths = planned_frame_paths if n_try >= len(planned_frame_paths) else base.sample_uniform(planned_frame_paths, n_try)
            images = base.open_images(chosen_paths)
            per_option: dict[str, Any] = {}
            final_scores: dict[str, float] = {}

            for letter in base.CHOICES:
                option_text = option_texts[letter]
                prompt_text = build_yesno_rag_question(
                    sample["question"],
                    option_text,
                    question_type=sample.get("question_type"),
                    visual_notes=sample.get("visual_notes"),
                    industry_memory=sample.get("industry_memory"),
                    prompt_mode=args.prompt_mode,
                )
                prompt = base.build_chat_prompt(processor, prompt_text, images)
                if args.score_mode == "next-token":
                    video_result = base.yesno_next_token_score_from_prompt(model, processor, prompt, images, yes_token_ids, no_token_ids)
                else:
                    video_result = base.yesno_score_from_prompt(model, processor, prompt, images, yes_candidates, no_candidates)

                if args.no_text_prior:
                    text_result = {"score": 0.0, "yes_logprob": 0.0, "no_logprob": 0.0}
                    text_error = ""
                else:
                    text_result, text_error = base.score_option_text_only(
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
                    "frame_count": len(chosen_paths),
                    "text_error": text_error,
                }
            answer = max(base.CHOICES, key=lambda letter: final_scores[letter])
            return answer, {
                "scores": final_scores,
                "options": per_option,
                "frame_count": len(chosen_paths),
                "question_type": sample.get("question_type"),
                "question_type_source": sample.get("question_type_source"),
                "prompt_mode": args.prompt_mode,
                "visual_notes": sample.get("visual_notes"),
                "industry_memory": sample.get("industry_memory"),
            }
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            last_error = f"OOM at {n_try} frames"
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            break
        finally:
            for image in images:
                image.close()

    return "", {"scores": {}, "options": {}, "error": last_error}


def main() -> None:
    args = parse_args()
    model_dir = Path(args.models_dir)
    input_json = Path(args.input_json)
    output_json = Path(args.output_json)
    yes_candidates = base.parse_candidates(args.yes_candidates)
    no_candidates = base.parse_candidates(args.no_candidates)

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    if not input_json.is_file():
        raise FileNotFoundError(f"Input JSON not found: {input_json}")
    domain_model_dirs = base.build_domain_model_dirs(model_dir)

    print(f"[INFO] models_dir: {model_dir}")
    print(f"[INFO] input_json: {input_json}")
    print(f"[INFO] output_json: {output_json}")
    print(f"[INFO] prompt_mode: {args.prompt_mode}")
    print(f"[INFO] question_type_cache: {args.question_type_cache or '(none)'}")
    print(f"[INFO] visual_notes_cache: {args.visual_notes_cache or '(none)'}")
    print(f"[INFO] industry_memory_cache: {args.industry_memory_cache or '(none)'}")

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True

    with input_json.open("r", encoding="utf-8") as f:
        raw_samples = json.load(f)
    if args.max_samples > 0:
        raw_samples = raw_samples[: args.max_samples]

    id_filter = base.load_id_filter(args.id_list)
    samples = [base.normalize_sample_with_gold(raw, idx, str(input_json), args.workspace_root) for idx, raw in enumerate(raw_samples, start=1)]
    if id_filter is not None:
        samples = [sample for sample in samples if sample["id"] in id_filter]
        print(f"[INFO] Samples after id filter: {len(samples)}")

    qtype_cache, notes_cache, memory_cache = load_rag_caches(
        args.question_type_cache,
        args.visual_notes_cache,
        args.industry_memory_cache,
    )
    for sample in samples:
        enrich_sample_with_rag(sample, qtype_cache, notes_cache, memory_cache)

    question_id_fallbacks = base.load_question_id_fallbacks(args.workspace_root, output_json)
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
        domain = base.dataset_to_domain(str(sample["dataset"])) if domain_model_dirs else "single"
        selected_model_dir = domain_model_dirs[domain] if domain_model_dirs else model_dir
        if domain != active_domain:
            if model is not None:
                del model
                del processor
                torch.cuda.empty_cache()
            print(f"[INFO] Loading domain={domain} model from {selected_model_dir}")
            model, processor_dir = base.load_vl_model(str(selected_model_dir))
            processor = AutoProcessor.from_pretrained(processor_dir, trust_remote_code=True)
            model.eval()
            yes_token_ids = base.candidate_token_ids(processor, yes_candidates)
            no_token_ids = base.candidate_token_ids(processor, no_candidates)
            active_domain = domain

        answer, detail = score_sample(
            model=model,
            processor=processor,
            sample=sample,
            args=args,
            yes_candidates=yes_candidates,
            no_candidates=no_candidates,
            yes_token_ids=yes_token_ids,
            no_token_ids=no_token_ids,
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
                    "gold_answer": gold,
                    "alpha": args.alpha,
                    "text_prior": not args.no_text_prior,
                    "score_mode": args.score_mode,
                    **detail,
                }
            )

        score_summary = {letter: round(detail.get("scores", {}).get(letter, float("nan")), 4) for letter in base.CHOICES}
        if gold:
            print(
                f"[YESNO-RAG] id={sample['id']} dataset={sample['dataset']} domain={domain} "
                f"type={sample.get('question_type')} pred={answer} gold={gold} scores={score_summary}"
            )
        else:
            print(
                f"[YESNO-RAG] id={sample['id']} dataset={sample['dataset']} domain={domain} "
                f"type={sample.get('question_type')} pred={answer} scores={score_summary}"
            )

        if idx % 10 == 0 or idx == len(samples):
            base.save_json(output_json, results)
            if args.save_details:
                base.save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)
            if labeled:
                print(f"[INFO] processed {idx}/{len(samples)} support_acc={correct}/{labeled}={correct / labeled:.4f}")
            else:
                print(f"[INFO] processed {idx}/{len(samples)}")

    base.save_json(output_json, results)
    if args.save_details:
        base.save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)
    if labeled:
        print(f"[DONE] Wrote Yes/No RAG predictions to: {output_json}; support_acc={correct}/{labeled}={correct / labeled:.4f}")
    else:
        print(f"[DONE] Wrote Yes/No RAG predictions to: {output_json}")


if __name__ == "__main__":
    main()
