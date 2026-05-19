#!/usr/bin/env python3
"""Domain-routed temporal TTA inference with A/B/C/D logprob fusion."""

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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inference_tta_logprob import (  # noqa: E402
    aggregate_scores,
    build_routes,
    choice_token_ids,
    load_existing_results,
    load_id_filter,
    load_question_id_fallbacks,
    load_vl_model,
    merge_weights,
    normalize_sample,
    parse_option_permutations,
    save_json,
    score_route,
    valid_answer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EgoCross TTA/logprob inference with domain-specific models.")
    parser.add_argument("models_base", nargs="?", default="/share/home/group5/workspace_egocross/output/sweep/epoch_10")
    parser.add_argument("input_json", nargs="?", default="/share/home/group5/workspace_egocross/EgoCross_test/test.json")
    parser.add_argument("output_json", nargs="?", default="/share/home/group5/workspace_egocross/predictions_tta_logprob_domain_epoch10.json")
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
    )
    parser.add_argument("--weights-json", default=os.environ.get("ROUTE_WEIGHTS_JSON", ""))
    default_option_perms = "ABCD,BADC,CDAB,DCBA" if os.environ.get("OPTION_TTA", "0") == "1" else "ABCD"
    parser.add_argument("--option-tta-perms", default=os.environ.get("OPTION_TTA_PERMS", default_option_perms))
    parser.add_argument(
        "--save-details",
        action="store_true",
        default=os.environ.get("LOGPROB_SAVE_DETAILS", "0") == "1",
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


def build_domain_model_dirs(models_base: Path) -> dict[str, Path]:
    domain_dirs = {
        "animal": models_base / "animal",
        "industry": models_base / "industry",
        "surgery": models_base / "surgery",
        "xsports": models_base / "xsports",
    }
    missing = [f"{domain}={path}" for domain, path in domain_dirs.items() if not path.is_dir()]
    if missing:
        raise FileNotFoundError("Missing domain model directories: " + ", ".join(missing))
    return domain_dirs


def main() -> None:
    args = parse_args()
    models_base = Path(args.models_base)
    input_json = Path(args.input_json)
    output_json = Path(args.output_json)
    weights = merge_weights(args.weights_json)
    option_permutations = parse_option_permutations(args.option_tta_perms)
    domain_model_dirs = build_domain_model_dirs(models_base)

    if not input_json.is_file():
        raise FileNotFoundError(f"Input JSON not found: {input_json}")

    print(f"[INFO] models_base: {models_base}")
    print(f"[INFO] domain model dirs: {domain_model_dirs}")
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
    results: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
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

    active_domain = ""
    model = None
    processor = None
    token_ids = None

    for idx, sample in enumerate(samples, start=1):
        if valid_answer(results[idx - 1].get("answer")):
            if idx % 20 == 0 or idx == len(samples):
                print(f"[INFO] processed {idx}/{len(samples)}")
                save_json(output_json, results)
            continue

        domain = dataset_to_domain(str(sample["dataset"]))
        if domain != active_domain:
            if model is not None:
                del model
                del processor
                torch.cuda.empty_cache()

            model_dir = domain_model_dirs[domain]
            print(f"[INFO] Loading domain={domain} model from {model_dir}")
            model, processor_dir = load_vl_model(str(model_dir))
            processor = AutoProcessor.from_pretrained(processor_dir, trust_remote_code=True)
            token_ids = choice_token_ids(processor.tokenizer)
            active_domain = domain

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
                    "domain": domain,
                    "model_dir": str(domain_model_dirs[domain]),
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
                    "domain": domain,
                    "category": sample["category"],
                    "answer": answer,
                    "final_scores": final_scores,
                    "routes": route_results,
                }
            )

        route_summary = {result["name"]: result["answer"] for result in route_results}
        print(
            f"[DOMAIN-LOGPROB] id={sample['id']} dataset={sample['dataset']} "
            f"domain={domain} category={sample['category']} answer={answer} routes={route_summary}"
        )

        if idx % 20 == 0 or idx == len(samples):
            print(f"[INFO] processed {idx}/{len(samples)}")
            save_json(output_json, results)
            if args.save_details:
                save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)

    save_json(output_json, results)
    if args.save_details:
        save_json(output_json.with_suffix(output_json.suffix + ".details.json"), details)
    print(f"[DONE] Wrote domain-routed logprob predictions to: {output_json}")


if __name__ == "__main__":
    main()
