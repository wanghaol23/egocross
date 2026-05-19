#!/usr/bin/env python3
"""Shared helpers for the Yes/No + RAG training and inference line."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
INFERENCE_DIR = WORKSPACE_ROOT / "inference"


def _find_rag_module_root() -> Path:
    candidates = [
        WORKSPACE_ROOT,
        WORKSPACE_ROOT / "rag_utlis",
        WORKSPACE_ROOT / "workspace_egocross",
    ]
    for root in candidates:
        if (root / "egocross_candidate_ranking.py").is_file():
            return root
    raise FileNotFoundError(
        "Could not find egocross_candidate_ranking.py in root, rag_utlis/, or workspace_egocross/"
    )


RAG_MODULE_ROOT = _find_rag_module_root()
if str(RAG_MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(RAG_MODULE_ROOT))
if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

from egocross_candidate_ranking import (  # noqa: E402
    classify_question,
    get_industry_memory_for_sample,
    get_question_type_for_sample,
    get_visual_notes_for_sample,
    industry_memory_to_text,
    load_industry_memory_cache,
    load_question_type_cache,
    load_visual_notes_cache,
    select_frames_by_question_type,
    visual_notes_to_text,
)
from inference_tta_logprob import sample_uniform  # noqa: E402


def default_cache_path(*parts: str) -> str:
    candidates = [
        WORKSPACE_ROOT.joinpath("cache", *parts),
        WORKSPACE_ROOT.joinpath("rag_utlis", "cache", *parts),
        WORKSPACE_ROOT.joinpath("workspace_egocross", "cache", *parts),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(candidates[-1])


def enrich_sample_with_rag(
    sample: dict[str, Any],
    question_type_cache: dict[str, Any],
    visual_notes_cache: dict[str, Any],
    industry_memory_cache: dict[str, Any],
) -> dict[str, Any]:
    qtype, source = get_question_type_for_sample(question_type_cache, sample)
    if not qtype:
        qtype = classify_question(sample["question"])
        source = "regex"
    sample["question_type"] = qtype
    sample["question_type_source"] = source
    sample["visual_notes"] = get_visual_notes_for_sample(visual_notes_cache, sample)
    sample["industry_memory"] = get_industry_memory_for_sample(industry_memory_cache, sample)
    return sample


def load_rag_caches(
    question_type_cache_path: str,
    visual_notes_cache_path: str,
    industry_memory_cache_path: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    qtype_cache = load_question_type_cache(question_type_cache_path)
    notes_cache = load_visual_notes_cache(visual_notes_cache_path)
    memory_cache = load_industry_memory_cache(industry_memory_cache_path)
    return qtype_cache, notes_cache, memory_cache


def build_yesno_rag_question(
    question: str,
    option_text: str,
    question_type: str | None = None,
    visual_notes: Any | None = None,
    industry_memory: Any | None = None,
    prompt_mode: str = "enhanced",
) -> str:
    mode = str(prompt_mode or "enhanced").strip().lower()
    qtype = question_type or classify_question(question)

    blocks = ["You are given chronologically ordered egocentric video frames."]
    if industry_memory:
        blocks[0] = "You are given chronologically ordered egocentric video frames from an industrial assembly scenario."

    if mode in {"type", "notes", "memory", "enhanced"}:
        blocks.append(f"Question type: {qtype}")

    if mode in {"notes", "enhanced"} and visual_notes:
        notes_text = visual_notes_to_text(visual_notes)
        if notes_text:
            blocks.append(
                "Auxiliary visual notes, which may be noisy:\n"
                f"{notes_text}\n\n"
                "Use the original video frames as the primary evidence. The notes are only auxiliary."
            )

    if mode in {"memory", "enhanced"} and industry_memory:
        memory_text = industry_memory_to_text(industry_memory)
        if memory_text:
            blocks.append(
                "Industry scene/task memory, which may be noisy:\n"
                f"{memory_text}\n\n"
                "Use the original video frames as the primary evidence. The memory is only auxiliary."
            )

    blocks.append(f"Question:\n{question}")
    blocks.append(f"Candidate answer:\n{option_text}")
    blocks.append("Is the candidate answer correct according to the video?\nAnswer only Yes or No.\nAnswer:")
    return "\n\n".join(blocks)


def select_rag_frame_paths(
    sample: dict[str, Any],
    max_frames: int,
    global_frames: int,
    detail_frames: int,
    temporal_frames: int,
    prediction_frames: int,
) -> list[str]:
    qtype = sample.get("question_type") or classify_question(sample["question"])
    frame_paths = list(sample.get("image_paths", []))
    if not frame_paths:
        return []

    use_type_aware = any(value > 0 for value in (global_frames, detail_frames, temporal_frames, prediction_frames))
    if not use_type_aware:
        return sample_uniform(frame_paths, max_frames)

    return select_frames_by_question_type(
        frame_paths,
        qtype,
        global_frames=global_frames if global_frames > 0 else max_frames,
        detail_frames=detail_frames if detail_frames > 0 else max_frames,
        temporal_frames=temporal_frames if temporal_frames > 0 else max_frames,
        prediction_frames=prediction_frames if prediction_frames > 0 else max_frames,
    )
