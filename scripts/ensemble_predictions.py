#!/usr/bin/env python3
"""Ensemble EgoCross prediction JSON files by majority or weighted vote."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


CHOICES = {"A", "B", "C", "D"}
DEFAULT_PATTERNS = [
    "sweep_predictions/*.json",
    "sweep_all_predictions/*.json",
    "sweep_all_cot_predictions/*.json",
    "predictions_tta*.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vote multiple EgoCross prediction files into one submission JSON.")
    parser.add_argument("inputs", nargs="*", help="Prediction JSON files or glob patterns. Defaults to sweep folders.")
    parser.add_argument("-o", "--output", default="predictions_ensemble.json")
    parser.add_argument("--reference", default="EgoCross_test/test.json", help="Reference test JSON for row order and dataset.")
    parser.add_argument(
        "--weights-json",
        default=os.environ.get("ENSEMBLE_WEIGHTS_JSON", ""),
        help="Optional JSON mapping filename/path substrings to weights, e.g. '{\"cot\":1.2,\"sweep_predictions\":1.0}'.",
    )
    parser.add_argument("--save-details", action="store_true", help="Write a .details.json sidecar with per-file votes.")
    return parser.parse_args()


def extract_choice(answer: Any) -> str:
    text = str(answer or "").strip().upper()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    match = re.findall(r"\b([ABCD])\b", text)
    if match:
        return match[-1]
    match = re.findall(r"([ABCD])", text)
    return match[-1] if match else ""


def expand_inputs(inputs: list[str]) -> list[Path]:
    patterns = inputs or DEFAULT_PATTERNS
    files = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            files.extend(Path(path) for path in matches)
        else:
            files.append(Path(pattern))
    deduped = []
    seen = set()
    for path in files:
        key = str(path)
        if key not in seen and path.is_file() and not key.endswith(".details.json"):
            seen.add(key)
            deduped.append(path)
    return sorted(deduped)


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"{path} is not a JSON list")
    return [row for row in rows if isinstance(row, dict)]


def weight_for_path(path: Path, weight_rules: dict[str, float]) -> float:
    path_text = str(path)
    weight = 1.0
    for pattern, value in weight_rules.items():
        if pattern in path_text:
            weight = float(value)
    return weight


def load_question_id_fallbacks(reference: Path) -> dict[int, str]:
    candidates = [
        Path("final_perdictions.json"),
        reference.parent.parent / "final_perdictions.json",
        Path("predictions.json"),
    ]
    fallbacks: dict[int, str] = {}
    seen = set()
    for candidate in candidates:
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        try:
            rows = load_rows(candidate)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Failed to read question_id fallback file {candidate}: {exc}")
            continue
        for row in rows:
            row_id = row.get("id")
            question_id = row.get("question_id")
            if isinstance(row_id, int) and isinstance(question_id, str) and question_id.strip():
                fallbacks[row_id] = question_id.strip()
    return fallbacks


def question_id_from_rows(row_id: int, row_maps: list[dict[int, dict[str, Any]]], fallback_map: dict[int, str]) -> str:
    fallback = fallback_map.get(row_id)
    if fallback:
        return fallback
    for row_map in row_maps:
        row = row_map.get(row_id)
        qid = row.get("question_id") if row else ""
        if isinstance(qid, str) and qid.strip() and qid.strip() != str(row_id):
            return qid.strip()
    return str(row_id)


def main() -> None:
    args = parse_args()
    input_paths = expand_inputs(args.inputs)
    if not input_paths:
        raise SystemExit("No prediction files found.")

    weight_rules = json.loads(args.weights_json) if args.weights_json else {}
    reference_path = Path(args.reference)
    reference_rows = load_rows(reference_path)
    row_order = [row.get("id") for row in reference_rows if isinstance(row.get("id"), int)]
    ref_by_id = {row["id"]: row for row in reference_rows if isinstance(row.get("id"), int)}
    question_id_fallbacks = load_question_id_fallbacks(reference_path)

    loaded = []
    row_maps = []
    for path in input_paths:
        rows = load_rows(path)
        row_map = {row["id"]: row for row in rows if isinstance(row.get("id"), int)}
        row_maps.append(row_map)
        loaded.append({"path": path, "rows": row_map, "weight": weight_for_path(path, weight_rules)})

    print("[INFO] ensemble inputs:")
    for item in loaded:
        valid = sum(1 for row in item["rows"].values() if extract_choice(row.get("answer")) in CHOICES)
        print(f"  weight={item['weight']:.3f} valid={valid:4d} file={item['path']}")

    output = []
    details = []
    for row_id in row_order:
        weighted_scores = defaultdict(float)
        votes = []
        for item in loaded:
            row = item["rows"].get(row_id)
            answer = extract_choice(row.get("answer") if row else "")
            if answer not in CHOICES:
                continue
            weighted_scores[answer] += item["weight"]
            votes.append({"file": str(item["path"]), "answer": answer, "weight": item["weight"]})

        if weighted_scores:
            best_score = max(weighted_scores.values())
            tied = {answer for answer, score in weighted_scores.items() if score == best_score}
            answer = next((vote["answer"] for vote in votes if vote["answer"] in tied), "")
        else:
            answer = ""

        ref = ref_by_id[row_id]
        out_row = {
            "id": row_id,
            "question_id": question_id_from_rows(row_id, row_maps, question_id_fallbacks),
            "dataset": ref.get("dataset", ""),
            "answer": answer,
        }
        output.append(out_row)
        if args.save_details:
            details.append({**out_row, "scores": dict(weighted_scores), "votes": votes})

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    if args.save_details:
        details_path = output_path.with_suffix(output_path.suffix + ".details.json")
        with details_path.open("w", encoding="utf-8") as f:
            json.dump(details, f, ensure_ascii=False, indent=2)

    missing = sum(1 for row in output if row["answer"] not in CHOICES)
    print(f"[DONE] wrote {len(output)} rows to {output_path}; missing/invalid answers: {missing}")


if __name__ == "__main__":
    main()
