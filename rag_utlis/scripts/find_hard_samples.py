#!/usr/bin/env python3
"""Find hard EgoCross samples from TTA/logprob detail files."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CHOICES = {"A", "B", "C", "D"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select hard samples from a TTA details JSON.")
    parser.add_argument("details_json", help="Path to predictions*.details.json")
    parser.add_argument("-o", "--output", default="hard_sample_ids.json")
    parser.add_argument("--report", default="", help="Optional detailed report JSON path.")
    parser.add_argument("--margin-threshold", type=float, default=0.10)
    parser.add_argument("--require-disagreement", action="store_true", help="Only keep samples with route/option disagreement.")
    parser.add_argument("--use-option-tta-disagreement", action="store_true", help="Also treat option-order TTA disagreement as a hard-sample signal.")
    return parser.parse_args()


def top_margin(scores: dict[str, float]) -> float | None:
    vals = [float(scores[k]) for k in CHOICES if k in scores]
    if len(vals) < 2:
        return None
    vals.sort(reverse=True)
    return vals[0] - vals[1]


def route_answers(row: dict[str, Any]) -> list[str]:
    answers = []
    for route in row.get("routes", []):
        answer = route.get("answer")
        if answer in CHOICES:
            answers.append(answer)
    return answers


def option_tta_answers(row: dict[str, Any]) -> list[str]:
    answers = []
    for route in row.get("routes", []):
        for item in route.get("option_tta_results", []):
            answer = item.get("mapped_answer")
            if answer in CHOICES:
                answers.append(answer)
    return answers


def global_answer(row: dict[str, Any]) -> str:
    for route in row.get("routes", []):
        if route.get("name") == "global_uniform":
            return route.get("answer", "")
    return ""


def hard_reasons(row: dict[str, Any], margin_threshold: float, use_option_tta_disagreement: bool) -> list[str]:
    reasons = []
    answers = route_answers(row)
    if len(set(answers)) > 1:
        reasons.append("route_disagreement")

    if use_option_tta_disagreement:
        option_answers = option_tta_answers(row)
        if len(set(option_answers)) > 1:
            reasons.append("option_tta_disagreement")

    margin = top_margin(row.get("final_scores", {}))
    if margin is not None and margin <= margin_threshold:
        reasons.append(f"low_margin:{margin:.4f}")

    g_answer = global_answer(row)
    if g_answer in CHOICES and row.get("answer") in CHOICES and g_answer != row.get("answer"):
        reasons.append("final_differs_from_global")

    return reasons


def main() -> None:
    args = parse_args()
    details_path = Path(args.details_json)
    with details_path.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"{details_path} must contain a JSON list.")

    hard_rows = []
    reason_counter = Counter()
    dataset_stats = defaultdict(lambda: [0, 0])
    category_stats = defaultdict(lambda: [0, 0])

    for row in rows:
        reasons = hard_reasons(row, args.margin_threshold, args.use_option_tta_disagreement)
        if args.require_disagreement and not any("disagreement" in reason for reason in reasons):
            reasons = []
        dataset = row.get("dataset", "")
        category = row.get("category", "")
        dataset_stats[dataset][0] += 1
        category_stats[category][0] += 1
        if reasons:
            for reason in reasons:
                reason_counter[reason.split(":", 1)[0]] += 1
            hard_rows.append(
                {
                    "id": row.get("id"),
                    "question_id": row.get("question_id", ""),
                    "dataset": dataset,
                    "category": category,
                    "answer": row.get("answer", ""),
                    "global_answer": global_answer(row),
                    "margin": top_margin(row.get("final_scores", {})),
                    "reasons": reasons,
                    "route_answers": {route.get("name"): route.get("answer") for route in row.get("routes", [])},
                }
            )
            dataset_stats[dataset][1] += 1
            category_stats[category][1] += 1

    hard_ids = [row["id"] for row in hard_rows if isinstance(row.get("id"), int)]
    output = {
        "source": str(details_path),
        "margin_threshold": args.margin_threshold,
        "hard_ids": hard_ids,
        "count": len(hard_ids),
        "total": len(rows),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    if args.report:
        report = {
            **output,
            "reason_counts": dict(reason_counter),
            "dataset_stats": {k: {"total": v[0], "hard": v[1]} for k, v in dataset_stats.items()},
            "category_stats": {k: {"total": v[0], "hard": v[1]} for k, v in category_stats.items()},
            "hard_samples": hard_rows,
        }
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[DONE] hard samples: {len(hard_ids)}/{len(rows)}")
    print(f"[DONE] wrote ids to: {out_path}")
    if args.report:
        print(f"[DONE] wrote report to: {args.report}")


if __name__ == "__main__":
    main()
