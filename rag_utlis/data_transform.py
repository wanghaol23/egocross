#!/usr/bin/env python3
"""Convert teacher-generated CoT data into domain-split reasoning SFT datasets."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "support" / "egocross" / "train_cot_qwen-vl-max-latest.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "support"

ANSWER_MARKER_RE = re.compile(
    r"(?is)^(?P<reasoning>.*?)(?:therefore\s*,?\s*the\s+final\s+answer\s+is\s*:?\s*)(?P<answer>.+?)\s*$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split a merged CoT dataset by domain and rewrite assistant outputs into reasoning format."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Path to the merged teacher CoT dataset. Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for train_{{domain}}_cot.json outputs. Default: {DEFAULT_OUTPUT_DIR}",
    )
    return parser.parse_args()


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list of samples in {path}, but got {type(data).__name__}.")

    return data


def extract_reasoning_and_answer(content: str) -> tuple[str, str]:
    content = content.strip()
    match = ANSWER_MARKER_RE.match(content)
    if not match:
        raise ValueError(f"Cannot parse final answer from assistant content: {content[-200:]}")

    reasoning = match.group("reasoning").strip()
    answer = match.group("answer").strip()
    answer = answer.rstrip("。．. ")
    return reasoning, answer


def transform_sample(sample: dict[str, Any]) -> dict[str, Any]:
    domain = sample.get("domain")
    if not domain:
        raise ValueError("Sample is missing `domain`.")

    messages = sample.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("Sample must contain at least one user message and one assistant message.")

    assistant_message = messages[-1]
    if assistant_message.get("role") != "assistant":
        raise ValueError("Last message must be an assistant message.")

    reasoning, answer = extract_reasoning_and_answer(str(assistant_message.get("content", "")))

    transformed = dict(sample)
    transformed_messages = [dict(message) for message in messages]
    transformed_messages[-1]["content"] = f"<think>\n{reasoning}\n</think>\n{answer}"
    transformed["messages"] = transformed_messages

    cot_meta = dict(transformed.get("_cot_meta", {}))
    cot_meta["reasoning_format"] = "think_tag"
    cot_meta["final_answer"] = answer
    transformed["_cot_meta"] = cot_meta
    return transformed


def split_by_domain(samples: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        transformed = transform_sample(sample)
        grouped[str(transformed["domain"])].append(transformed)
    return grouped


def write_outputs(grouped_samples: dict[str, list[dict[str, Any]]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for domain, samples in sorted(grouped_samples.items()):
        output_path = output_dir / f"train_{domain}_cot.json"
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"Wrote {len(samples)} samples to {output_path}")


def main() -> None:
    args = parse_args()
    samples = load_json(args.input)
    grouped_samples = split_by_domain(samples)
    write_outputs(grouped_samples, args.output_dir)


if __name__ == "__main__":
    main()
