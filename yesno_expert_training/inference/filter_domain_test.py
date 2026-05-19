#!/usr/bin/env python3
"""Filter an EgoCross test JSON to one domain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DOMAIN_DATASETS = {
    "animal": {"EgoPet", "animal"},
    "industry": {"ENIGMA", "industry"},
    "xsports": {"ExtrameSportFPV", "xsports"},
    "surgery": {"CholecTrack20", "EgoSurgery", "surgery"},
}


def parse_csv(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def sample_dataset(sample: dict[str, Any]) -> str:
    return str(sample.get("dataset", "")).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a domain-only EgoCross test JSON.")
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--domain", required=True, choices=sorted(DOMAIN_DATASETS))
    parser.add_argument(
        "--dataset-names",
        default="",
        help="Comma-separated dataset names to keep. Overrides the built-in domain mapping when set.",
    )
    args = parser.parse_args()

    input_json = Path(args.input_json)
    output_json = Path(args.output_json)
    keep_names = parse_csv(args.dataset_names) if args.dataset_names else DOMAIN_DATASETS[args.domain]

    with input_json.open("r", encoding="utf-8") as f:
        samples = json.load(f)
    if not isinstance(samples, list):
        raise TypeError(f"Expected a JSON list in {input_json}")

    filtered = [sample for sample in samples if sample_dataset(sample) in keep_names]
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(filtered, f, ensure_ascii=False, indent=2)

    print(
        f"[FILTER] domain={args.domain} datasets={','.join(sorted(keep_names))} "
        f"kept={len(filtered)} total={len(samples)} output={output_json}"
    )
    if not filtered:
        raise RuntimeError(f"No samples matched domain={args.domain} datasets={sorted(keep_names)}")


if __name__ == "__main__":
    main()
