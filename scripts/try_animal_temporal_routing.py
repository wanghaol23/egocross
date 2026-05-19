#!/usr/bin/env python3
"""Create quick Animal temporal-routing prediction variants.

This is intentionally inference-free: it combines existing Animal prediction
files so we can cheaply test whether question-type routing is worth pursuing.
Non-temporal Animal rows use the base Animal prediction. Temporal localization
rows can be replaced by a candidate model or by a majority vote.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path("/share/home/group5/workspace_egocross")


DEFAULT_BASE_CANDIDATES = [
    WORKSPACE_ROOT / "output/yesno_animal_near_best_sweep/20260507_153718/w1_r16_e5_qv_kl002/animal_predictions.json",
    WORKSPACE_ROOT / "output/yesno_animal_r8_qvo_mid/20260510_185542/epoch_3/animal_best_qv_listwise/animal_predictions.json",
]

DEFAULT_CANDIDATES = {
    "qv8_pair_e2": WORKSPACE_ROOT / "output/yesno_animal_r8_qv_pairm1/20260510_164920/epoch_2/animal_r8a16_qv_pairm1/animal_predictions.json",
    "qv8_pair_e3": WORKSPACE_ROOT / "output/yesno_animal_r8_qv_pairm1/20260510_164920/epoch_3/animal_r8a16_qv_pairm1/animal_predictions.json",
    "qvo16_pair_e2": WORKSPACE_ROOT / "output/yesno_animal_r8_qvo_mid/20260510_174248/epoch_2/animal_r8a16_qvo_mid_pairm1/animal_predictions.json",
    "qvo16_pair_e3": WORKSPACE_ROOT / "output/yesno_animal_r8_qvo_mid/20260510_174248/epoch_3/animal_r8a16_qvo_mid_pairm1/animal_predictions.json",
    "qvo32_pair_e3": WORKSPACE_ROOT / "output/yesno_animal_r8_qvo/20260510_153402/epoch_3/animal_r8a16_qvo_pairwise/animal_predictions.json",
    "best_qv_e3": WORKSPACE_ROOT / "output/yesno_animal_r8_qvo_mid/20260510_185542/epoch_3/animal_best_qv_listwise/animal_predictions.json",
    "best_qv_e4": WORKSPACE_ROOT / "output/yesno_animal_r8_qvo_mid/20260510_185542/epoch_4/animal_best_qv_listwise/animal_predictions.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Animal temporal-routing prediction variants.")
    parser.add_argument(
        "--input-json",
        default=str(WORKSPACE_ROOT / "EgoCross_test/egocross_testbed/test.json"),
        help="Full EgoCross test JSON with question_type metadata.",
    )
    parser.add_argument(
        "--fallback",
        default=str(WORKSPACE_ROOT / "predictions_yesno_listwise_experts.json"),
        help="Full prediction JSON used for non-Animal rows.",
    )
    parser.add_argument(
        "--base-animal",
        default="",
        help="Base Animal-only predictions. Defaults to the first available known best file.",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Candidate Animal-only predictions to try for temporal rows. Can be repeated.",
    )
    parser.add_argument(
        "--output-root",
        default=str(WORKSPACE_ROOT / "output/animal_temporal_route_try" / datetime.now().strftime("%Y%m%d_%H%M%S")),
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def prediction_map(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(row["id"]): row for row in rows if isinstance(row.get("id"), int) and row.get("answer")}


def choose_default_base() -> Path:
    for path in DEFAULT_BASE_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError("No default base Animal prediction file found.")


def parse_candidate_items(raw_items: list[str], base_path: Path) -> dict[str, Path]:
    if raw_items:
        parsed: dict[str, Path] = {}
        for raw in raw_items:
            if "=" not in raw:
                raise ValueError(f"Expected NAME=PATH for --candidate, got: {raw}")
            name, value = raw.split("=", 1)
            parsed[name.strip()] = Path(value).expanduser()
        return parsed

    parsed = {}
    for name, path in DEFAULT_CANDIDATES.items():
        if path.is_file() and path.resolve() != base_path.resolve():
            parsed[name] = path
    return parsed


def animal_ids_by_type(test_rows: list[dict[str, Any]]) -> tuple[set[int], set[int]]:
    animal_ids: set[int] = set()
    temporal_ids: set[int] = set()
    for idx, row in enumerate(test_rows, start=1):
        if str(row.get("dataset", "")) not in {"EgoPet", "animal"}:
            continue
        row_id = row.get("id", idx)
        if not isinstance(row_id, int):
            row_id = idx
        animal_ids.add(row_id)
        if str(row.get("question_type", "")) == "interaction temporal localization":
            temporal_ids.add(row_id)
    return animal_ids, temporal_ids


def build_outputs(
    fallback_rows: list[dict[str, Any]],
    animal_ids: set[int],
    temporal_ids: set[int],
    base_by_id: dict[int, dict[str, Any]],
    override_by_id: dict[int, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    override_by_id = override_by_id or {}
    full_rows: list[dict[str, Any]] = []
    animal_rows: list[dict[str, Any]] = []
    temporal_changed = 0

    for row in fallback_rows:
        row_id = row.get("id")
        new_row = dict(row)
        if isinstance(row_id, int) and row_id in animal_ids:
            source = base_by_id.get(row_id)
            if row_id in temporal_ids and row_id in override_by_id:
                source = override_by_id[row_id]
                if base_by_id.get(row_id, {}).get("answer") != source.get("answer"):
                    temporal_changed += 1
            if source and source.get("answer"):
                new_row["answer"] = source["answer"]
                if source.get("question_id"):
                    new_row["question_id"] = source["question_id"]
            animal_rows.append({"id": new_row["id"], "question_id": new_row.get("question_id"), "dataset": new_row.get("dataset"), "answer": new_row.get("answer")})
        full_rows.append(new_row)

    return full_rows, animal_rows, temporal_changed


def majority_overrides(
    temporal_ids: set[int],
    base_by_id: dict[int, dict[str, Any]],
    candidate_maps: dict[str, dict[int, dict[str, Any]]],
    include_base: bool,
) -> dict[int, dict[str, Any]]:
    overrides: dict[int, dict[str, Any]] = {}
    for row_id in temporal_ids:
        votes: list[str] = []
        if include_base and row_id in base_by_id:
            votes.append(str(base_by_id[row_id]["answer"]))
        for mapping in candidate_maps.values():
            if row_id in mapping:
                votes.append(str(mapping[row_id]["answer"]))
        if not votes:
            continue
        counts = Counter(votes)
        top_count = max(counts.values())
        winners = sorted([answer for answer, count in counts.items() if count == top_count])
        base_answer = str(base_by_id.get(row_id, {}).get("answer", ""))
        answer = base_answer if base_answer in winners else winners[0]
        source = dict(base_by_id.get(row_id, {"id": row_id}))
        source["answer"] = answer
        overrides[row_id] = source
    return overrides


def unanimous_candidate_overrides(
    temporal_ids: set[int],
    base_by_id: dict[int, dict[str, Any]],
    candidate_maps: dict[str, dict[int, dict[str, Any]]],
) -> dict[int, dict[str, Any]]:
    overrides: dict[int, dict[str, Any]] = {}
    for row_id in temporal_ids:
        answers = [str(mapping[row_id]["answer"]) for mapping in candidate_maps.values() if row_id in mapping]
        if answers and len(set(answers)) == 1:
            source = dict(base_by_id.get(row_id, {"id": row_id}))
            source["answer"] = answers[0]
            overrides[row_id] = source
    return overrides


def main() -> None:
    args = parse_args()
    input_json = Path(args.input_json)
    fallback_path = Path(args.fallback)
    base_path = Path(args.base_animal).expanduser() if args.base_animal else choose_default_base()
    output_root = Path(args.output_root)

    test_rows = load_json(input_json)
    fallback_rows = load_json(fallback_path)
    base_rows = load_json(base_path)
    animal_ids, temporal_ids = animal_ids_by_type(test_rows)
    base_by_id = prediction_map(base_rows)
    candidate_paths = parse_candidate_items(args.candidate, base_path)
    candidate_maps = {name: prediction_map(load_json(path)) for name, path in candidate_paths.items()}

    manifest = {
        "input_json": str(input_json),
        "fallback": str(fallback_path),
        "base_animal": str(base_path),
        "output_root": str(output_root),
        "animal_rows": len(animal_ids),
        "temporal_rows": len(temporal_ids),
        "candidates": {name: str(path) for name, path in candidate_paths.items()},
    }
    write_json(output_root / "manifest.json", manifest)

    variants: dict[str, dict[int, dict[str, Any]] | None] = {"base": None}
    for name, mapping in candidate_maps.items():
        variants[f"temporal_{name}"] = mapping
    variants["temporal_majority_candidates"] = majority_overrides(temporal_ids, base_by_id, candidate_maps, include_base=False)
    variants["temporal_majority_with_base"] = majority_overrides(temporal_ids, base_by_id, candidate_maps, include_base=True)
    variants["temporal_unanimous_candidates"] = unanimous_candidate_overrides(temporal_ids, base_by_id, candidate_maps)

    summary = []
    for name, overrides in variants.items():
        full_rows, animal_rows, changed = build_outputs(fallback_rows, animal_ids, temporal_ids, base_by_id, overrides)
        variant_dir = output_root / name
        write_json(variant_dir / "predictions.json", full_rows)
        write_json(variant_dir / "animal_predictions.json", animal_rows)
        answer_counts = Counter(row.get("answer") for row in animal_rows)
        summary.append({"name": name, "temporal_changed_vs_base": changed, "animal_answer_counts": dict(sorted(answer_counts.items()))})

    write_json(output_root / "summary.json", summary)
    print(f"[DONE] wrote {len(variants)} variants to {output_root}")
    print(f"[INFO] animal rows={len(animal_ids)} temporal rows={len(temporal_ids)}")
    for item in summary:
        print(f"[VARIANT] {item['name']}: temporal_changed_vs_base={item['temporal_changed_vs_base']} counts={item['animal_answer_counts']}")


if __name__ == "__main__":
    main()
