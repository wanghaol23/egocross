#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Fill question_id in predictions by matching id from a reference JSON and checking dataset consistency."
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("/share/home/group5/workspace_egocross/sweep_all_cot_predictions/predictions_cot_epoch_5.json"),
        help="Target JSON to be updated",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("/share/home/group5/workspace_egocross/sweep_all_predictions/predictions_single_epoch_5.json"),
        help="Reference JSON containing correct question_id",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail immediately when dataset mismatch is found",
    )
    args = parser.parse_args()

    target = load_json(args.target)
    reference = load_json(args.reference)

    ref_by_id = {}
    duplicate_ids = set()
    for row in reference:
        row_id = row.get("id")
        if row_id in ref_by_id:
            duplicate_ids.add(row_id)
        ref_by_id[row_id] = row

    if duplicate_ids:
        raise ValueError(f"Duplicate id(s) in reference: {sorted(duplicate_ids)}")

    total = len(target)
    filled = 0
    missing_id = 0
    dataset_mismatch = 0
    already_present = 0
    mismatch_examples = []

    for row in target:
        row_id = row.get("id")
        ref = ref_by_id.get(row_id)
        if ref is None:
            missing_id += 1
            continue

        target_dataset = row.get("dataset")
        ref_dataset = ref.get("dataset")
        if target_dataset != ref_dataset:
            dataset_mismatch += 1
            if len(mismatch_examples) < 10:
                mismatch_examples.append(
                    {
                        "id": row_id,
                        "target_dataset": target_dataset,
                        "reference_dataset": ref_dataset,
                    }
                )
            if args.strict:
                raise ValueError(
                    f"Dataset mismatch for id={row_id}: target={target_dataset}, reference={ref_dataset}"
                )
            continue

        new_qid = ref.get("question_id", "")
        old_qid = row.get("question_id", "")

        if old_qid:
            if old_qid == new_qid:
                already_present += 1
            else:
                row["question_id"] = new_qid
                filled += 1
        else:
            row["question_id"] = new_qid
            filled += 1

    save_json(args.target, target)

    print("Done: question_id fill completed.")
    print(f"target file: {args.target}")
    print(f"reference file: {args.reference}")
    print(f"total rows: {total}")
    print(f"filled/updated: {filled}")
    print(f"already correct: {already_present}")
    print(f"missing id in reference: {missing_id}")
    print(f"dataset mismatch: {dataset_mismatch}")
    if mismatch_examples:
        print("mismatch examples (up to 10):")
        for ex in mismatch_examples:
            print(ex)


if __name__ == "__main__":
    main()
