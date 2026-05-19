#!/usr/bin/env python3
"""Replace answers in a base prediction JSON with override rows matched by id."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply hard-sample prediction overrides by id.")
    parser.add_argument("--base", required=True, help="Base full prediction JSON.")
    parser.add_argument("--override", required=True, help="Prediction JSON containing replacement rows.")
    parser.add_argument("-o", "--output", required=True)
    return parser.parse_args()


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    base_rows = load_json(args.base)
    override_rows = load_json(args.override)
    override_by_id = {row["id"]: row for row in override_rows if isinstance(row, dict) and isinstance(row.get("id"), int)}

    replaced = 0
    output = []
    for row in base_rows:
        row_id = row.get("id")
        if row_id in override_by_id and override_by_id[row_id].get("answer"):
            new_row = dict(row)
            new_row["answer"] = override_by_id[row_id]["answer"]
            if override_by_id[row_id].get("question_id"):
                new_row["question_id"] = override_by_id[row_id]["question_id"]
            output.append(new_row)
            replaced += 1
        else:
            output.append(row)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"[DONE] replaced {replaced} rows; wrote {out_path}")


if __name__ == "__main__":
    main()
