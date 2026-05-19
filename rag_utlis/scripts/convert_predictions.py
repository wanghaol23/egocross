#!/usr/bin/env python3
import json
import argparse
import re
from pathlib import Path


def slugify(s: str) -> str:
    s = s or ''
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-+", "-", s)
    s = s.strip('-')
    return s or 'q'


def normalize_answer(a):
    if a is None:
        return ""
    if isinstance(a, (list, tuple)):
        return a[0] if a else ""
    if isinstance(a, dict):
        for k in ('prediction','prediction_label','answer','pred','raw_output'):
            if k in a:
                return a[k]
        if len(a) == 1:
            return next(iter(a.values()))
        return ""
    return a


def convert_list(entries):
    out = []
    for i, e in enumerate(entries, start=1):
        # try to find answer
        ans = None
        for k in ('prediction','raw_output','answer','pred'):
            if isinstance(e, dict) and k in e:
                ans = e[k]
                break
        if ans is None and isinstance(e, (str, int)):
            ans = e

        dataset = (e.get('dataset') if isinstance(e, dict) else '') or ''
        orig_id = (e.get('id') if isinstance(e, dict) else None)
        # build question_id when missing
        qpart = None
        if isinstance(e, dict):
            qpart = e.get('question_id') or e.get('question_type') or e.get('question_text')
        if qpart is None:
            qpart = f"{dataset}-{orig_id or i}"
        qslug = slugify(str(qpart))
        qid = f"{dataset}_ITEM{orig_id or i}_{qslug}" if dataset else f"ITEM{orig_id or i}_{qslug}"

        out.append({
            "id": i,
            "question_id": qid,
            "dataset": dataset,
            "answer": normalize_answer(ans)
        })
    return out


def main():
    parser = argparse.ArgumentParser(description='Convert predictions to simplified format')
    parser.add_argument('--input', '-i', default='predictions.json', help='input JSON file')
    parser.add_argument('--output', '-o', default='predictions_converted.json', help='output JSON file')
    parser.add_argument('--inplace', action='store_true', help='overwrite input file')
    args = parser.parse_args()

    p = Path(args.input)
    if not p.exists():
        raise SystemExit(f"Input file not found: {args.input}")

    data = json.loads(p.read_text())

    if isinstance(data, list):
        out = convert_list(data)
    elif isinstance(data, dict):
        # dict: assume mapping question_id -> answer or nested dicts
        entries = []
        for k, v in data.items():
            entries.append({"question_id": k, "answer": v})
        out = []
        for i, e in enumerate(entries, start=1):
            qid = e.get('question_id')
            dataset = qid.split('_', 1)[0] if isinstance(qid, str) and '_' in qid else ''
            out.append({"id": i, "question_id": qid, "dataset": dataset, "answer": normalize_answer(e.get('answer'))})
    else:
        raise SystemExit('Unsupported JSON structure: expected list or dict')

    out_path = args.input if args.inplace else args.output
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f'Wrote {len(out)} entries to {out_path}')


if __name__ == '__main__':
    main()
