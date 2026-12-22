#!/usr/bin/env python3
"""Download and materialize the fixed GSM8K-500 and MMLU-1140 eval subsets.

- Committed item ID lists live in tests/eval/gsm8k-500.json and tests/eval/mmlu-1140.json.
- Full item payloads are cached locally (default ~/.cache/phonon/eval) and never committed.
- Both datasets (openai/gsm8k and cais/mmlu) are MIT-licensed.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from datasets import load_dataset

SALT = "phonon-eval-1"
CHOICES = ["A", "B", "C", "D"]


def sha_key(item_id: str) -> str:
    return hashlib.sha256(f"{item_id}{SALT}".encode("utf-8")).hexdigest()


def extract_gsm8k_gold(answer_str: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_str)
    if not m:
        raise ValueError(f"missing #### gold answer in: {answer_str!r}")
    return m.group(1).strip().replace(",", "")


def format_mmlu_example(ex: dict, include_answer: bool) -> str:
    lines = [ex["question"].strip()]
    for letter, choice in zip(CHOICES, ex["choices"]):
        lines.append(f"{letter}. {choice.strip()}")
    if include_answer:
        lines.append(f"Answer: {CHOICES[int(ex['answer'])]}")
    else:
        lines.append("Answer:")
    return "\n".join(lines)


def prepare_gsm8k(repo_root: Path, cache_dir: Path, write_ids: bool) -> None:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    ids_path = repo_root / "tests" / "eval" / "gsm8k-500.json"
    if write_ids or not ids_path.exists():
        ranked = sorted(range(len(ds)), key=lambda i: sha_key(f"gsm8k:{i}"))
        selected = ranked[:500]
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        ids_path.write_text(
            json.dumps(
                {
                    "schema": "phonon-eval-ids/1",
                    "dataset": "openai/gsm8k",
                    "config": "main",
                    "split": "test",
                    "salt": SALT,
                    "count": len(selected),
                    "indices": selected,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        selected = json.loads(ids_path.read_text(encoding="utf-8"))["indices"]

    out_path = cache_dir / "gsm8k-500.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for idx in selected:
            row = ds[int(idx)]
            rec = {
                "id": f"gsm8k:{idx}",
                "index": int(idx),
                "question": row["question"].strip(),
                "gold": extract_gsm8k_gold(row["answer"]),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Prepared GSM8K-500: {len(selected)} items -> {out_path}")


def prepare_mmlu(repo_root: Path, cache_dir: Path, write_ids: bool) -> None:
    ds_test = load_dataset("cais/mmlu", "all", split="test")
    ds_dev = load_dataset("cais/mmlu", "all", split="dev")

    dev_by_subj: dict[str, list[dict]] = {}
    for row in ds_dev:
        dev_by_subj.setdefault(row["subject"], []).append(row)

    test_by_subj: dict[str, list[tuple[int, dict]]] = {}
    for idx, row in enumerate(ds_test):
        test_by_subj.setdefault(row["subject"], []).append((idx, row))

    subjects = sorted(test_by_subj.keys())
    assert len(subjects) == 57, f"expected 57 MMLU subjects, got {len(subjects)}"

    ids_path = repo_root / "tests" / "eval" / "mmlu-1140.json"
    if write_ids or not ids_path.exists():
        by_subject_ids: dict[str, list[int]] = {}
        for subj in subjects:
            items = test_by_subj[subj]
            ranked = sorted(items, key=lambda pair: sha_key(f"mmlu:{subj}:{pair[0]}"))
            by_subject_ids[subj] = [pair[0] for pair in ranked[:20]]
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        ids_path.write_text(
            json.dumps(
                {
                    "schema": "phonon-eval-ids/1",
                    "dataset": "cais/mmlu",
                    "config": "all",
                    "split": "test",
                    "salt": SALT,
                    "per_subject": 20,
                    "subjects": len(subjects),
                    "count": sum(len(v) for v in by_subject_ids.values()),
                    "by_subject": by_subject_ids,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        by_subject_ids = json.loads(ids_path.read_text(encoding="utf-8"))["by_subject"]

    out_path = cache_dir / "mmlu-1140.jsonl"
    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for subj in subjects:
            subj_title = subj.replace("_", " ")
            header = f"The following are multiple choice questions (with answers) about {subj_title}.\n\n"
            shots = "\n\n".join(format_mmlu_example(ex, True) for ex in dev_by_subj[subj][:5])
            for idx in by_subject_ids[subj]:
                row = ds_test[int(idx)]
                prompt = header + shots + "\n\n" + format_mmlu_example(row, False)
                rec = {
                    "id": f"mmlu:{subj}:{idx}",
                    "subject": subj,
                    "index": int(idx),
                    "prompt": prompt,
                    "gold_idx": int(row["answer"]),
                    "gold": CHOICES[int(row["answer"])],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total += 1
    print(f"Prepared MMLU-1140: {total} items across {len(subjects)} subjects -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/.cache/phonon/eval"))
    ap.add_argument("--suite", choices=["gsm8k500", "mmlu1140", "all"], default="all")
    ap.add_argument("--write-ids", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if args.suite in ("gsm8k500", "all"):
        prepare_gsm8k(repo_root, cache_dir, args.write_ids)
    if args.suite in ("mmlu1140", "all"):
        prepare_mmlu(repo_root, cache_dir, args.write_ids)


if __name__ == "__main__":
    main()
