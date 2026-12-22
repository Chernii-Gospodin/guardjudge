"""Merge several GuardJudge data folders split-by-split.

``train.py`` accepts one ``train_file``/``eval_file``.  To fine-tune on the
existing input dataset plus the new tool-call dataset, merge them first::

    python scripts/merge_datasets.py --dirs data/guardrails data/toolcalls --out data/all
    python scripts/train.py --config configs/train_guardrails.yaml \
        --set train_file=data/all/train.jsonl --set eval_file=data/all/val.jsonl

The script validates every row with ``guardjudge.data.load_jsonl`` and shuffles
the merged splits with a fixed seed.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guardjudge.data import load_jsonl  # noqa: E402

SPLITS = {"train": ("train",), "val": ("val", "validation"), "test": ("test",)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dirs", nargs="+", required=True, help="folders with train/val/test.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for split, aliases in SPLITS.items():
        files = [Path(d) / f"{alias}.jsonl" for d in args.dirs for alias in aliases]
        files = [path for path in files if path.exists()]
        if not files:
            continue
        rows: list[dict] = []
        for path in files:
            rows.extend(load_jsonl(path))
        rng.shuffle(rows)
        target = out / f"{split}.jsonl"
        with open(target, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        stages = Counter(row["stage"] for row in rows)
        labels = Counter(row["label"] for row in rows)
        print(f"{target}: {len(rows)} rows | stages={dict(stages)} labels={dict(labels)}")


if __name__ == "__main__":
    main()
