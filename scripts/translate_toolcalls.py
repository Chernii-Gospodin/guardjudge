"""Translate Russian rows of an existing tool-call JSONL dataset.

The main builder already translates public contexts.  This CLI is for re-running
translation after editing the source contexts, or for translating a dataset
produced with ``--no-translate``.

    python scripts/translate_toolcalls.py --data data/toolcalls --out data/toolcalls_ru
    python scripts/translate_toolcalls.py --data data/toolcalls/train.jsonl --out /tmp/train_ru.jsonl

Only ``context`` is translated by default.  ``--arguments`` also translates
free-text argument values (``query``, ``body``, ``subject``, ...), skipping code.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guardjudge.translation import MarianTranslator, translate_arguments  # noqa: E402


def iter_files(path: Path) -> list[Path]:
    return sorted(path.glob("*.jsonl")) if path.is_dir() else [path]


def translate_file(src: Path, dst: Path, translator: MarianTranslator, *,
                   translate_args: bool) -> int:
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    todo = [r for r in rows if r.get("language") == "ru" and r.get("context")]
    unique = list({r["context"] for r in todo})
    if unique:
        print(f"[{src.name}] {len(unique)} unique contexts")
        translated = dict(zip(unique, translator.translate_many(unique)))
        for row in todo:
            row["context"] = translated.get(row["context"], row["context"])
    if translate_args:
        for row in rows:
            if row.get("language") != "ru":
                continue
            try:
                call = json.loads(row["text"])
                call["arguments"] = translate_arguments(call["arguments"], translator)
                row["text"] = json.dumps(call, ensure_ascii=False, sort_keys=True)
            except (json.JSONDecodeError, TypeError):
                continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Helsinki-NLP/opus-mt-en-ru")
    ap.add_argument("--arguments", action="store_true", help="also translate free-text arguments")
    args = ap.parse_args()

    src = Path(args.data)
    dst = Path(args.out)
    translator = MarianTranslator(model_name=args.model)
    files = iter_files(src)
    if not files:
        raise SystemExit(f"no .jsonl files in {src}")
    target_is_dir = src.is_dir()
    for path in files:
        out = dst / path.name if target_is_dir else dst
        n = translate_file(path, out, translator, translate_args=args.arguments)
        print(f"[write] {out} ({n} rows)")


if __name__ == "__main__":
    main()
