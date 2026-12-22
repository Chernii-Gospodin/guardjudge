"""Translate a JSON list of English contexts to Russian with an LLM API.

Input: ``data/_sources/ru_contexts.json`` (a JSON array of strings).
Output: ``data/toolcalls/translations_ru.json`` (a JSON object
``{english: russian}``), plus a ``.meta.json`` sidecar with the model and
prompt hash.  The run is resumable: the mapping is saved every
``--chunk-size`` contexts.

    export OPENAI_API_KEY=...
    export OPENAI_BASE_URL=https://api.openai.com/v1   # optional
    python scripts/translate_toolcalls_llm.py \
        --contexts data/_sources/ru_contexts.json \
        --out data/toolcalls/translations_ru.json \
        --model gpt-4.1-nano

The same translation helpers are used from the eval kernel, so the cache can
also be produced there without an API key.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guardjudge.translation import (  # noqa: E402
    LLM_SCHEMA,
    LLM_SYSTEM,
    translate_contexts_to_file,
)


def make_complete(model: str, base_url: str | None):
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                    base_url=base_url or os.environ.get("OPENAI_BASE_URL"))

    def complete(prompt: str, system: str, schema: dict):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": prompt}]
        base = {"model": model, "messages": messages, "temperature": 0}
        try:
            response = client.chat.completions.create(
                **base,
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "translations", "strict": True,
                                                 "schema": schema}},
            )
        except Exception:
            try:
                response = client.chat.completions.create(
                    **base, response_format={"type": "json_object"})
            except Exception:
                response = client.chat.completions.create(**base)
        return response.choices[0].message.content

    return complete


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contexts", default="data/_sources/ru_contexts.json")
    ap.add_argument("--out", default="data/toolcalls/translations_ru.json")
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set; use the eval-kernel helper or set the key")
    texts = json.loads(Path(args.contexts).read_text(encoding="utf-8"))
    out = Path(args.out)
    print(f"[translate] {len(texts)} contexts -> {out} with {args.model}")
    result = translate_contexts_to_file(
        texts,
        make_complete(args.model, args.base_url),
        out,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
        retries=args.retries,
        progress=lambda done, total: print(f"[translate] {done}/{total}", flush=True),
    )
    meta = {
        "model": args.model,
        "base_url": args.base_url,
        "prompt_sha1": hashlib.sha1((LLM_SYSTEM + json.dumps(LLM_SCHEMA, sort_keys=True))
                                    .encode("utf-8")).hexdigest(),
        "batch_size": args.batch_size,
        "concurrency": args.concurrency,
        "contexts": len(texts),
        "translated": len(result),
    }
    out.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[write] {out} ({len(result)} translations)")


if __name__ == "__main__":
    main()
