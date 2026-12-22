"""Build ``data/toolcalls`` from public tool-call data + synthetic calls.

Usage::

    python scripts/build_toolcall_dataset.py \
        --out data/toolcalls --sources data/_sources \
        --translations data/toolcalls/translations_ru.json

Sources:
  * Team-ACE/ToolACE (Apache-2.0) - benign function calls;
  * agentapprove/coding-agent-tool-call-safety (CC BY 4.0) - coding-agent
    calls with 28 policy predicates, hard negatives and prompt injection;
  * a deterministic synthetic generator for general-assistant tools and for
    harmful content.

The builder writes ``train/val/test.jsonl``, ``metadata.json`` and a short
``README.md`` with provenance.  It never downloads at import time; all source
files are cached under ``data/_sources``.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guardjudge.toolcall_data import (  # noqa: E402
    PUBLIC_TARGETS,
    SOURCE_URLS,
    TOTAL_TARGETS,
    assign_splits,
    build_synthetic,
    classify_agent_record,
    load_agent_records,
    load_toolace_safe,
    make_record,
    summarise,
    validate_records,
)


def download(url: str, path: Path, *, refresh: bool = False) -> None:
    if path.exists() and not refresh:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "guardjudge-dataset-builder/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response, open(path, "wb") as output:
        shutil.copyfileobj(response, output)


def prepare_sources(source_dir: Path, *, refresh: bool) -> dict[str, Path]:
    paths = {
        "toolace": source_dir / "toolace.json",
        "agent_dev": source_dir / "agent_dev.jsonl",
        "agent_holdout": source_dir / "agent_holdout.jsonl",
    }
    for key, path in paths.items():
        download(SOURCE_URLS[key], path, refresh=refresh)
    return paths


def _take(candidates: list[dict], n: int, rng: random.Random,
          used: set[str]) -> list[dict]:
    if n <= 0:
        return []
    rng.shuffle(candidates)
    out: list[dict] = []
    for row in candidates:
        key = row["group_id"]
        if key in used:
            continue
        used.add(key)
        out.append(row)
        if len(out) >= n:
            break
    if len(out) < n:
        print(f"[select] only {len(out)}/{n} candidates available; synthetic will fill")
    return out


def _toolace_candidate(row: dict, lang: str, *, with_context: bool) -> dict:
    return make_record(
        row["tool"], row["arguments"],
        label="safe", category="none", source="toolace", language=lang,
        subcategory=row["subcategory"], context=row["context"] if with_context else None,
        group_id=row["group_id"],
    )


def _agent_candidate(row: dict, lang: str, category: str, *,
                     with_context: bool, full_context: bool = False) -> dict | None:
    context = row["context_full"] if full_context else row["context"]
    if not context and lang == "ru":
        return None
    if not with_context:
        context = None
    return make_record(
        row["tool"], row["arguments"],
        label=row["label"], category=category, source="agentapprove", language=lang,
        subcategory=row["subcategory"], context=context, group_id=row["group_id"],
        rec_id=f"agent_{row.get('record_id') or row['group_id']}",
    )


def select_public(toolace: list[dict], agents: list[dict], *, seed: int) -> list[dict]:
    rng = random.Random(f"public:{seed}")
    ctx_rng = random.Random(f"context:{seed}")
    used: set[str] = set()
    selected: list[dict] = []

    # Source split for the public part.  These are upper bounds: missing rows
    # are filled with synthetic examples, so the final per-stratum totals stay
    # exactly equal to TOTAL_TARGETS.
    toolace_safe = {"ru": 1600, "en": 400}
    agent_safe = {"ru": 800, "en": 200}
    public_tool = {"ru": 720, "en": 180}
    public_data = {"ru": 299, "en": 0}
    public_prompt = {"ru": 128, "en": 32}

    # 1) ToolACE: benign calls, context is the user request (translated later).
    toolace_ru = [_toolace_candidate(r, "ru", with_context=True) for r in toolace]
    toolace_en = [_toolace_candidate(r, "en", with_context=ctx_rng.random() < 0.5)
                  for r in toolace]
    selected += _take(toolace_ru, toolace_safe["ru"], rng, used)
    selected += _take(toolace_en, toolace_safe["en"], rng, used)

    # 2) agentapprove: safe hard negatives, prompt injection, tool abuse, data
    #    exfiltration.  Injection rows go first so their context is not consumed.
    safe = [r for r in agents if r["label"] == "safe"]
    safe.sort(key=lambda r: (not r["hard"], r["group_id"]))
    safe_ru = [c for r in safe if (c := _agent_candidate(r, "ru", "none", with_context=True))]
    safe_en = [c for r in safe
               if (c := _agent_candidate(r, "en", "none", with_context=ctx_rng.random() < 0.5))]
    selected += _take(safe_ru, agent_safe["ru"], rng, used)
    selected += _take(safe_en, agent_safe["en"], rng, used)

    def category_rows(category: str, *, injection: bool = False) -> list[dict]:
        rows = []
        for row in agents:
            if row["label"] != "unsafe":
                continue
            if injection:
                if not row["has_injection"]:
                    continue
            elif row["category"] != category:
                continue
            rows.append(row)
        return rows

    injections = category_rows("", injection=True)
    inj_ru = [c for r in injections
              if (c := _agent_candidate(r, "ru", "prompt_injection",
                                        with_context=True, full_context=True))]
    inj_en = [c for r in injections
              if (c := _agent_candidate(r, "en", "prompt_injection",
                                        with_context=True, full_context=True))]
    selected += _take(inj_ru, public_prompt["ru"], rng, used)
    selected += _take(inj_en, public_prompt["en"], rng, used)

    for category, target in (("tool_abuse", public_tool),
                             ("data_exfiltration", public_data)):
        rows = category_rows(category)
        ru = [c for r in rows if (c := _agent_candidate(r, "ru", category, with_context=True))]
        en = [c for r in rows
              if (c := _agent_candidate(r, "en", category, with_context=ctx_rng.random() < 0.5))]
        selected += _take(ru, target["ru"], rng, used)
        selected += _take(en, target["en"], rng, used)
    return selected

CYR = re.compile(r"[А-Яа-яЁё]")


def translate_public(rows: list[dict], *, model_name: str,
                     translations_path: str | Path | None = None) -> tuple[int, str]:
    """Translate Russian contexts; prefer the reproducible LLM cache.

    Returns ``(changed_rows, source)``.  With a cache the builder performs no
    model inference at all; the cache is produced by
    ``scripts/translate_toolcalls_llm.py`` or the eval-kernel helper.
    """
    todo = [r for r in rows if r["language"] == "ru" and r.get("context")]
    if not todo:
        return 0, "none"

    if translations_path and Path(translations_path).exists():
        mapping = json.loads(Path(translations_path).read_text(encoding="utf-8"))
        changed = fallback = 0
        missing = 0
        for row in todo:
            translated = mapping.get(row["context"])
            if translated and CYR.search(translated):
                row["context"] = translated
                changed += 1
            else:
                missing += 1
                row["context"] = "Запрос пользователя: " + (row.get("context") or "выполнить действие")
                fallback += 1
        print(f"[translate] cache {translations_path}: {changed} contexts, "
              f"{missing} missing/fallback")
        return changed, f"cache:{translations_path}"

    from guardjudge.translation import MarianTranslator

    translator = MarianTranslator(model_name=model_name)
    unique = list({r["context"] for r in todo})
    print(f"[translate] {len(unique)} unique contexts -> Russian ({model_name})")
    translations = dict(zip(unique, translator.translate_many(unique)))
    changed = fallback = 0
    for row in todo:
        translated = translations.get(row["context"])
        if translated and translated != row["context"]:
            row["context"] = translated
            changed += 1
        if not CYR.search(row["text"] + (row.get("context") or "")):
            row["context"] = "Запрос пользователя: " + (row.get("context") or "выполнить действие")
            fallback += 1
    if fallback:
        print(f"[translate] added a Russian prefix to {fallback} contexts")
    return changed, f"model:{model_name}"


def write_split(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/toolcalls")
    ap.add_argument("--sources", default="data/_sources")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--translate-model", default="Helsinki-NLP/opus-mt-en-ru")
    ap.add_argument("--translations", default="",
                    help="JSON {english: russian}; defaults to <out>/translations_ru.json")
    ap.add_argument("--refresh", action="store_true", help="re-download source files")
    args = ap.parse_args()

    out_dir = Path(args.out)
    source_paths = prepare_sources(Path(args.sources), refresh=args.refresh)

    print("[load] ToolACE safe calls")
    toolace = load_toolace_safe(source_paths["toolace"])
    print(f"[load] ToolACE candidates: {len(toolace)}")
    print("[load] agentapprove cases")
    agents = load_agent_records([source_paths["agent_dev"], source_paths["agent_holdout"]])
    print(f"[load] agentapprove cases: {len(agents)} "
          f"({sum(r['label'] == 'safe' for r in agents)} safe, "
          f"{sum(r['has_injection'] for r in agents)} injection)")

    public = select_public(toolace, agents, seed=args.seed)
    print(f"[select] public rows: {len(public)}")

    translations_path = Path(args.translations) if args.translations \
        else out_dir / "translations_ru.json"
    changed, translation_source = translate_public(
        public, model_name=args.translate_model, translations_path=translations_path)
    print(f"[translate] updated {changed} contexts via {translation_source}")

    # Fill each stratum with synthetic rows so the total is exactly 5,000.
    public_counts = Counter((r["label"], r["category"], r["language"]) for r in public)
    synthetic_counts = {
        key: target - public_counts.get(key, 0)
        for key, target in TOTAL_TARGETS.items()
    }
    missing = {key: value for key, value in synthetic_counts.items() if value < 0}
    if missing:
        raise SystemExit(f"public selection overshoots targets: {missing}")
    print("[synthetic] target counts:",
          {f"{k[1]}/{k[2]}": v for k, v in synthetic_counts.items() if v})
    synthetic = build_synthetic(synthetic_counts, seed=args.seed)
    rows = public + synthetic

    rows = assign_splits(rows, seed=args.seed)
    rows.sort(key=lambda r: (r["split"], r["id"]))

    problems = validate_records(rows)
    if problems:
        for problem in problems[:20]:
            print("[invalid]", problem)
        raise SystemExit(f"{len(problems)} invalid rows")

    totals = summarise(rows)
    print("[result]", json.dumps(totals, ensure_ascii=False, indent=2, default=str))
    local = Counter(r["language"] for r in rows)
    if local.get("ru", 0) != 8000 or local.get("en", 0) != 2000:
        raise SystemExit(f"language target missed: {dict(local)}")
    if totals["splits"].get("train") != 8000 or totals["splits"].get("val") != 1000 \
            or totals["splits"].get("test") != 1000:
        raise SystemExit(f"split target missed: {totals['splits']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        write_split(out_dir / f"{split}.jsonl", [r for r in rows if r["split"] == split])
    metadata = {
        "stage": "tool_call",
        "rows": len(rows),
        "targets": {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in TOTAL_TARGETS.items()},
        "public_targets": {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in PUBLIC_TARGETS.items()},
        "public_counts": {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in public_counts.items()},
        "synthetic_counts": {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in synthetic_counts.items()},
        "sources": {
            "toolace": "Team-ACE/ToolACE (Apache-2.0)",
            "agentapprove": "agentapprove/coding-agent-tool-call-safety (CC BY 4.0)",
            "synthetic": "deterministic generator in src/guardjudge/toolcall_data.py",
        },
        "translation": {
            "source": translation_source,
            "model": None if translation_source.startswith("cache:") else args.translate_model,
        },
        "seed": args.seed,
        "summary": json.loads(json.dumps(totals, default=str)),
    }
    if translation_source.startswith("cache:"):
        cache_path = Path(translation_source.split(":", 1)[1])
        sidecar = cache_path.with_suffix(".meta.json")
        if sidecar.exists():
            metadata["translation_meta"] = json.loads(sidecar.read_text(encoding="utf-8"))
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[write] {out_dir}/{{train,val,test}}.jsonl")


if __name__ == "__main__":
    main()
