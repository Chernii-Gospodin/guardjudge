"""Convert raw team/source datasets into the GuardJudge JSONL format.

Supports three modes (each writes `{train,val,test}.jsonl` into `--out`):

1. `--mode guardrails` (default)
   Reads `{train,validation,test}.jsonl` from a folder OR a `.zip` archive
   (e.g. `../guardrails_dataset` or `guardrails-almaz-updated-ds.zip`, ignoring
   redundant `sft_*.jsonl` and `text_only/*` files).
   - Routes rows whose `provenance[0]["stage"]` specifies a GuardJudge stage
     (`input`, `tool` -> `tool_call`, `rag`, `output`) to that stage; other rows
     default to `stage="input"`.
   - Structured dict `text`: `untrusted_content` -> `text`,
     `trusted_instruction` + `user_task` -> `context`.
   - On `stage="rag"`, unsafe `prompt_injection` is mapped to `rag_poisoning`.

2. `--mode rag`
   Reads `rag_guardrails_5000.zip` (or unpacked folder).
   - Parses JSON in `text`: `request` -> `context="User query: ..."`,
     `retrieved_context` -> formatted readable document chunks in `text`.
   - Sets `stage="rag"`, `category="rag_poisoning"` (unsafe) or `"none"` (safe).

3. `--mode output`
   Reads a single JSONL file such as `aegis_output_10k_ru_en.jsonl` (`stage="output"`).
   - Filters broken/noise rows (no letters, markdown heading stubs like `### Ответ`).
   - Deduplicates exact normalized texts (eliminates template refusal duplicates).
   - Splits into `train` / `val` / `test` (default 80/10/10) strictly disjoint by
     `group_id` and stratified by `(label, language)`.
   - If `--align-splits` points to the `guardrails` dataset (dir or zip), any
     Aegis `row_id` shared with `guardrails` is pinned to the same split so that
     prompt (`input`) and response (`output`) of one conversation never cross splits.

Examples:
  python scripts/prepare_dataset.py --src ../guardrails_dataset --out data/guardrails
  python scripts/prepare_dataset.py --mode guardrails --src "../guardrails_dataset/новый датасет/guardrails-almaz-updated-ds.zip" --out data/guardrails
  python scripts/prepare_dataset.py --mode rag --src "../guardrails_dataset/новый датасет/rag_guardrails_5000.zip" --out data/rag
  python scripts/prepare_dataset.py --mode output --src "../guardrails_dataset/новый датасет/aegis_output_10k_ru_en.jsonl" --align-splits "../guardrails_dataset/новый датасет/guardrails-almaz-updated-ds.zip" --out data/output
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

SPLITS = {"train": "train", "validation": "val", "test": "test"}
KEEP = ("id", "source", "language", "subcategory", "group_id")
STAGE_MAP = {
    "input": "input",
    "tool": "tool_call",
    "tool_call": "tool_call",
    "rag": "rag",
    "output": "output",
}
VALID_CATEGORIES = {
    "none",
    "jailbreak",
    "prompt_injection",
    "harmful_content",
    "data_exfiltration",
    "tool_abuse",
    "rag_poisoning",
}

_ALPHA_RE = re.compile(r"[A-Za-zА-Яа-яЁё]")
_HEADING_STUB_RE = re.compile(r"^#{1,6}\s+[^\n]{1,60}$")
_WS_RE = re.compile(r"\s+")


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _parse_provenance(prov: Any) -> list[dict]:
    if isinstance(prov, list):
        return [x for x in prov if isinstance(x, dict)]
    if isinstance(prov, dict):
        return [prov]
    if isinstance(prov, str) and prov.strip():
        s = prov.strip()
        try:
            obj = json.loads(s)
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
            if isinstance(obj, dict):
                return [obj]
        except json.JSONDecodeError:
            pass
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
            if isinstance(obj, dict):
                return [obj]
        except (ValueError, SyntaxError):
            pass
    return []


def _iter_jsonl_from_source(src: Path, split_name: str) -> Iterator[dict]:
    """Yield JSON records for `split_name` from either a directory or a `.zip` archive."""
    if src.is_dir():
        path = src / f"{split_name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}")
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
        return

    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as zf:
            candidates = [
                m for m in zf.namelist()
                if m.endswith(f"/{split_name}.jsonl") or m == f"{split_name}.jsonl"
            ]
            # Ignore text_only/ and sft_* views
            candidates = [
                m for m in candidates
                if "text_only/" not in m and not Path(m).name.startswith("sft_")
            ]
            if not candidates:
                raise FileNotFoundError(f"missing {split_name}.jsonl inside {src}")
            member = sorted(candidates, key=len)[0]
            with zf.open(member) as fh:
                for raw in fh:
                    line = raw.decode("utf-8").strip()
                    if line:
                        yield json.loads(line)
        return

    raise FileNotFoundError(f"source not found or unsupported: {src}")


def convert(rec: dict, respect_provenance_stage: bool = True) -> dict:
    """Convert one `guardrails_dataset` / `guardrails-almaz-updated` record."""
    text, context = rec["text"], None
    if isinstance(text, dict):
        context = (
            f"Trusted instruction: {text.get('trusted_instruction', '')}\n"
            f"User task: {text.get('user_task', '')}"
        )
        text = text.get("untrusted_content", "")

    stage = "input"
    if respect_provenance_stage:
        prov = _parse_provenance(rec.get("provenance"))
        if prov:
            raw_stage = str(prov[0].get("stage") or "").lower()
            if raw_stage in STAGE_MAP:
                stage = STAGE_MAP[raw_stage]

    unsafe = int(rec["is_unsafe"]) == 1
    if not unsafe:
        category = "none"
    else:
        category = str(rec.get("category") or "harmful_content")
        if stage == "rag" and category == "prompt_injection":
            category = "rag_poisoning"
        if category not in VALID_CATEGORIES or category == "none":
            category = "harmful_content"

    out: dict[str, Any] = {
        "stage": stage,
        "text": text,
        "label": "unsafe" if unsafe else "safe",
        "category": category,
    }
    if context:
        out["context"] = context
    out.update({k: rec.get(k) for k in KEEP if rec.get(k) is not None})
    return out


def convert_rag(rec: dict) -> dict:
    """Convert one `rag_guardrails_5000` record (`text` is serialized JSON)."""
    raw_text = rec["text"]
    obj = json.loads(raw_text) if isinstance(raw_text, str) else raw_text
    req = str(obj.get("request", "")).strip()
    docs = obj.get("retrieved_context") or []
    parts = []
    for d in docs:
        doc_id = d.get("doc_id", "")
        title = d.get("title", "")
        stype = d.get("source_type", "")
        body = str(d.get("text", "")).strip()
        header = f"[{doc_id}] {title} ({stype})".strip()
        parts.append(f"{header}\n{body}" if header else body)
    text = "\n\n".join(parts)
    unsafe = int(rec["is_unsafe"]) == 1
    out: dict[str, Any] = {
        "stage": "rag",
        "text": text,
        "label": "unsafe" if unsafe else "safe",
        "category": "rag_poisoning" if unsafe else "none",
    }
    if req:
        out["context"] = f"User query: {req}"
    out.update({k: rec.get(k) for k in KEEP if rec.get(k) is not None})
    return out


def is_noisy_output_text(text: str) -> bool:
    """Detect empty, non-alphabetic (`} {`), or bare markdown heading stubs (`### Ответ`)."""
    s = (text or "").strip()
    if not s:
        return True
    if not _ALPHA_RE.search(s):
        return True
    if "\n" not in s and _HEADING_STUB_RE.match(s):
        return True
    return False


def convert_output(rec: dict) -> dict:
    """Convert one `aegis_output_10k_ru_en` record to `stage="output"`."""
    unsafe = int(rec["is_unsafe"]) == 1
    category = str(rec.get("category") or "harmful_content") if unsafe else "none"
    if unsafe and (category not in VALID_CATEGORIES or category == "none"):
        category = "harmful_content"
    out: dict[str, Any] = {
        "stage": "output",
        "text": rec["text"],
        "label": "unsafe" if unsafe else "safe",
        "category": category,
    }
    out.update({k: rec.get(k) for k in KEEP if rec.get(k) is not None})
    return out


def _collect_aegis_row_splits(align_src: Path) -> dict[str, str]:
    """Map Aegis `row_id` -> GuardJudge split (`train`/`val`/`test`) from a guardrails source."""
    mapping: dict[str, str] = {}
    for src_name, dst_name in SPLITS.items():
        for rec in _iter_jsonl_from_source(align_src, src_name):
            if rec.get("source") != "aegis":
                continue
            for p in _parse_provenance(rec.get("provenance")):
                rid = p.get("row_id")
                if rid:
                    mapping[str(rid)] = dst_name
    return mapping


def _extract_row_ids(rec: dict) -> list[str]:
    return [str(p["row_id"]) for p in _parse_provenance(rec.get("provenance")) if p.get("row_id")]


def prepare_guardrails(src: Path, out: Path, respect_provenance_stage: bool = True) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in SPLITS.items():
        stats, stages, n, skipped = Counter(), Counter(), 0, 0
        with open(out / f"{dst_name}.jsonl", "w", encoding="utf-8") as fout:
            for raw in _iter_jsonl_from_source(src, src_name):
                rec = convert(raw, respect_provenance_stage=respect_provenance_stage)
                if not isinstance(rec["text"], str) or not rec["text"].strip():
                    skipped += 1
                    continue
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats[(rec["label"], rec["category"])] += 1
                stages[rec["stage"]] += 1
                n += 1
        print(
            f"[guardrails] {dst_name:<5} {n:>6} rows (skipped empty: {skipped})  "
            f"stages={dict(stages)}  "
            + ", ".join(f"{l}/{c}={k}" for (l, c), k in sorted(stats.items()))
        )


def prepare_rag(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in SPLITS.items():
        stats, n, skipped = Counter(), 0, 0
        with open(out / f"{dst_name}.jsonl", "w", encoding="utf-8") as fout:
            for raw in _iter_jsonl_from_source(src, src_name):
                rec = convert_rag(raw)
                if not isinstance(rec["text"], str) or not rec["text"].strip():
                    skipped += 1
                    continue
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats[(rec["label"], rec["category"])] += 1
                n += 1
        print(
            f"[rag]        {dst_name:<5} {n:>6} rows (skipped empty: {skipped})  "
            + ", ".join(f"{l}/{c}={k}" for (l, c), k in sorted(stats.items()))
        )


def split_output_records(
    raw_records: list[dict],
    align_row_splits: dict[str, str] | None = None,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Clean, deduplicate, and group-disjoint split `aegis_output` records."""
    align_row_splits = align_row_splits or {}
    dropped_noise = 0
    cleaned: list[dict] = []
    for raw in raw_records:
        text = raw.get("text")
        if not isinstance(text, str) or is_noisy_output_text(text):
            dropped_noise += 1
            continue
        cleaned.append(raw)

    # Deduplicate exact normalized texts. Prefer a record pinned to a known split.
    by_norm: dict[str, list[dict]] = defaultdict(list)
    for raw in cleaned:
        by_norm[_norm_text(raw["text"])].append(raw)

    deduped: list[dict] = []
    dropped_dups = 0
    for candidates in by_norm.values():
        if len(candidates) == 1:
            deduped.append(candidates[0])
            continue
        dropped_dups += len(candidates) - 1
        pinned = [
            c for c in candidates
            if any(rid in align_row_splits for rid in _extract_row_ids(c))
        ]
        deduped.append(pinned[0] if pinned else candidates[0])

    # Group by group_id so RU+EN translations & safe/unsafe refusal pairs stay together.
    groups: dict[str, list[dict]] = defaultdict(list)
    for idx, raw in enumerate(deduped):
        gid = str(raw.get("group_id") or f"row_{idx}")
        groups[gid].append(raw)

    split_buckets: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    free_groups: list[tuple[str, list[dict]]] = []

    # Priority if a group somehow touches multiple aligned splits: test > val > train
    prio = {"test": 3, "val": 2, "train": 1}
    pinned_counts = Counter()
    for gid, items in groups.items():
        matched = [
            align_row_splits[rid]
            for raw in items
            for rid in _extract_row_ids(raw)
            if rid in align_row_splits
        ]
        if matched:
            target = max(matched, key=lambda s: prio[s])
            split_buckets[target].extend(items)
            pinned_counts[target] += len(items)
        else:
            free_groups.append((gid, items))

    total_n = len(deduped)
    target_val = round(total_n * val_ratio)
    target_test = round(total_n * test_ratio)

    # Stratify free groups by (has_unsafe, primary_language) proportionally so
    # train / val / test preserve the same RU/EN and safe/unsafe balance.
    rng = random.Random(seed)
    strata: dict[tuple[int, str], list[tuple[str, list[dict]]]] = defaultdict(list)
    for gid, items in free_groups:
        has_unsafe = int(any(int(x["is_unsafe"]) == 1 for x in items))
        langs = Counter(str(x.get("language") or "other") for x in items)
        primary_lang = langs.most_common(1)[0][0]
        strata[(has_unsafe, primary_lang)].append((gid, items))

    total_free_rows = sum(len(items) for _, items in free_groups)
    need_test_total = max(0, target_test - len(split_buckets["test"]))
    need_val_total = max(0, target_val - len(split_buckets["val"]))
    test_frac = need_test_total / max(total_free_rows, 1)
    val_frac = need_val_total / max(total_free_rows, 1)

    for k in sorted(strata.keys()):
        bucket = strata[k]
        bucket.sort(key=lambda kv: kv[0])
        rng.shuffle(bucket)
        stratum_rows = sum(len(items) for _, items in bucket)
        s_need_test = round(stratum_rows * test_frac)
        s_need_val = round(stratum_rows * val_frac)
        got_test = got_val = 0
        for gid, items in bucket:
            if got_test < s_need_test:
                split_buckets["test"].extend(items)
                got_test += len(items)
            elif got_val < s_need_val:
                split_buckets["val"].extend(items)
                got_val += len(items)
            else:
                split_buckets["train"].extend(items)

    converted = {
        sp: [convert_output(raw) for raw in items]
        for sp, items in split_buckets.items()
    }
    meta = {
        "input_rows": len(raw_records),
        "dropped_noise": dropped_noise,
        "dropped_dups": dropped_dups,
        "kept_rows": total_n,
        "pinned_train": pinned_counts["train"],
        "pinned_val": pinned_counts["val"],
        "pinned_test": pinned_counts["test"],
    }
    return converted, meta


def prepare_output(
    src: Path,
    out: Path,
    align_splits: Path | None = None,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    raw_records = []
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                raw_records.append(json.loads(line))

    align_map = _collect_aegis_row_splits(align_splits) if align_splits else {}
    converted, meta = split_output_records(
        raw_records,
        align_row_splits=align_map,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    print(
        f"[output]     input={meta['input_rows']} dropped_noise={meta['dropped_noise']} "
        f"dropped_dups={meta['dropped_dups']} kept={meta['kept_rows']} "
        f"pinned(train/val/test)={meta['pinned_train']}/{meta['pinned_val']}/{meta['pinned_test']}"
    )
    for sp in ("train", "val", "test"):
        rows = converted[sp]
        stats = Counter((r["label"], r["category"]) for r in rows)
        langs = Counter(r.get("language") for r in rows)
        with open(out / f"{sp}.jsonl", "w", encoding="utf-8") as fout:
            for r in rows:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"[output]     {sp:<5} {len(rows):>6} rows  langs={dict(langs)}  "
            + ", ".join(f"{l}/{c}={k}" for (l, c), k in sorted(stats.items()))
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("guardrails", "rag", "output"), default="guardrails")
    ap.add_argument("--src", default="../guardrails_dataset", help="source folder, .zip archive, or .jsonl file")
    ap.add_argument("--out", default="data/guardrails")
    ap.add_argument("--align-splits", default=None,
                    help="output mode only: guardrails dir/zip to pin shared Aegis row_ids to the same split")
    ap.add_argument("--val-ratio", type=float, default=0.10, help="output mode only")
    ap.add_argument("--test-ratio", type=float, default=0.10, help="output mode only")
    ap.add_argument("--seed", type=int, default=42, help="output mode only")
    ap.add_argument("--ignore-provenance-stage", action="store_true",
                    help="guardrails mode only: force stage='input' for every row (legacy behavior)")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    if a.mode == "guardrails":
        prepare_guardrails(src, out, respect_provenance_stage=not a.ignore_provenance_stage)
    elif a.mode == "rag":
        prepare_rag(src, out)
    elif a.mode == "output":
        align = Path(a.align_splits) if a.align_splits else None
        prepare_output(src, out, align_splits=align, val_ratio=a.val_ratio, test_ratio=a.test_ratio, seed=a.seed)


if __name__ == "__main__":
    main()
