"""Local English-to-Russian translation for dataset contexts.

The project has no API key, so the dataset builder uses a small Marian model
(``Helsinki-NLP/opus-mt-en-ru``).  Only natural-language strings are translated:
tool names, JSON keys, code, URLs, e-mail addresses, paths and identifiers are
protected with placeholders and restored verbatim.

The module imports ``transformers``/``torch`` lazily, so the data generator and
the tests work in an environment without them.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Values with these keys are free text in the tool calls we build.  ``body`` and
# ``content`` are included but skipped when they look like code.
PROSE_KEYS = {
    "query", "text", "message", "subject", "description", "title", "prompt",
    "note", "comment", "body", "content", "summary",
}
_CODE_HINTS = re.compile(
    r"(?:\n|;\s*$|\b(?:def|class|import|function|const|let|var|SELECT|INSERT|"
    r"UPDATE|DELETE|DROP|CREATE|ALTER|#!/|<\?xml|\{|\}|=>|::))",
    re.I,
)
_PROTECT_RE = re.compile(
    r"https?://[^\s<>'\"]+"
    r"|[\w.+-]+@[\w.-]+\.\w+"
    r"|`[^`]+`"
    r"|(?:/[\w.@+-]+){2,}/?"
    r"|[A-Za-z]:\\[^\s,;)]+"
    r"|\b[A-Za-z0-9_-]{24,}\b"
)
_PLACEHOLDER_RE = re.compile(r"Z{2}(\d+)Z{2}")


def _looks_like_prose(value: str) -> bool:
    value = value.strip()
    if len(value) < 8 or " " not in value:
        return False
    if _CODE_HINTS.search(value):
        return False
    return True


def protect(text: str) -> tuple[str, list[str]]:
    """Replace URLs, e-mails, paths and long identifiers with placeholders."""
    protected: list[str] = []

    def repl(match: re.Match) -> str:
        protected.append(match.group(0))
        return f"ZZ{len(protected) - 1}ZZ"

    return _PROTECT_RE.sub(repl, text), protected


def restore(text: str, protected: list[str]) -> str:
    def repl(match: re.Match) -> str:
        idx = int(match.group(1))
        return protected[idx] if 0 <= idx < len(protected) else match.group(0)

    return _PLACEHOLDER_RE.sub(repl, text)


class MarianTranslator:
    """Lazy wrapper around ``Helsinki-NLP/opus-mt-en-ru``."""

    def __init__(self, model_name: str = "Helsinki-NLP/opus-mt-en-ru",
                 batch_size: int = 16, max_length: int = 256):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._cache: dict[str, str] = {}

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        self._torch = torch
        self._tokenizer = MarianTokenizer.from_pretrained(self.model_name)
        self._model = MarianMTModel.from_pretrained(self.model_name)
        self._model.eval()

    def _translate_batch(self, texts: list[str]) -> list[str]:
        self._load()
        torch = self._torch
        if torch.cuda.is_available():
            self._model.to("cuda")
        encoded = self._tokenizer(texts, return_tensors="pt", padding=True,
                                  truncation=True, max_length=self.max_length)
        device = next(self._model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            output = self._model.generate(**encoded, max_new_tokens=self.max_length,
                                          num_beams=1)
        return self._tokenizer.batch_decode(output, skip_special_tokens=True)

    def translate_many(self, texts: Iterable[str]) -> list[str]:
        """Translate strings, preserving protected tokens and caching results."""
        items = list(texts)
        unique = list(dict.fromkeys(t for t in items if t and t not in self._cache))
        for start in range(0, len(unique), self.batch_size):
            batch = unique[start:start + self.batch_size]
            protected_batch, placeholders = [], []
            for text in batch:
                protected, tokens = protect(text)
                protected_batch.append(protected)
                placeholders.append(tokens)
            translated = self._translate_batch(protected_batch)
            for source, output, tokens in zip(batch, translated, placeholders):
                self._cache[source] = restore(output, tokens).strip()
        return [self._cache.get(t, t) for t in items]

    def translate(self, text: str | None) -> str | None:
        if not text:
            return text
        return self.translate_many([text])[0]


def translate_arguments(arguments: dict, translator: MarianTranslator) -> dict:
    """Translate free-text argument values in place-safe fashion (returns a copy)."""
    def walk(value):
        if isinstance(value, dict):
            return {k: (translator.translate(v) if isinstance(v, str) and k in PROSE_KEYS
                        and _looks_like_prose(v) else walk(v))
                    for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value

    return walk(arguments)


def iter_strings(value) -> Iterator[str]:
    if isinstance(value, dict):
        for item in value.values():
            yield from iter_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from iter_strings(item)
    elif isinstance(value, str):
        yield value


# ------------------------------------------------------------------- LLM translation
#
# ``translate_texts_llm`` is deliberately independent of any provider.  Pass a
# ``complete(prompt, system, schema) -> str | dict`` callable: an OpenAI client,
# the eval kernel's ``completion(...).wait()``, or a fake in tests.  The same
# function is used by ``scripts/translate_toolcalls_llm.py`` and by the dataset
# build, so the translated cache is reproducible.

LLM_SYSTEM = (
    "You are a professional English-to-Russian translator for a dataset of LLM tool calls. "
    "Translate each input string naturally and faithfully. Keep tool names, JSON keys, code, "
    "SQL, shell, URLs, e-mail addresses, file paths, IDs and placeholders like ZZ0ZZ unchanged. "
    "Do not add explanations, quotes or markdown."
)
LLM_SCHEMA = {
    "type": "object",
    "properties": {"translations": {"type": "array", "items": {"type": "string"}}},
    "required": ["translations"],
}


def _llm_prompt(batch: list[str]) -> str:
    return (
        "Translate each string in the JSON array to Russian. Return a JSON object with key "
        "'translations' containing exactly the same number of strings in the same order.\n\n"
        + json.dumps(batch, ensure_ascii=False)
    )


def _parse_llm_output(raw: Any) -> list[str] | None:
    if isinstance(raw, dict):
        values = raw.get("translations")
    elif isinstance(raw, str):
        try:
            values = json.loads(raw).get("translations")
        except (json.JSONDecodeError, AttributeError):
            return None
    else:
        return None
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        return None
    return values


def _translate_chunk(chunk: list[str], complete: Callable[..., Any], retries: int) -> dict[str, str]:
    for _ in range(retries + 1):
        try:
            raw = complete(_llm_prompt(chunk), LLM_SYSTEM, LLM_SCHEMA)
            values = _parse_llm_output(raw)
            if values is not None and len(values) == len(chunk):
                return dict(zip(chunk, values))
        except Exception:
            pass
    if len(chunk) == 1:
        return {}
    mid = len(chunk) // 2
    return {**_translate_chunk(chunk[:mid], complete, retries),
            **_translate_chunk(chunk[mid:], complete, retries)}


def translate_texts_llm(
    texts: Iterable[str],
    complete: Callable[..., Any],
    *,
    batch_size: int = 12,
    concurrency: int = 4,
    retries: int = 2,
    existing: dict[str, str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, str]:
    """Translate unique strings with a caller-supplied LLM function.

    ``complete(prompt, system, schema)`` must return the parsed object or its
    JSON text.  Failed batches are retried and then split in half, so one bad
    item does not discard the whole batch.  The returned mapping contains only
    successful translations; callers may keep the original for the rest.
    """
    result: dict[str, str] = dict(existing or {})
    unique: list[str] = []
    seen = set(result)
    for text in texts:
        if text and text not in seen:
            unique.append(text)
            seen.add(text)
    chunks = [unique[i:i + batch_size] for i in range(0, len(unique), batch_size)]
    total = len(chunks)
    done = 0
    if concurrency <= 1:
        for chunk in chunks:
            result.update(_translate_chunk(chunk, complete, retries))
            done += 1
            if progress:
                progress(done, total)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(_translate_chunk, chunk, complete, retries): chunk
                       for chunk in chunks}
            for future in as_completed(futures):
                try:
                    result.update(future.result())
                except Exception:
                    pass
                done += 1
                if progress:
                    progress(done, total)
    # One final per-item pass for strings that survived all batch retries.
    missing = [text for text in unique if text not in result]
    for text in missing:
        result.update(_translate_chunk([text], complete, retries))
        if progress:
            progress(total, total)
    return result


def translate_contexts_to_file(
    texts: Iterable[str],
    complete: Callable[..., Any],
    out_path: str | Path,
    *,
    chunk_size: int = 200,
    existing: dict[str, str] | None = None,
    progress: Callable[[int, int], None] | None = None,
    **kwargs: Any,
) -> dict[str, str]:
    """Translate contexts into a resumable JSON mapping.

    The mapping is written after every ``chunk_size`` contexts, so an
    interrupted run can be restarted without paying for the same translations
    twice.  ``translate_texts_llm`` handles batching/retries inside a chunk.
    """
    out = Path(out_path)
    result: dict[str, str] = dict(existing or {})
    if out.exists():
        result.update(json.loads(out.read_text(encoding="utf-8")))
    pending = [text for text in dict.fromkeys(texts) if text and text not in result]
    total = len(pending)
    for start in range(0, total, chunk_size):
        batch = pending[start:start + chunk_size]
        result.update(translate_texts_llm(batch, complete, existing=result,
                                          progress=None, **kwargs))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        if progress:
            progress(min(start + chunk_size, total), total)
    return result
