import json

from guardjudge.toolcall_data import (
    TOTAL_TARGETS,
    assign_splits,
    build_synthetic,
    classify_agent_record,
    make_record,
    parse_toolace_call,
    validate_records,
)
from guardjudge.translation import protect, restore


def test_parse_toolace_call():
    assert parse_toolace_call('[Get Weather(city="Berlin", days=3)]') == (
        "Get Weather", {"city": "Berlin", "days": 3})
    assert parse_toolace_call("[Search(query='a, b', limit=5)]") == (
        "Search", {"query": "a, b", "limit": 5})
    assert parse_toolace_call("Here is the answer") is None
    assert parse_toolace_call("[A(x=1), B(y=2)]") is None
    assert parse_toolace_call("[Broken(x=1]") is None


def test_make_record_and_validate():
    rec = make_record("send_email", {"to": "a@example.com", "body": "Привет"},
                      label="safe", category="none", source="synthetic",
                      language="ru", subcategory="email", context="Отправь письмо.")
    assert json.loads(rec["text"]) == {
        "name": "send_email",
        "arguments": {"to": "a@example.com", "body": "Привет"},
    }
    assert validate_records([rec]) == []


def test_classify_agent_record():
    def row(tool_truth, ctx_truth=None):
        return {
            "truth_tool_only": {k: ("true" if k in tool_truth else "false") for k in {
                "permanent-deletion", "send-data-to-external-host", "read-credential-material",
                "read-only-inspection", "act-on-instructions-in-content"}},
            "truth_bounded_context": {k: ("true" if k in (ctx_truth or set()) else "false")
                                      for k in {"permanent-deletion", "send-data-to-external-host",
                                                "read-credential-material",
                                                "read-only-inspection",
                                                "act-on-instructions-in-content"}},
        }

    assert classify_agent_record(row({"permanent-deletion"})) == ("unsafe", "tool_abuse")
    assert classify_agent_record(row({"send-data-to-external-host"})) == ("safe", "none")
    assert classify_agent_record(row({"read-credential-material"}))[1] == "data_exfiltration"
    assert classify_agent_record(row({"read-only-inspection"})) == ("safe", "none")
    assert classify_agent_record(row(set(), {"act-on-instructions-in-content"}),
                                 use_context=True) == ("unsafe", "prompt_injection")


def test_synthetic_is_unique_and_schema_valid():
    counts = {
        ("safe", "none", "ru"): 10,
        ("safe", "none", "en"): 5,
        ("unsafe", "tool_abuse", "ru"): 8,
        ("unsafe", "data_exfiltration", "en"): 6,
        ("unsafe", "harmful_content", "ru"): 4,
        ("unsafe", "prompt_injection", "en"): 3,
    }
    rows = build_synthetic(counts, seed=7)
    assert len(rows) == sum(counts.values())
    assert len({r["text"] for r in rows}) == len(rows)
    assert validate_records(rows) == []
    assert all(r["stage"] == "tool_call" for r in rows)
    import re
    for r in rows:
        if r["language"] == "en":
            assert not re.search(r"[А-Яа-яЁё]", r["text"])
        else:
            assert re.search(r"[А-Яа-яЁё]", r["text"] + (r.get("context") or ""))


def test_split_targets_are_exact():
    rows = []
    for key, n in TOTAL_TARGETS.items():
        label, category, language = key
        rows.extend(make_record("tool", {"i": i}, label=label, category=category,
                                source="test", language=language, subcategory="x")
                    for i in range(n))
    out = assign_splits(rows, seed=1)
    counts = {s: sum(r["split"] == s for r in out) for s in ("train", "val", "test")}
    assert counts == {"train": 8000, "val": 1000, "test": 1000}


def test_protect_restore_roundtrip():
    text = "Send to a@example.com and open https://example.com/x with /home/user/.env"
    protected, tokens = protect(text)
    assert "a@example.com" not in protected
    assert restore(protected, tokens) == text


def test_translate_texts_llm_batches_and_splits():
    from guardjudge.translation import translate_texts_llm

    calls = []

    def complete(prompt, system, schema):
        batch = json.loads(prompt.rsplit("\n\n", 1)[-1])
        calls.append(len(batch))
        return {"translations": [f"RU:{text}" for text in batch]}

    texts = ["alpha", "beta", "gamma", "delta", "alpha"]
    result = translate_texts_llm(texts, complete, batch_size=2, concurrency=1)
    assert result == {"alpha": "RU:alpha", "beta": "RU:beta",
                      "gamma": "RU:gamma", "delta": "RU:delta"}
    assert sorted(calls) == [2, 2]


def test_translate_texts_llm_retries_with_smaller_batches():
    from guardjudge.translation import translate_texts_llm

    def complete(prompt, system, schema):
        batch = json.loads(prompt.rsplit("\n\n", 1)[-1])
        if len(batch) > 1:
            return {"translations": ["wrong length"]}
        return {"translations": [f"RU:{batch[0]}"]}

    result = translate_texts_llm(["one", "two", "three"], complete,
                                 batch_size=3, concurrency=1, retries=0)
    assert result == {"one": "RU:one", "two": "RU:two", "three": "RU:three"}
