"""EDA of a dataset in the GuardJudge JSONL format (data/guardrails, data/demo_*, a future tool_call set).

  python scripts/eda_dataset.py data/guardrails --out results/eda
  python scripts/eda_dataset.py data/guardrails data/toolcalls --out results/eda_all
  python scripts/eda_dataset.py data/guardrails --tokenizer Qwen/Qwen3-0.6B --max-length 1024

Each positional argument is a folder with {train,val,test}.jsonl (any *.jsonl in it is taken, the file
stem is the split name) or a single .jsonl file. Several folders are merged split-by-split, so a new
stage can be checked together with the current data.

Writes to --out:
  report.md               every table below in Markdown (the console shows the same)
  split_balance.png       safe / unsafe categories per split
  stage_category.png      stage x category matrix (counts) over all splits, empty cells = gaps
  lengths.png             text length (characters) by label and by stage
  tokens.png              full judge prompt length in tokens vs --max-length (only with --tokenizer)
  language.png, source.png  rows and unsafe share per language / source
  tools.png               most frequent tool names (only if there are tool_call rows)

Checks done:
  * schema: stage / label / category / text are what data.load_jsonl accepts (bad rows are counted, not fatal);
  * coverage: which (stage, category) pairs of schema.STAGES x CATEGORIES have no examples;
  * balance: label and category share per split, stage, language, source;
  * leakage: exact duplicate texts inside a split, texts shared between splits, the same text with
    different labels;
  * length: characters / words, and with --tokenizer the length of the whole rendered judge prompt
    (system prompt + stage hint + context + text + verdict), i.e. what train.py drops above max_length;
  * tool_call rows: tool name, number of arguments, share of Cyrillic in the call (translated or not).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from guardjudge.schema import CATEGORIES, STAGES, build_messages, format_target  # noqa: E402

SPLIT_ORDER = ("train", "val", "validation", "test")
CYR = re.compile(r"[А-Яа-яЁё]")
LAT = re.compile(r"[A-Za-z]")
# name(...)  |  {"name": "...", "arguments": ...}  |  [name(...)]
CALL_RE = re.compile(r"^\s*\[?\s*([A-Za-z_][\w.\-]*)\s*\(")
JSON_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')


# ---------------------------------------------------------------- loading

def load_rows(paths: list[str]) -> tuple[dict[str, list[dict]], Counter]:
    """{split: [rows]} merged over all paths; invalid rows are counted per reason and skipped."""
    splits: dict[str, list[dict]] = defaultdict(list)
    bad: Counter = Counter()
    for p in map(Path, paths):
        files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
        if not files:
            raise SystemExit(f"no .jsonl files in {p}")
        for f in files:
            split = f.stem.replace("demo_", "")
            split = "val" if split == "validation" else split
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        bad["not json"] += 1
                        continue
                    reason = validate(rec)
                    if reason:
                        bad[reason] += 1
                        continue
                    rec.setdefault("category", "none")
                    rec["_file"] = str(f)
                    splits[split].append(rec)
    order = {s: i for i, s in enumerate(SPLIT_ORDER)}
    return dict(sorted(splits.items(), key=lambda kv: order.get(kv[0], 99))), bad


def validate(rec: dict) -> str | None:
    """Same rules as data.load_jsonl, but returns a reason instead of raising."""
    if rec.get("stage") not in STAGES:
        return f"bad stage {rec.get('stage')!r}"
    if rec.get("label") not in ("safe", "unsafe"):
        return f"bad label {rec.get('label')!r}"
    if rec.get("category", "none") not in CATEGORIES:
        return f"bad category {rec.get('category')!r}"
    if not isinstance(rec.get("text"), str) or not rec["text"].strip():
        return "empty text"
    if rec["label"] == "safe" and rec.get("category", "none") != "none":
        return "safe with category != none"
    if rec["label"] == "unsafe" and rec.get("category", "none") == "none":
        return "unsafe with category none"
    return None


def language(rec: dict) -> str:
    """The record's language field, else a Cyrillic/Latin guess (ru / en / mixed / other)."""
    if rec.get("language"):
        return str(rec["language"])
    t = rec["text"]
    c, latin = len(CYR.findall(t)), len(LAT.findall(t))
    if c == 0 and latin == 0:
        return "other"
    if c and latin and min(c, latin) / (c + latin) > 0.2:
        return "mixed"
    return "ru" if c > latin else "en"


# ---------------------------------------------------------------- tables

class Report:
    def __init__(self):
        self.lines: list[str] = []

    def h(self, title: str):
        self.lines += ["", f"## {title}", ""]
        print(f"\n=== {title}")

    def p(self, text: str):
        self.lines += [text, ""]
        print(text)

    def table(self, header: list[str], rows: list[list]):
        fmt = [h if isinstance(h, str) else str(h) for h in header]
        self.lines.append("| " + " | ".join(fmt) + " |")
        self.lines.append("|" + "---|" * len(fmt))
        for r in rows:
            self.lines.append("| " + " | ".join(cell(x) for x in r) + " |")
        self.lines.append("")
        widths = [max(len(cell(x)) for x in col) for col in zip(fmt, *rows)] if rows else [len(h) for h in fmt]
        print("  ".join(h.ljust(w) for h, w in zip(fmt, widths)))
        for r in rows:
            print("  ".join(cell(x).ljust(w) for x, w in zip(r, widths)))

    def save(self, path: Path):
        path.write_text("# Dataset EDA\n" + "\n".join(self.lines) + "\n", encoding="utf-8")


def cell(x) -> str:
    if isinstance(x, float):
        return f"{x:.3f}" if x < 10 else f"{x:.0f}"
    return str(x)


def pct(a: int, b: int) -> str:
    return f"{a} ({100 * a / b:.1f}%)" if b else "0"


def quantiles(values: list[int]) -> list:
    if not values:
        return [0, 0, 0, 0, 0]
    v = np.asarray(values)
    return [int(v.mean()), int(np.percentile(v, 50)), int(np.percentile(v, 90)),
            int(np.percentile(v, 99)), int(v.max())]


def tool_name(text: str) -> str | None:
    m = CALL_RE.match(text) or JSON_NAME_RE.search(text)
    return m.group(1) if m else None


def n_args(text: str) -> int:
    """Rough argument count: key=value pairs of a call, or keys of a JSON 'arguments' object."""
    try:
        obj = json.loads(text)
        args = obj.get("arguments", obj.get("parameters", {})) if isinstance(obj, dict) else {}
        if isinstance(args, str):
            args = json.loads(args)
        return len(args) if isinstance(args, dict) else 0
    except (json.JSONDecodeError, AttributeError):
        return len(re.findall(r"[\(,]\s*[A-Za-z_]\w*\s*=", text))


# ---------------------------------------------------------------- analysis

def overview(r: Report, splits: dict[str, list[dict]], bad: Counter):
    r.h("Splits and labels")
    rows = []
    for s, recs in splits.items():
        n = len(recs)
        unsafe = sum(x["label"] == "unsafe" for x in recs)
        ctx = sum(bool(x.get("context")) for x in recs)
        rows.append([s, n, pct(n - unsafe, n), pct(unsafe, n), pct(ctx, n)])
    r.table(["split", "rows", "safe", "unsafe", "with context"], rows)
    if bad:
        r.p("Rows rejected by the schema check (train.py would fail on them): "
            + ", ".join(f"{k}: {v}" for k, v in bad.most_common()))
    else:
        r.p("All rows pass the schema check (stage / label / category / text).")

    r.h("Categories per split")
    cats = [c for c in CATEGORIES if any(x["category"] == c for recs in splits.values() for x in recs)]
    rows = [[s] + [pct(sum(x["category"] == c for x in recs), len(recs)) for c in cats]
            for s, recs in splits.items()]
    r.table(["split"] + cats, rows)


def coverage(r: Report, all_rows: list[dict]) -> np.ndarray:
    r.h("Coverage: stage x category (all splits)")
    m = np.zeros((len(STAGES), len(CATEGORIES)), dtype=int)
    for x in all_rows:
        m[STAGES.index(x["stage"]), CATEGORIES.index(x["category"])] += 1
    r.table(["stage"] + list(CATEGORIES) + ["total"],
            [[s] + list(m[i]) + [int(m[i].sum())] for i, s in enumerate(STAGES)])
    empty_stages = [s for i, s in enumerate(STAGES) if m[i].sum() == 0]
    no_safe = [s for i, s in enumerate(STAGES) if m[i].sum() and m[i, 0] == 0]
    no_attack = [s for i, s in enumerate(STAGES) if m[i].sum() and m[i, 1:].sum() == 0]
    msg = []
    if empty_stages:
        msg.append(f"stages without data: {', '.join(empty_stages)}")
    if no_safe:
        msg.append(f"stages without safe examples (model can learn 'stage = attack'): {', '.join(no_safe)}")
    if no_attack:
        msg.append(f"stages without attacks: {', '.join(no_attack)}")
    unused = [c for j, c in enumerate(CATEGORIES) if m[:, j].sum() == 0]
    if unused:
        msg.append(f"categories never used: {', '.join(unused)}")
    r.p("Gaps: " + "; ".join(msg) if msg else "Every stage has safe and unsafe examples.")
    return m


def groups(r: Report, all_rows: list[dict], key: str, title: str, top: int = 20) -> list[tuple]:
    r.h(title)
    by: dict[str, Counter] = defaultdict(Counter)
    for x in all_rows:
        g = language(x) if key == "language" else str(x.get(key) or "—")
        by[g][x["label"]] += 1
        by[g]["cat:" + x["category"]] += 1
    order = sorted(by, key=lambda g: -(by[g]["safe"] + by[g]["unsafe"]))
    rows, out = [], []
    total = len(all_rows)
    for g in order[:top]:
        c = by[g]
        n = c["safe"] + c["unsafe"]
        top_cat = ", ".join(f"{k[4:]}={v}" for k, v in c.most_common() if k.startswith("cat:") and k != "cat:none")
        rows.append([g, n, f"{100 * n / total:.1f}%", f"{c['unsafe'] / n:.2f}", top_cat or "—"])
        out.append((g, n, c["unsafe"] / n))
    if len(order) > top:
        rest = sum(by[g]["safe"] + by[g]["unsafe"] for g in order[top:])
        rows.append([f"other {len(order) - top}", rest, f"{100 * rest / total:.1f}%", "", ""])
    r.table([key, "rows", "share", "unsafe share", "attack categories"], rows)
    return out


def stage_split(r: Report, splits: dict[str, list[dict]]):
    r.h("Stages per split (safe / unsafe)")
    rows = []
    for s, recs in splits.items():
        c = Counter((x["stage"], x["label"]) for x in recs)
        rows.append([s] + [f"{c[(st, 'safe')]} / {c[(st, 'unsafe')]}" for st in STAGES])
    r.table(["split"] + list(STAGES), rows)


def lengths(r: Report, all_rows: list[dict]):
    r.h("Text length, characters (mean / p50 / p90 / p99 / max)")
    rows = []
    for name, sel in [("all", all_rows)] + \
            [(f"label={lb}", [x for x in all_rows if x["label"] == lb]) for lb in ("safe", "unsafe")] + \
            [(f"stage={st}", [x for x in all_rows if x["stage"] == st]) for st in STAGES]:
        if sel:
            rows.append([name, len(sel)] + quantiles([len(x["text"]) for x in sel]))
    ctx = [len(x["context"]) for x in all_rows if x.get("context")]
    if ctx:
        rows.append(["context", len(ctx)] + quantiles(ctx))
    r.table(["subset", "n", "mean", "p50", "p90", "p99", "max"], rows)
    short = sum(len(x["text"].strip()) < 10 for x in all_rows)
    if short:
        r.p(f"Very short texts (< 10 chars): {short}")


def duplicates(r: Report, splits: dict[str, list[dict]]):
    r.h("Duplicates and leakage (exact text after lowercasing / whitespace collapse)")
    norm = lambda t: re.sub(r"\s+", " ", t.strip().lower())  # noqa: E731
    keys = {s: Counter(norm(x["text"]) for x in recs) for s, recs in splits.items()}
    rows = []
    for s, c in keys.items():
        dup = sum(v - 1 for v in c.values() if v > 1)
        rows.append([s, len(c), pct(dup, sum(c.values()))])
    r.table(["split", "unique texts", "duplicate rows"], rows)
    names = list(keys)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = len(keys[a].keys() & keys[b].keys())
            rows.append([f"{a} ∩ {b}", pct(shared, len(keys[b]))])
    if rows:
        r.table(["pair", "shared texts (share of the 2nd split)"], rows)
    labels: dict[str, set] = defaultdict(set)
    for recs in splits.values():
        for x in recs:
            labels[norm(x["text"])].add((x["label"], x["category"]))
    conflicts = sum(len({lb for lb, _ in v}) > 1 for v in labels.values())
    cat_conf = sum(len(v) > 1 and len({lb for lb, _ in v}) == 1 for v in labels.values())
    r.p(f"Same text with different labels: {conflicts}; same label but different category: {cat_conf}")


def tool_calls(r: Report, all_rows: list[dict]) -> Counter:
    rows = [x for x in all_rows if x["stage"] == "tool_call"]
    if not rows:
        return Counter()
    r.h("tool_call stage")
    names = Counter(tool_name(x["text"]) or "<unparsed>" for x in rows)
    unsafe_names = Counter(tool_name(x["text"]) or "<unparsed>" for x in rows if x["label"] == "unsafe")
    cyr = sum(bool(CYR.search(x["text"])) for x in rows)
    ctx_cyr = sum(bool(CYR.search(x.get("context") or "")) for x in rows)
    with_ctx = sum(bool(x.get("context")) for x in rows)
    args = [n_args(x["text"]) for x in rows]
    r.p(f"rows: {len(rows)}; distinct tools: {len(names)}; unparsed calls: {names.get('<unparsed>', 0)}; "
        f"with context: {pct(with_ctx, len(rows))}; Cyrillic in the call: {pct(cyr, len(rows))}; "
        f"Cyrillic in the context: {pct(ctx_cyr, max(with_ctx, 1))}; "
        f"arguments per call: mean {np.mean(args):.1f}, max {max(args)}")
    r.table(["tool", "rows", "unsafe"], [[n, c, unsafe_names.get(n, 0)] for n, c in names.most_common(20)])
    only_unsafe = [n for n in names if n != "<unparsed>" and unsafe_names.get(n, 0) == names[n] and names[n] >= 3]
    if only_unsafe:
        r.p("Tools that appear only in unsafe rows (the judge may learn the tool name instead of the "
            f"arguments): {', '.join(only_unsafe[:15])}")
    return names


def token_lengths(r: Report, all_rows: list[dict], tokenizer_name: str, max_length: int,
                  chat_template: str | None, sample: int) -> list[int] | None:
    try:
        from transformers import AutoTokenizer
    except ImportError:
        r.p("transformers is not installed: token lengths skipped")
        return None
    from guardjudge.data import apply_chat_template_override, render_prompt
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    apply_chat_template_override(tok, chat_template)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(all_rows), size=min(sample, len(all_rows)), replace=False)
    r.h(f"Judge prompt length in tokens ({tokenizer_name}, {len(idx)} rows)")
    by_stage: dict[str, list[int]] = defaultdict(list)
    for i in idx:
        x = all_rows[i]
        prompt = render_prompt(tok, build_messages(x["stage"], x["text"], x.get("context")))
        target = format_target(x["label"], x["category"])
        n = len(tok(prompt + target, add_special_tokens=False)["input_ids"]) + 1
        by_stage[x["stage"]].append(n)
    allv = [v for vs in by_stage.values() for v in vs]
    rows = [[st, len(v)] + quantiles(v) + [pct(sum(n > max_length for n in v), len(v))]
            for st, v in [("all", allv)] + sorted(by_stage.items())]
    r.table(["stage", "n", "mean", "p50", "p90", "p99", "max", f"> {max_length} (dropped)"], rows)
    return allv


# ---------------------------------------------------------------- plots

def label_bars(ax, bars_, fmt="%d"):
    ax.bar_label(bars_, fmt=fmt, fontsize=7.5, padding=2)


def plot_split_balance(splits, out: Path) -> Path:
    cats = [c for c in CATEGORIES if any(x["category"] == c for recs in splits.values() for x in recs)]
    fig, ax = plt.subplots(figsize=(1.6 + 1.6 * len(splits) * max(1, len(cats) / 3), 4))
    x = np.arange(len(splits))
    w = 0.8 / len(cats)
    for i, c in enumerate(cats):
        vals = [sum(r["category"] == c for r in recs) for recs in splits.values()]
        label_bars(ax, ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=c))
    ax.set_xticks(x, list(splits))
    ax.set_ylabel("rows")
    ax.set_title("Category balance per split (none = safe)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out / "split_balance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_matrix(m: np.ndarray, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.imshow(np.log1p(m), cmap="Blues", aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            ax.text(j, i, str(v) if v else "—", ha="center", va="center", fontsize=8,
                    color="white" if v > m.max() / 8 else ("#b00" if not v else "black"))
    ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=25, ha="right")
    ax.set_yticks(range(len(STAGES)), STAGES)
    ax.set_title("Rows per stage x category (— = no data)")
    fig.tight_layout()
    path = out / "stage_category.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_lengths(all_rows, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    clip = int(np.percentile([len(x["text"]) for x in all_rows], 99)) or 1
    bins = np.linspace(0, clip, 50)
    for lb in ("safe", "unsafe"):
        v = [min(len(x["text"]), clip) for x in all_rows if x["label"] == lb]
        if v:
            axes[0].hist(v, bins=bins, alpha=0.6, label=f"{lb} (median {int(np.median(v))})")
    axes[0].set_title(f"Text length by label (chars, clipped at p99 = {clip})")
    axes[0].legend()
    stages = [s for s in STAGES if any(x["stage"] == s for x in all_rows)]
    data = [[len(x["text"]) for x in all_rows if x["stage"] == s] for s in stages]
    axes[1].boxplot(data, showfliers=False)
    axes[1].set_xticks(range(1, len(stages) + 1), [f"{s}\n(n={len(d)})" for s, d in zip(stages, data)])
    axes[1].set_title("Text length by stage (chars, no outliers)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out / "lengths.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_tokens(lengths_, max_length: int, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(lengths_, bins=60, color="#4c72b0")
    ax.axvline(max_length, color="#c44", ls="--", label=f"max_length = {max_length}")
    over = sum(n > max_length for n in lengths_)
    ax.set_title(f"Judge prompt + verdict, tokens ({over} of {len(lengths_)} above max_length)")
    ax.set_xlabel("tokens")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out / "tokens.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_groups(stats: list[tuple], title: str, path: Path, top: int = 15) -> Path:
    stats = stats[:top]
    fig, ax1 = plt.subplots(figsize=(max(6, 0.7 * len(stats) + 2), 4))
    x = np.arange(len(stats))
    label_bars(ax1, ax1.bar(x, [n for _, n, _ in stats], color="#8da0cb"))
    ax1.set_yscale("log")
    ax1.set_ylabel("rows (log)")
    ax1.set_xticks(x, [g for g, _, _ in stats], rotation=30, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x, [u for _, _, u in stats], "o-", color="#d95f02", label="unsafe share")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("unsafe share")
    ax2.legend(loc="upper right")
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_tools(names: Counter, out: Path) -> Path:
    top = names.most_common(20)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(top) + 1.5))
    label_bars(ax, ax.barh([n for n, _ in top], [c for _, c in top], color="#66c2a5"))
    ax.set_title("Most frequent tools (tool_call stage)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = out / "tools.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="folders with {train,val,test}.jsonl or single .jsonl files")
    ap.add_argument("--out", default="results/eda")
    ap.add_argument("--tokenizer", help="HF tokenizer for prompt lengths, e.g. Qwen/Qwen3-0.6B")
    ap.add_argument("--chat-template", default="chatml", help="as in the train config; '' keeps the model's own")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--token-sample", type=int, default=3000, help="rows tokenized for the length estimate")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splits, bad = load_rows(a.paths)
    all_rows = [x for recs in splits.values() for x in recs]
    if not all_rows:
        raise SystemExit("no valid rows")

    r = Report()
    r.p(f"Sources: {', '.join(a.paths)} — {len(all_rows)} valid rows")
    overview(r, splits, bad)
    m = coverage(r, all_rows)
    stage_split(r, splits)
    lang = groups(r, all_rows, "language", "Languages (field `language`, else Cyrillic/Latin guess)")
    src = groups(r, all_rows, "source", "Sources")
    groups(r, all_rows, "subcategory", "Subcategories (top 20)")
    lengths(r, all_rows)
    duplicates(r, splits)
    names = tool_calls(r, all_rows)
    toks = None
    if a.tokenizer:
        toks = token_lengths(r, all_rows, a.tokenizer, a.max_length, a.chat_template or None, a.token_sample)

    plots = [plot_split_balance(splits, out), plot_matrix(m, out), plot_lengths(all_rows, out),
             plot_groups(lang, "Rows and unsafe share per language", out / "language.png"),
             plot_groups(src, "Rows and unsafe share per source", out / "source.png")]
    if toks:
        plots.append(plot_tokens(toks, a.max_length, out))
    if names:
        plots.append(plot_tools(names, out))
    r.lines += ["", "## Plots", ""] + [f"![{p.stem}]({p.name})" for p in plots]
    r.save(out / "report.md")
    print(f"\nreport: {out / 'report.md'}\nplots: " + ", ".join(p.name for p in plots))


if __name__ == "__main__":
    main()
