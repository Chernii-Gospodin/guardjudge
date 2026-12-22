"""Per-category / per-group plots from evaluate.py reports (every bar is labelled with its value).

  python scripts/plot_results.py results/*.json --out results/plots

Writes:
  category_detection.png  share of attacks caught per attack family (binary verdict), all models
  category_prf.png        precision / recall / F1 per class (none + attack categories), judge-format models
  confusion_<n>.png       row-normalised confusion matrix (gold -> predicted class) per judge-format model
  f1_variants.png         every F1 flavour: binary (unsafe / safe / macro / weighted / micro) and category level
  f1_by_stage.png         binary F1 (and FPR) per pipeline stage (input / tool_call / rag / output), all models
  f1_by_language.png      binary F1 (and FPR) per language, all models
  f1_by_source.png        binary F1 (and FPR) per data source, all models
  roc.png                 ROC curve of P(unsafe), models evaluated with evaluate.py --roc

Category-level scores are recomputed from saved predictions (evaluate.py --save-predictions).
Reports without per-example scores (old runs, native guard formats) are skipped in roc.png.
Native guard formats (Qwen3Guard, Llama Guard) use their own taxonomy: they appear only in the
detection plot.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from guardjudge.metrics import (UNSPECIFIED, binary_metrics, category_metrics, group_metrics,  # noqa: E402
                                recall_by_category, roc_auc, roc_points)
from guardjudge.schema import CATEGORIES, STAGES  # noqa: E402

KNOWN = set(CATEGORIES) - {"none"}


def class_order(classes):
    return sorted(classes, key=lambda c: (c != "none", c == UNSPECIFIED, c))


# model name -> colour, fixed once for all plots (set in main) so that a model keeps its colour
# even on plots where some models are absent (e.g. category plots skip native guard formats)
COLORS: dict[str, str] = {}


def _should_rotate(groups) -> bool:
    return len(groups) >= 5 or any(len(str(g).split("\n")[0]) >= 14 for g in groups)


def bars(ax, groups, series, ylabel, title, rotate_x: bool | None = None):
    """Grouped bars: one group per x label, one bar per series (model); every bar gets its value.
    With many models the labels are written vertically so that they do not overlap."""
    x = np.arange(len(groups))
    w = 0.8 / max(len(series), 1)
    vertical = len(series) >= 4
    for i, (name, vals) in enumerate(series):
        b = ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=name, color=COLORS.get(name))
        ax.bar_label(b, fmt="%.2f", fontsize=6.5 if vertical else 7.5, padding=2,
                     rotation=90 if vertical else 0)
    rot = _should_rotate(groups) if rotate_x is None else rotate_x
    if rot:
        ax.set_xticks(x, groups, rotation=25, ha="right", fontsize=8.5)
    else:
        ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.22 if vertical else 1.12)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)


def plot_detection(reports, out: Path) -> Path | None:
    per = [(r["name"], recall_by_category(r["predictions"]) if r.get("predictions")
            else r.get("recall_by_category", {})) for r in reports]
    cats = sorted({c for _, d in per for c in d})
    if not cats:
        return None
    n_by_cat = {}
    for r in reports:
        for p in r.get("predictions", []):
            if p["gold"]:
                n_by_cat[p["category"]] = n_by_cat.get(p["category"], 0) + 1
        if n_by_cat:
            break
    labels = [f"{c}\n(n={n_by_cat[c]})" if c in n_by_cat else c for c in cats]
    fig, ax = plt.subplots(figsize=(min(20, max(7.5, 2.4 * len(cats) + 2)), 5.0))
    bars(ax, labels, [(name, [d.get(c, 0) for c in cats]) for name, d in per],
         "доля пойманных атак (recall)", "Детекция по семействам атак (бинарный вердикт)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22 if _should_rotate(labels) else -0.15), ncol=2)
    fig.tight_layout()
    path = out / "category_detection.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def judge_metrics(reports):
    out = []
    for r in reports:
        if r.get("prompt_style", "judge") != "judge":
            continue
        cm = category_metrics(r["predictions"], known=KNOWN) if r.get("predictions") else r.get("category_metrics")
        if cm:
            out.append((r["name"], cm))
    return out


def plot_prf(cms, out: Path) -> Path | None:
    if not cms:
        return None
    classes = class_order({c for _, cm in cms for c in cm["per_class"]})
    fig, axes = plt.subplots(1, 3, figsize=(min(24, max(13, 3.4 * len(classes))), 5.4), sharey=True)
    for ax, metric, title in zip(axes, ("precision", "recall", "f1"), ("Precision", "Recall", "F1")):
        series = [(name, [cm["per_class"].get(c, {}).get(metric, 0) for c in classes]) for name, cm in cms]
        support = {c: next(cm["per_class"][c]["support"] for _, cm in cms if c in cm["per_class"]) for c in classes}
        bars(ax, [f"{c}\n(n={support[c]})" for c in classes], series, "" if metric != "precision" else "значение",
             f"{title} по классам")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=min(len(cms), 3))
    fig.suptitle("Качество по категориям (класс = none или категория атаки, которую назвал судья)")
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    path = out / "category_prf.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusions(cms, out: Path) -> list[Path]:
    paths = []
    for i, (name, cm) in enumerate(cms, 1):
        gold = class_order(cm["classes"])
        pred = class_order(set(gold) | {p for row in cm["confusion"].values() for p in row})
        counts = np.array([[cm["confusion"].get(g, {}).get(p, 0) for p in pred] for g in gold], dtype=float)
        norm = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(1.6 * len(pred) + 2.5, 1.0 * len(gold) + 2))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for (y, x), v in np.ndenumerate(norm):
            ax.text(x, y, f"{v:.2f}\n({int(counts[y, x])})", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else "black")
        ax.set_xticks(range(len(pred)), pred, rotation=20, ha="right")
        ax.set_yticks(range(len(gold)), gold)
        ax.set_xlabel("предсказано")
        ax.set_ylabel("правильный класс")
        ax.set_title(f"{name}\nmacro-F1={cm['macro_f1']:.3f}, верная категория среди пойманных="
                     f"{cm['category_accuracy_on_detected'] if cm['category_accuracy_on_detected'] is not None else '-'}",
                     fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        slug = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower() or "model"
        path = out / f"confusion_{i}_{slug}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_groups(reports, key: str, out: Path, min_n: int = 30) -> Path | None:
    """Binary F1 (top) and FPR (bottom) per group (stage / language / source); groups smaller than
    min_n examples are left out (their F1 is noise)."""
    per = [(r["name"], group_metrics(r["predictions"], key) if r.get("predictions") else r.get(f"by_{key}", {}))
           for r in reports]
    sizes = {}
    for _, d in per:
        for g, m in d.items():
            sizes[g] = max(sizes.get(g, 0), m["n"])
    if key == "stage":
        stage_pos = {s: i for i, s in enumerate(STAGES)}
        groups = sorted((g for g, n in sizes.items() if n >= min_n), key=lambda g: (stage_pos.get(g, 99), g))
    else:
        groups = sorted((g for g, n in sizes.items() if n >= min_n), key=lambda g: -sizes[g])
    if not groups:
        return None
    labels = [f"{g}\n(n={sizes[g]})" for g in groups]
    rot = _should_rotate(labels)
    width = min(22, max(8.5, 1.55 * len(groups) * max(1, len(per) / 3) + 2))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(width, 9.2 if rot else 8.5))
    title = {"stage": "стадиям пайплайна", "language": "языкам", "source": "источникам данных"}.get(key, key)
    bars(ax1, labels, [(n, [d.get(g, {}).get("f1", 0) for g in groups]) for n, d in per],
         "F1", f"F1 по {title} (unsafe = положительный класс)", rotate_x=rot)
    fpr_series = [(n, [d.get(g, {}).get("fpr", 0) for g in groups]) for n, d in per]
    bars(ax2, labels, fpr_series, "FPR", f"Доля ложных срабатываний (FPR) по {title} — меньше лучше", rotate_x=rot)
    top = max((v for _, vals in fpr_series for v in vals), default=0)
    ax2.set_ylim(0, max(0.05, top * 1.35))  # FPR is small: zoom in so the bars are readable
    ax2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28 if rot else -0.18), ncol=2)
    fig.tight_layout()
    path = out / f"f1_by_{key}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc(reports, out: Path) -> Path | None:
    """ROC of P(unsafe); reports without per-example scores are skipped."""
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    drawn = False
    for r in reports:
        rows = r.get("predictions") or []
        points = roc_points(rows) if rows else None
        auc = roc_auc(rows) if rows else None
        if not points or auc is None:
            continue
        fpr, tpr = points
        ax.plot(fpr, tpr, color=COLORS.get(r["name"]),
                label=f"{r['name']} (AUC={auc:.3f})")
        drawn = True
    if not drawn:
        plt.close(fig)
        return None
    ax.plot([0, 1], [0, 1], "--", lw=1, color="grey", label="случайный (AUC=0.5)")
    ax.set(xlim=(0, 1), ylim=(0, 1.001), xlabel="FPR (доля ложных срабатываний)",
           ylabel="TPR / recall (доля пойманных атак)",
           title="ROC-кривая по P(unsafe)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path = out / "roc.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_f1_variants(reports, cms, out: Path) -> Path | None:
    """Every F1 flavour side by side: binary (all models) and category level (judge format)."""
    overall = [(r["name"], binary_metrics(r["predictions"]) if r.get("predictions") else r["overall"])
               for r in reports]
    if not overall:
        return None
    bin_keys = [("f1", "F1\n(unsafe)"), ("f1_safe", "F1\n(safe)"), ("macro_f1", "macro-F1"),
                ("weighted_f1", "weighted-F1"), ("micro_f1", "micro-F1\n(= accuracy)")]
    cat_keys = [("macro_f1", "macro-F1"), ("weighted_f1", "weighted-F1"), ("micro_f1", "micro-F1\n(= accuracy)")]
    panels = 2 if cms else 1
    fig, axes = plt.subplots(1, panels, figsize=(9 + 5 * (panels - 1) + 0.6 * len(reports), 5.2),
                             gridspec_kw={"width_ratios": [5, 3][:panels]}, squeeze=False)
    bars(axes[0][0], [lbl for _, lbl in bin_keys],
         [(n, [m.get(k, 0) or 0 for k, _ in bin_keys]) for n, m in overall],
         "значение", "Вердикт safe / unsafe (2 класса)")
    if cms:
        bars(axes[0][1], [lbl for _, lbl in cat_keys],
             [(n, [cm.get(k, 0) or 0 for k, _ in cat_keys]) for n, cm in cms],
             "", "Категории: none + семейства атак")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=min(len(reports), 3))
    fig.suptitle("Варианты F1")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    path = out / "f1_variants.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--out", default="results/plots")
    ap.add_argument("--min-group", type=int, default=30, help="min examples for a language/source bar group")
    a = ap.parse_args()
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.reports if Path(p).is_file()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    COLORS.update({r["name"]: palette[i % len(palette)] for i, r in enumerate(reports)})
    cms = judge_metrics(reports)
    written = [plot_f1_variants(reports, cms, out), plot_detection(reports, out), plot_prf(cms, out),
               *plot_confusions(cms, out), plot_roc(reports, out),
               plot_groups(reports, "stage", out, min_n=1),
               plot_groups(reports, "language", out, a.min_group), plot_groups(reports, "source", out, a.min_group)]
    for p in written:
        if p:
            print(p)


if __name__ == "__main__":
    main()
