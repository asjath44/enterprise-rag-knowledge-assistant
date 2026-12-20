"""Generate report figures from the real evaluation results.

Run after eval/run_eval.py:
    python reports/make_figures.py
Requires matplotlib (dev dependency). All numbers come from
eval/results.json and eval/results.csv — nothing is hand-entered.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

NAVY, TEAL, AMBER, GREY = "#0f2a5c", "#0e9f8a", "#e8a13a", "#8a94a6"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.dpi": 200,
    }
)


def save(fig, name):
    path = FIG / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def architecture():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    boxes = [
        (0.2, 1.7, 1.7, 1.2, "Documents\nPDF · MD · TXT · Web", NAVY),
        (2.2, 1.7, 1.7, 1.2, "Ingest + chunk\nsection / page\nmetadata", TEAL),
        (4.2, 1.7, 1.9, 1.2, "Hybrid retrieval\nBM25 + TF-IDF vector\n+ reranking", NAVY),
        (6.4, 2.6, 1.7, 1.1, "Cited answer\nextractive (offline)\nor optional LLM", TEAL),
        (6.4, 0.7, 1.7, 1.1, "Refusal\nwhen sources\nare silent", AMBER),
        (8.4, 1.7, 1.4, 1.2, "Feedback +\nadmin queue\nfailed questions", NAVY),
    ]
    for x, y, w, h, label, color in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                facecolor=color, edgecolor="none",
            )
        )
        ax.text(
            x + w / 2, y + h / 2, label,
            ha="center", va="center", color="white", fontsize=8.5,
            fontweight="bold",
        )
    arrows = [
        ((1.9, 2.3), (2.2, 2.3)), ((3.9, 2.3), (4.2, 2.3)),
        ((6.1, 2.6), (6.4, 3.0)), ((6.1, 2.0), (6.4, 1.3)),
        ((8.1, 3.0), (8.7, 2.9)), ((8.1, 1.3), (8.7, 1.8)),
    ]
    for start, end in arrows:
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="->", mutation_scale=14,
                color=GREY, linewidth=1.6,
            )
        )
    ax.text(
        5, 4.35, "Enterprise RAG Knowledge Assistant — system architecture",
        ha="center", fontsize=13, fontweight="bold", color=NAVY,
    )
    ax.text(
        5, 0.25,
        "Interfaces: Streamlit chat UI · FastAPI API · CLI — one shared core package",
        ha="center", fontsize=9, color=GREY,
    )
    save(fig, "architecture.png")


def metrics_summary(metrics):
    labels = [
        "Recall@5", "Citation\naccuracy", "Keyword coverage\n(faithfulness proxy)",
        "Citation\ncoverage", "Refusal\naccuracy",
    ]
    values = [
        metrics["recall_at_5"], metrics["citation_accuracy"],
        metrics["answer_keyword_coverage_proxy"], metrics["citation_coverage"],
        metrics["refusal_accuracy"],
    ]
    colors = [TEAL if v >= 0.95 else AMBER for v in values]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bars = ax.bar(labels, values, color=colors, edgecolor=NAVY, linewidth=0.8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(
        f"Evaluation on {metrics['questions_total']} golden questions "
        f"({metrics['answerable']} answerable, {metrics['unanswerable']} unanswerable)"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.1%}", (bar.get_x() + bar.get_width() / 2, value),
            textcoords="offset points", xytext=(0, 4),
            ha="center", fontweight="bold", color=NAVY,
        )
    save(fig, "metrics_summary.png")


def latency(rows, metrics):
    values = [float(r["latency_ms"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(values, bins=12, color=TEAL, edgecolor=NAVY, linewidth=0.7)
    for value, label, color in [
        (metrics["latency_ms_p50"], "p50", NAVY),
        (metrics["latency_ms_p95"], "p95", AMBER),
    ]:
        ax.axvline(value, color=color, linestyle="--", linewidth=1.8,
                   label=f"{label} = {value:.2f} ms")
    ax.set_xlabel("Latency per question (ms, offline extractive mode)")
    ax.set_ylabel("Questions")
    ax.set_title("Answer latency distribution (golden set, this machine)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    save(fig, "latency_distribution.png")


def category_and_chunks(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    cats = metrics["recall_by_category"]
    axes[0].barh(list(cats.keys()), list(cats.values()), color=TEAL,
                 edgecolor=NAVY, linewidth=0.7)
    axes[0].set_xlim(0, 1.15)
    axes[0].set_xlabel("Recall@5")
    axes[0].set_title("Recall@5 by category")
    axes[0].grid(axis="x", alpha=0.25)
    for i, value in enumerate(cats.values()):
        axes[0].annotate(f"{value:.0%}", (value, i), xytext=(4, 0),
                         textcoords="offset points", va="center",
                         fontweight="bold", color=NAVY)

    comp = metrics["chunk_size_comparison"]
    sizes = list(comp.keys())
    x = range(len(sizes))
    width = 0.36
    axes[1].bar([i - width / 2 for i in x],
                [comp[s]["recall_at_5"] for s in sizes], width,
                label="Recall@5", color=NAVY)
    axes[1].bar([i + width / 2 for i in x],
                [comp[s]["citation_accuracy"] for s in sizes], width,
                label="Citation accuracy", color=AMBER)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([f"{s} chars" for s in sizes])
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Chunk-size comparison (actually run)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "recall_by_category_and_chunk_size.png")


def main():
    metrics = json.loads((ROOT / "eval" / "results.json").read_text())
    with (ROOT / "eval" / "results.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    architecture()
    metrics_summary(metrics)
    latency(rows, metrics)
    category_and_chunks(metrics)


if __name__ == "__main__":
    main()
