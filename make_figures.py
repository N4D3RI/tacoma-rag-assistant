"""Build the figures from the saved results.

    python build_index.py
    python run_evaluation.py
    python vocabulary_experiment.py
    python make_figures.py

Reads results/*.json and writes figures/*.png. Runs no models.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

CATEGORY_LABELS = {
    "simple_facts": "simple facts",
    "detailed_explanations": "detailed\nexplanations",
    "comparison_or_complex": "comparison\nor complex",
    "edge_cases": "edge cases\n(out of scope)",
}
IN_DOMAIN_COLOR = "#2f6f9f"
OUT_DOMAIN_COLOR = "#b4553a"
GATE_COLOR = "#8a8a8a"


def load(name: str) -> dict:
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the scripts above first.")
    return json.loads(path.read_text())


def figure_retrieval_distance(results: dict) -> None:
    """Every question's retrieval distance, with the floor drawn across it.

    This is the figure that justifies the number 0.90. The in domain and out of
    domain bands do not overlap, and the floor sits in the gap.
    """
    questions = results["questions"]
    floor = results["config"]["retrieval_floor"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for index, item in enumerate(questions):
        out_of_domain = item["category"] == "edge_cases"
        ax.barh(
            index,
            item["retrieval_distance"],
            color=OUT_DOMAIN_COLOR if out_of_domain else IN_DOMAIN_COLOR,
            height=0.65,
        )

    ax.axvline(floor, color=GATE_COLOR, linestyle="--", linewidth=1.6)
    ax.text(floor + 0.01, -0.9, f"retrieval floor {floor}", color=GATE_COLOR, fontsize=9)

    ax.set_yticks(range(len(questions)))
    ax.set_yticklabels(
        [q["question"][:52] + ("..." if len(q["question"]) > 52 else "")
         for q in questions],
        fontsize=8,
    )
    ax.invert_yaxis()
    ax.set_xlabel("cosine distance to the nearest chunk")
    ax.set_title("Retrieval distance per question, in domain vs out of domain")
    ax.set_xlim(0, 1.05)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=IN_DOMAIN_COLOR),
        plt.Rectangle((0, 0), 1, 1, color=OUT_DOMAIN_COLOR),
    ]
    ax.legend(handles, ["in domain", "out of domain"], loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "retrieval_distance_per_question.png", dpi=150)
    plt.close(fig)


def figure_two_gates(results: dict) -> None:
    """Confidence against retrieval distance, with both gates drawn.

    The quadrants are the argument for using two gates instead of one. Points
    to the right of the vertical line are refused before the reader model runs.
    Points below the horizontal line reached the reader and produced nothing
    worth saying.
    """
    questions = results["questions"]
    floor = results["config"]["retrieval_floor"]
    threshold = results["config"]["confidence_threshold"]

    fig, ax = plt.subplots(figsize=(8, 6))
    for item in questions:
        out_of_domain = item["category"] == "edge_cases"
        ax.scatter(
            item["retrieval_distance"],
            item["confidence"],
            s=70,
            color=OUT_DOMAIN_COLOR if out_of_domain else IN_DOMAIN_COLOR,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )

    ax.axvline(floor, color=GATE_COLOR, linestyle="--", linewidth=1.6)
    ax.axhline(threshold, color=GATE_COLOR, linestyle=":", linewidth=1.6)
    ax.text(floor - 0.015, 0.62, f"retrieval floor {floor}", rotation=90,
            ha="right", va="top", color=GATE_COLOR, fontsize=9)
    ax.text(0.02, threshold + 0.015, f"confidence threshold {threshold}",
            color=GATE_COLOR, fontsize=9)

    ax.set_xlabel("retrieval distance")
    ax.set_ylabel("extractive QA confidence")
    ax.set_title("The two gates, and what each one catches")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.03, 1.03)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=IN_DOMAIN_COLOR),
        plt.Line2D([], [], marker="o", linestyle="", color=OUT_DOMAIN_COLOR),
    ]
    ax.legend(handles, ["in domain", "out of domain"], loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "two_gate_scatter.png", dpi=150)
    plt.close(fig)


def figure_per_category(results: dict) -> None:
    per_category = results["per_category"]
    names = list(per_category)
    labels = [CATEGORY_LABELS[n] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    rates = [
        per_category[n]["confident"] / per_category[n]["questions"] for n in names
    ]
    colors = [OUT_DOMAIN_COLOR if n == "edge_cases" else IN_DOMAIN_COLOR for n in names]
    axes[0].bar(labels, rates, color=colors)
    for index, name in enumerate(names):
        axes[0].text(
            index,
            rates[index] + 0.03,
            f"{per_category[name]['confident']}/{per_category[name]['questions']}",
            ha="center",
            fontsize=9,
        )
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("share answered confidently")
    axes[0].set_title("Confident answers by question type")

    confidences = [per_category[n]["mean_confidence"] for n in names]
    axes[1].bar(labels, confidences, color=colors)
    for index, value in enumerate(confidences):
        axes[1].text(index, value + 0.02, f"{value:.0%}", ha="center", fontsize=9)
    axes[1].axhline(
        results["config"]["confidence_threshold"],
        color=GATE_COLOR,
        linestyle=":",
        linewidth=1.5,
    )
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("mean confidence")
    axes[1].set_title("Mean confidence by question type")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "performance_by_category.png", dpi=150)
    plt.close(fig)


def figure_vocabulary(experiment: dict) -> None:
    depths = sorted(int(d) for d in experiment["original"])
    original = [experiment["original"][str(d)]["hits"] for d in depths]
    revised = [experiment["revised"][str(d)]["hits"] for d in depths]
    total = experiment["original"][str(depths[0])]["of"]

    width = 0.38
    positions = range(len(depths))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([p - width / 2 for p in positions], original, width,
           label="original corpus", color=OUT_DOMAIN_COLOR)
    ax.bar([p + width / 2 for p in positions], revised, width,
           label="user vocabulary added", color=IN_DOMAIN_COLOR)

    for position, value in zip(positions, original, strict=True):
        ax.text(position - width / 2, value + 0.08, str(value), ha="center", fontsize=9)
    for position, value in zip(positions, revised, strict=True):
        ax.text(position + width / 2, value + 0.08, str(value), ha="center", fontsize=9)

    ax.set_xticks(list(positions))
    ax.set_xticklabels([f"n_results={d}" for d in depths])
    ax.set_ylim(0, total + 0.8)
    ax.set_ylabel(f"probe questions answered correctly (of {total})")
    ax.set_title("The corpus was the bottleneck, not the retriever")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "vocabulary_experiment.png", dpi=150)
    plt.close(fig)


def figure_chunking(stats: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    axes[0].hist(stats["chunk_lengths"], bins=12, color=IN_DOMAIN_COLOR,
                 edgecolor="white")
    axes[0].axvline(stats["chunk_size"], color=GATE_COLOR, linestyle="--", linewidth=1.5)
    axes[0].text(stats["chunk_size"] - 8, axes[0].get_ylim()[1] * 0.92,
                 f"target {stats['chunk_size']}", rotation=90, ha="right",
                 color=GATE_COLOR, fontsize=9)
    axes[0].set_xlabel("chunk length in characters")
    axes[0].set_ylabel("chunks")
    axes[0].set_title("Chunk length, sentence boundaries respected")

    names = list(stats["chunks_per_document"])
    counts = [stats["chunks_per_document"][n] for n in names]
    axes[1].barh(names, counts, color=IN_DOMAIN_COLOR)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("chunks")
    axes[1].set_title("Chunks per document")
    axes[1].tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "chunking.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)

    results = load("results.json")
    experiment = load("vocabulary_experiment.json")
    stats = load("chunking_stats.json")

    figure_retrieval_distance(results)
    figure_two_gates(results)
    figure_per_category(results)
    figure_vocabulary(experiment)
    figure_chunking(stats)

    for path in sorted(FIGURES_DIR.glob("*.png")):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
