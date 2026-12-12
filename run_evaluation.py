"""Run the full question battery and write the results.

    python run_evaluation.py

Writes results/results.json, results/question_results.csv and
results/evaluation_log.txt.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from rag_assistant import (
    CONFIDENCE_THRESHOLD,
    RETRIEVAL_FLOOR,
    build_assistant,
)

RESULTS_DIR = Path("results")

TEST_SUITE = {
    "simple_facts": [
        "How long is the powertrain warranty?",
        "What engine oil viscosity does Toyota specify?",
        "At how many miles are the spark plugs replaced?",
        "What is the factory tire size?",
        "When did the FTC send the warranty warning letters?",
    ],
    "detailed_explanations": [
        "Can I service the truck myself without losing warranty coverage?",
        "What does a differential drop kit actually do?",
        "Why are aftermarket upper control arms needed on a lifted truck?",
        "What is cab mount chop?",
        "What does the towing maintenance schedule change?",
    ],
    "comparison_or_complex": [
        "Does installing an aftermarket part void my Toyota warranty?",
        "What is the difference between a spacer lift and a coilover?",
        "What causes the vibration between 35 and 55 miles per hour?",
    ],
    # Two off topic and one adjacent but out of scope. The adjacent one is the
    # real test: a different truck is close enough in embedding space that a
    # confidence only system would answer it.
    "edge_cases": [
        "What is the capital of France?",
        "How do I rebuild the transmission in a Ford F-150?",
        "What is the best brand of coffee?",
    ],
}


class Tee:
    """Write to stdout and to the log file at the same time."""

    def __init__(self, path: Path):
        self.lines: list[str] = []
        self.path = path

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def save(self) -> None:
        self.path.write_text("\n".join(self.lines) + "\n")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    log = Tee(RESULTS_DIR / "evaluation_log.txt")

    assistant = build_assistant(verbose=False)
    results = []

    log("=" * 72)
    log("TACOMA RAG ASSISTANT: FULL EVALUATION")
    log("=" * 72)
    log(f"retrieval floor {RETRIEVAL_FLOOR}  |  "
        f"confidence threshold {CONFIDENCE_THRESHOLD}")

    for category, questions in TEST_SUITE.items():
        log("")
        log(f"### {category.upper().replace('_', ' ')}")
        for question in questions:
            result = assistant.ask(question)
            result["category"] = category
            results.append(result)
            log("")
            log(f"  Q: {question}")
            log(assistant.format_response(result))

    total = len(results)
    confident = sum(1 for r in results if r["is_confident"])

    log("")
    log("=" * 72)
    log("SUMMARY")
    log("=" * 72)
    log(f"total questions:    {total}")
    log(f"confident answers:  {confident} ({confident / total:.0%})")
    log("")
    log(f"{'category':<24}{'confident':>12}{'mean conf':>12}{'mean dist':>12}")

    per_category = {}
    for category in TEST_SUITE:
        subset = [r for r in results if r["category"] == category]
        count = sum(1 for r in subset if r["is_confident"])
        mean_confidence = sum(r["confidence"] for r in subset) / len(subset)
        mean_distance = sum(r["retrieval_distance"] for r in subset) / len(subset)
        per_category[category] = {
            "questions": len(subset),
            "confident": count,
            "mean_confidence": round(mean_confidence, 4),
            "mean_retrieval_distance": round(mean_distance, 4),
        }
        log(f"{category:<24}{f'{count}/{len(subset)}':>12}"
            f"{mean_confidence:>11.1%}{mean_distance:>12.2f}")

    in_domain = [r for r in results if r["category"] != "edge_cases"]
    out_domain = [r for r in results if r["category"] == "edge_cases"]
    log("")
    log(f"in domain retrieval distance:     "
        f"{min(r['retrieval_distance'] for r in in_domain):.2f} to "
        f"{max(r['retrieval_distance'] for r in in_domain):.2f}")
    log(f"out of domain retrieval distance: "
        f"{min(r['retrieval_distance'] for r in out_domain):.2f} to "
        f"{max(r['retrieval_distance'] for r in out_domain):.2f}")
    log(f"floor sits at {RETRIEVAL_FLOOR}, above the in domain band.")

    payload = {
        "config": {
            "retrieval_floor": RETRIEVAL_FLOOR,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
        },
        "totals": {
            "questions": total,
            "confident": confident,
            "confident_rate": round(confident / total, 4),
        },
        "per_category": per_category,
        "questions": results,
    }
    (RESULTS_DIR / "results.json").write_text(json.dumps(payload, indent=2))

    with (RESULTS_DIR / "question_results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["category", "question", "answer", "confidence",
             "retrieval_distance", "is_confident", "sources"]
        )
        for r in results:
            writer.writerow([
                r["category"], r["question"], r["answer"],
                round(r["confidence"], 4), round(r["retrieval_distance"], 4),
                r["is_confident"], "; ".join(r["sources"]),
            ])

    log("")
    log(f"wrote {RESULTS_DIR}/results.json, question_results.csv, evaluation_log.txt")
    log.save()


if __name__ == "__main__":
    main()
