"""The vocabulary experiment: why the first version of this assistant scored 0/6.

    python vocabulary_experiment.py

Rebuilds the index twice, once against the original knowledge base and once
against the revised one, and runs the same six question probe set against both
at every retrieval depth from 1 to 4.

The finding this reproduces is the most useful thing in the project. The first
knowledge base was factually correct and scored zero. Retrieval was not broken.
The documents simply never used the words an owner types. "Viscosity" appeared
nowhere in the corpus, so "What engine oil viscosity does Toyota specify?"
returned a passage about differential oil at 75 percent confidence.

The fix was in the corpus, not the retriever: five passages were rewritten to
carry the user's term alongside the manufacturer's value.

Writes results/vocabulary_experiment.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

import knowledge_base as kb_revised
import knowledge_base_original as kb_original
from rag_assistant import (
    EMBEDDING_MODEL,
    RAGAssistant,
    build_chunks,
    load_qa_model,
)

RESULTS_DIR = Path("results")

# Each probe is a question an owner would actually type, paired with the string
# that has to appear in the answer for it to count as correct.
PROBE_SET = [
    ("What engine oil viscosity does Toyota specify?", "0W-20"),
    ("What is the factory tire size?", "265/70R16"),
    ("What does the towing maintenance schedule change?", "differential"),
    ("What is the difference between a spacer lift and a coilover?", "damping"),
    ("What causes the vibration between 35 and 55 miles per hour?", "needle bearing"),
    (
        "Can I service the truck myself without losing warranty coverage?",
        "any automotive service provider",
    ),
]

DEPTHS = [1, 2, 3, 4]


def build_assistant_for(kb: dict, name: str, qa_model) -> RAGAssistant:
    documents, metadatas, ids = build_chunks(kb)

    client = chromadb.Client()
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    try:
        client.delete_collection(name)
    except Exception:
        pass

    collection = client.create_collection(name=name, embedding_function=embedding_function)
    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    return RAGAssistant(collection, qa_model)


def evaluate(assistant: RAGAssistant, label: str) -> dict:
    print("=" * 76)
    print(f"KNOWLEDGE BASE: {label}")
    print("=" * 76)

    by_depth = {}
    for depth in DEPTHS:
        hits = 0
        rows = []
        for question, expected in PROBE_SET:
            result = assistant.ask(question, n_results=depth)
            correct = expected.lower() in result["answer"].lower()
            hits += correct
            rows.append(
                {
                    "question": question,
                    "expected": expected,
                    "answer": result["answer"],
                    "confidence": round(result["confidence"], 4),
                    "retrieval_distance": round(result["retrieval_distance"], 4),
                    "correct": bool(correct),
                }
            )

        by_depth[depth] = {"hits": hits, "of": len(PROBE_SET), "rows": rows}
        print(f"\nn_results={depth}:  {hits}/{len(PROBE_SET)}")
        for row in rows:
            marker = "OK  " if row["correct"] else "MISS"
            print(f"   {marker} {row['confidence']:6.1%}  {row['answer'][:56]}")

    return by_depth


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    qa_model = load_qa_model()

    original = evaluate(
        build_assistant_for(kb_original.knowledge_base, "probe_original", qa_model),
        "ORIGINAL, before the vocabulary rewrite",
    )
    print()
    revised = evaluate(
        build_assistant_for(kb_revised.knowledge_base, "probe_revised", qa_model),
        "REVISED, user vocabulary added",
    )

    best_original = max(v["hits"] for v in original.values())
    best_revised = max(v["hits"] for v in revised.values())

    print()
    print("=" * 76)
    print("RESULT")
    print("=" * 76)
    print(f"{'depth':<10}{'original':>12}{'revised':>12}")
    for depth in DEPTHS:
        before, after = f"{original[depth]['hits']}/6", f"{revised[depth]['hits']}/6"
        print(f"{depth:<10}{before:>12}{after:>12}")
    print("-" * 76)
    print(f"best: {best_original}/6 -> {best_revised}/6")
    print()
    print("Retrieval was never the problem. The corpus did not contain the words")
    print("the questions used. No amount of chunking or threshold tuning recovers")
    print("a term that is not in the text.")

    (RESULTS_DIR / "vocabulary_experiment.json").write_text(
        json.dumps(
            {
                "probe_set": [
                    {"question": q, "expected": e} for q, e in PROBE_SET
                ],
                "original": original,
                "revised": revised,
                "best_original": best_original,
                "best_revised": best_revised,
            },
            indent=2,
        )
    )
    print(f"\nwrote {RESULTS_DIR}/vocabulary_experiment.json")


if __name__ == "__main__":
    main()
