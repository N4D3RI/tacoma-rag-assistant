"""Chunk the knowledge base, index it, and report what the chunker produced.

    python build_index.py

Writes results/chunking_stats.json. Run this before run_evaluation.py if you
want to see the chunk distribution on its own, though run_evaluation.py builds
the index itself.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from knowledge_base import knowledge_base
from rag_assistant import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    build_chunks,
    build_collection,
    chunk_document,
)

RESULTS_DIR = Path("results")


def main() -> None:
    documents, metadatas, _ = build_chunks()
    lengths = [len(d) for d in documents]
    per_document = Counter(m["source"] for m in metadatas)

    print("=" * 72)
    print("CHUNKING")
    print("=" * 72)
    print(f"chunk size {CHUNK_SIZE}, overlap {CHUNK_OVERLAP}, "
          f"embedding model {EMBEDDING_MODEL}")
    print(f"{len(knowledge_base)} documents -> {len(documents)} chunks")
    print(f"chunk length: min {min(lengths)} max {max(lengths)} "
          f"mean {sum(lengths) // len(lengths)}")
    print("-" * 72)
    print(f"{'document':<36}{'words':>8}{'chunks':>8}")
    for name, content in knowledge_base.items():
        print(f"{name:<36}{len(content.split()):>8}{per_document[name]:>8}")

    print("-" * 72)
    collection = build_collection(verbose=False)
    print(f"indexed {collection.count()} chunks in the vector store")

    RESULTS_DIR.mkdir(exist_ok=True)
    stats = {
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_model": EMBEDDING_MODEL,
        "documents": len(knowledge_base),
        "chunks": len(documents),
        "chunk_length_min": min(lengths),
        "chunk_length_max": max(lengths),
        "chunk_length_mean": sum(lengths) / len(lengths),
        "chunks_per_document": dict(per_document),
        "words_per_document": {
            name: len(content.split()) for name, content in knowledge_base.items()
        },
        "chunk_lengths": lengths,
    }
    (RESULTS_DIR / "chunking_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"wrote {RESULTS_DIR}/chunking_stats.json")


if __name__ == "__main__":
    main()
