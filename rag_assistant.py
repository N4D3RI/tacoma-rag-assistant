"""The RAG pipeline: chunking, indexing, retrieval, and the two gate answer path.

Importable. Run build_index.py or run_evaluation.py rather than this file.
"""
from __future__ import annotations

import logging
import re

from knowledge_base import knowledge_base

logging.getLogger("transformers").setLevel(logging.ERROR)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
QA_MODEL = "distilbert-base-cased-distilled-squad"
COLLECTION_NAME = "tacoma_3rd_gen_repair"

# 500 characters sits well inside all-MiniLM-L6-v2's 256 token input cap, which
# is roughly 1000 characters of English prose, with headroom for the document
# title prefix. 15 percent overlap keeps a fact that lands on a boundary from
# being cut in half.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 75

# Two gates, because they catch different failures. See the README.
RETRIEVAL_FLOOR = 0.90      # cosine distance; above this, nothing relevant exists
CONFIDENCE_THRESHOLD = 0.15  # extractive QA span score

OUT_OF_SCOPE = (
    "I do not have that in my knowledge base. This assistant covers the "
    "2016-2023 Toyota Tacoma only."
)
LOW_CONFIDENCE = (
    "I found related material but cannot extract a confident answer. "
    "Check the sources directly."
)


def chunk_document(
    text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Split a document into overlapping chunks without cutting a sentence.

    The sentence boundary rule matters more than the size. A sentence that
    would overflow the target starts a new chunk rather than being split, so no
    specification is ever severed from its qualifier. "A 3 inch lift requires
    upper control arms" is useless without the clause that follows it.
    """
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) > chunk_size and current:
            chunks.append(current.strip())
            overlap_start = max(0, len(current) - chunk_overlap)
            current = current[overlap_start:] + " " + sentence
        else:
            current = (current + " " + sentence) if current else sentence

    if current.strip():
        chunks.append(current.strip())

    return chunks


def build_chunks(kb: dict[str, str] | None = None):
    """Chunk every document and attach metadata.

    Each chunk is prefixed with its document title so the embedding carries
    topical context even when the chunk body is a bare list of figures.
    """
    kb = knowledge_base if kb is None else kb
    documents, metadatas, ids = [], [], []

    for name, content in kb.items():
        title = content.strip().split("\n")[0].strip()
        for index, chunk in enumerate(chunk_document(content)):
            documents.append(f"[{title}] {chunk}")
            metadatas.append({"source": name, "title": title, "chunk_index": index})
            ids.append(f"{name}_chunk_{index}")

    return documents, metadatas, ids


def build_collection(verbose: bool = True):
    """Embed every chunk and index it in a fresh in memory Chroma collection."""
    import chromadb
    from chromadb.errors import NotFoundError
    from chromadb.utils import embedding_functions

    documents, metadatas, ids = build_chunks()

    client = chromadb.Client()
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    try:
        client.delete_collection(COLLECTION_NAME)
    except NotFoundError:
        pass  # first run, nothing to replace

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={
            "description": (
                "Right to repair and modification guidance for the "
                "2016-2023 Toyota Tacoma"
            )
        },
    )
    collection.add(documents=documents, metadatas=metadatas, ids=ids)

    if verbose:
        lengths = [len(d) for d in documents]
        print(f"{len(knowledge_base)} documents -> {len(documents)} chunks")
        print(
            f"chunk length: min {min(lengths)} "
            f"max {max(lengths)} mean {sum(lengths) // len(lengths)}"
        )
        print(f"indexed {collection.count()} chunks")

    return collection


def load_qa_model():
    """Load the extractive reader. Imported here so the module stays light to test."""
    from transformers import pipeline as hf_pipeline

    return hf_pipeline("question-answering", model=QA_MODEL)


class RAGAssistant:
    """Retrieval augmented assistant with a retrieval floor and a confidence gate."""

    def __init__(
        self,
        collection,
        qa_model,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        retrieval_floor: float = RETRIEVAL_FLOOR,
    ):
        self.collection = collection
        self.qa_model = qa_model
        self.confidence_threshold = confidence_threshold
        self.retrieval_floor = retrieval_floor

    def retrieve(
        self, query: str, n_results: int = 3, source_filter: str | None = None
    ) -> dict:
        kwargs = {"query_texts": [query], "n_results": n_results}
        if source_filter:
            kwargs["where"] = {"source": source_filter}
        return self.collection.query(**kwargs)

    def generate_answer(self, question: str, context: str) -> dict:
        result = self.qa_model(question=question, context=context)
        return {"answer": result["answer"], "confidence": result["score"]}

    def ask(
        self, question: str, n_results: int = 3, source_filter: str | None = None
    ) -> dict:
        """Answer a question, or refuse.

        Gate one is the retrieval floor. If the nearest chunk is further away
        than the floor, nothing in the collection is about this question, and
        the reader model never runs. That stops the extractive head from
        confidently pulling a span out of an unrelated passage, which is what
        it will always do if you let it.

        Gate two is the confidence threshold. Retrieval found something close,
        but no span in it actually answers the question.
        """
        retrieved = self.retrieve(question, n_results, source_filter)
        documents = retrieved["documents"][0]
        distances = retrieved["distances"][0]

        base = {
            "question": question,
            "sources": [],
            "is_confident": False,
            "retrieval_distance": distances[0] if distances else None,
        }

        if not documents:
            return {
                **base,
                "answer": "Nothing in the knowledge base matches that.",
                "confidence": 0.0,
            }

        if distances[0] > self.retrieval_floor:
            return {**base, "answer": OUT_OF_SCOPE, "confidence": 0.0}

        generated = self.generate_answer(question, " ".join(documents))
        confident = generated["confidence"] >= self.confidence_threshold

        return {
            **base,
            "answer": generated["answer"] if confident else LOW_CONFIDENCE,
            "confidence": generated["confidence"],
            "sources": sorted({m["source"] for m in retrieved["metadatas"][0]}),
            "is_confident": confident,
        }

    def format_response(self, result: dict) -> str:
        lines = [f"  A: {result['answer']}"]
        lines.append(
            f"     confidence {result['confidence']:.1%} | "
            f"retrieval distance {result['retrieval_distance']:.2f}"
        )
        if result["sources"]:
            lines.append(f"     sources: {', '.join(result['sources'])}")
        return "\n".join(lines)


def build_assistant(verbose: bool = True) -> RAGAssistant:
    return RAGAssistant(build_collection(verbose=verbose), load_qa_model())
