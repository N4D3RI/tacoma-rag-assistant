"""Tests for chunking and the two gates. Retrieval and the reader are stubbed, so nothing downloads."""
from knowledge_base import knowledge_base
from rag_assistant import (
    CHUNK_SIZE,
    LOW_CONFIDENCE,
    OUT_OF_SCOPE,
    RAGAssistant,
    build_chunks,
    chunk_document,
)


class StubCollection:
    def __init__(self, distance, documents=("Toyota specifies 0W-20.",)):
        self.distance, self.documents = distance, list(documents)

    def query(self, **kwargs):
        return {
            "documents": [self.documents],
            "distances": [[self.distance] * len(self.documents)],
            "metadatas": [[{"source": "maintenance_schedule"} for _ in self.documents]],
        }


class StubReader:
    def __init__(self, score):
        self.score, self.calls = score, 0

    def __call__(self, question, context):
        self.calls += 1
        return {"answer": "0W-20", "score": self.score}


def test_chunks_never_cut_a_sentence():
    sentences = [f"This is sentence number {i} about a truck." for i in range(60)]
    chunks = chunk_document(" ".join(sentences))
    assert len(chunks) > 1
    assert all(chunk.endswith(".") for chunk in chunks)
    assert all(any(s in chunk for chunk in chunks) for s in sentences)


def test_empty_document_has_no_chunks():
    assert chunk_document("   \n ") == []


def test_every_document_is_indexed_with_unique_ids():
    documents, metadatas, ids = build_chunks()
    assert len(documents) == len(metadatas) == len(ids) == len(set(ids))
    assert {m["source"] for m in metadatas} == set(knowledge_base)
    assert max(len(d) for d in documents) < 2 * CHUNK_SIZE


def test_out_of_scope_is_refused_before_the_reader_runs():
    reader = StubReader(0.99)
    result = RAGAssistant(StubCollection(distance=0.95), reader).ask("What is the capital of France?")
    assert result["answer"] == OUT_OF_SCOPE
    assert reader.calls == 0


def test_low_confidence_is_refused_but_keeps_its_sources():
    result = RAGAssistant(StubCollection(distance=0.3), StubReader(0.05)).ask("Which oil?")
    assert result["answer"] == LOW_CONFIDENCE
    assert not result["is_confident"]
    assert result["sources"] == ["maintenance_schedule"]


def test_confident_answer_passes_both_gates():
    result = RAGAssistant(StubCollection(distance=0.3), StubReader(0.9)).ask("Which oil?")
    assert result["answer"] == "0W-20"
    assert result["is_confident"]
