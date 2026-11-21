
from types import SimpleNamespace

from langchain_core.messages import AIMessage

from research_rag import rag_pipeline
from research_rag.generation.answer_generator import INSUFFICIENT_EVIDENCE


class FakeLLM:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content="DPO avoids explicit reward modeling. [S1]")


def make_point(point_id, score, document, text):
    return SimpleNamespace(
        id=point_id,
        score=score,
        payload={"file_name": document, "text": text},
    )


def test_complete_rag_pipeline(monkeypatch):
    embedding_model = object()
    qdrant_client = object()
    llm = FakeLLM()

    def fake_embed_query(question, model):
        assert question == "What is DPO?"
        assert model is embedding_model
        return [0.1, 0.2, 0.3]

    def fake_search(client, collection, vector, top_k):
        assert client is qdrant_client
        assert collection == "test_collection"
        assert vector == [0.1, 0.2, 0.3]
        assert top_k == 5

        return [
            make_point(
                "point-1",
                0.95,
                "DPO.pdf",
                "DPO avoids explicit reward modeling.",
            )
        ]

    monkeypatch.setattr(rag_pipeline, "embed_query", fake_embed_query)
    monkeypatch.setattr(rag_pipeline, "search_qdrant", fake_search)

    answer, citations = rag_pipeline.answer_question(
        question="What is DPO?",
        embedding_model=embedding_model,
        qdrant_client=qdrant_client,
        llm=llm,
        collection_name="test_collection",
        top_k=5,
        token_budget=2000,
    )

    assert answer == "DPO avoids explicit reward modeling. [S1]"
    assert len(llm.calls) == 1

    assert list(citations) == ["S1"]
    assert citations["S1"]["point_id"] == "point-1"
    assert citations["S1"]["document"] == "DPO.pdf"

    human_message = llm.calls[0][1].content

    assert "What is DPO?" in human_message
    assert "[S1]" in human_message
    assert "DPO avoids explicit reward modeling." in human_message


def test_empty_retrieval(monkeypatch):
    llm = FakeLLM()

    monkeypatch.setattr(
        rag_pipeline,
        "embed_query",
        lambda question, model: [0.1, 0.2],
    )

    monkeypatch.setattr(
        rag_pipeline,
        "search_qdrant",
        lambda client, collection, vector, top_k: [],
    )

    answer, citations = rag_pipeline.answer_question(
        "Unknown question",
        object(),
        object(),
        llm,
        "test_collection",
    )

    assert answer == INSUFFICIENT_EVIDENCE
    assert citations == {}
    assert len(llm.calls) == 0


def test_context_too_large_for_budget(monkeypatch):
    llm = FakeLLM()

    monkeypatch.setattr(
        rag_pipeline,
        "embed_query",
        lambda question, model: [0.1, 0.2],
    )

    monkeypatch.setattr(
        rag_pipeline,
        "search_qdrant",
        lambda client, collection, vector, top_k: [
            make_point(
                "point-1",
                0.95,
                "DPO.pdf",
                "A retrieved passage that cannot fit.",
            )
        ],
    )

    answer, citations = rag_pipeline.answer_question(
        "What is DPO?",
        object(),
        object(),
        llm,
        "test_collection",
        token_budget=1,
    )

    assert answer == INSUFFICIENT_EVIDENCE
    assert citations == {}
    assert len(llm.calls) == 0
