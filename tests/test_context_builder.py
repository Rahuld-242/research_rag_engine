
from research_rag.retrieval.context_builder import (
    build_context,
    format_chunk,
    assemble_context
)


def fake_count_tokens(text: str) -> int:
    return len(text)


def context_budget_for(chunks: list[dict]) -> int:
    formatted = [
        format_chunk(chunk, f"S{i}")
        for i, chunk in enumerate(chunks, start=1)
    ]
    return fake_count_tokens("\n\n".join(formatted))


def test_chunks_within_budget():
    chunks = [
        {"document": "paper.pdf", "text": "Hello"},
        {"document": "paper.pdf", "text": "World"},
    ]

    budget = context_budget_for(chunks)
    result = build_context(chunks, budget, fake_count_tokens)

    assert result == chunks


def test_stops_when_budget_exceeded():
    chunks = [
        {"document": "paper.pdf", "text": "Hello"},
        {"document": "paper.pdf", "text": "World"},
        {"document": "paper.pdf", "text": "Python"},
    ]

    budget = context_budget_for(chunks[:2])
    result = build_context(chunks, budget, fake_count_tokens)

    assert result == chunks[:2]


def test_exact_budget_fit():
    chunks = [
        {"document": "paper.pdf", "text": "Python"}
    ]

    budget = context_budget_for(chunks)
    result = build_context(chunks, budget, fake_count_tokens)

    assert result == chunks


def test_first_chunk_exceeds_budget():
    chunks = [
        {"document": "paper.pdf", "text": "Longer text"},
        {"document": "paper.pdf", "text": "Hi"},
    ]

    result = build_context(chunks, 5, fake_count_tokens)

    assert result == []


def test_empty_chunks():
    result = build_context([], 100, fake_count_tokens)

    assert result == []


def test_zero_budget():
    chunks = [
        {"document": "paper.pdf", "text": "Hello"}
    ]

    result = build_context(chunks, 0, fake_count_tokens)

    assert result == []


def test_source_metadata_preserved():
    chunk = {
        "rank": 1,
        "point_id": "abc123",
        "score": 0.91,
        "document": "research_paper.pdf",
        "text": "Retrieval augmented generation."
    }

    budget = context_budget_for([chunk])
    result = build_context([chunk], budget, fake_count_tokens)

    assert result == [chunk]
    assert result[0]["document"] == "research_paper.pdf"
    assert result[0]["point_id"] == "abc123"


def test_format_chunk():
    chunk = {
        "document": "research_paper.pdf",
        "text": "Dense retrieval uses vector similarity."
    }

    result = format_chunk(chunk, "S1")

    assert result == (
        "[S1]\n"
        "Document: research_paper.pdf\n"
        "Text: Dense retrieval uses vector similarity.\n"
    )


def test_format_chunk_different_source_id():
    chunk = {
        "document": "another_paper.pdf",
        "text": "RAG combines retrieval and generation."
    }

    result = format_chunk(chunk, "S2")

    assert "[S2]" in result
    assert "another_paper.pdf" in result
    assert chunk["text"] in result


def test_assemble_context():
    chunks = [
        {"document": "paper1.pdf", "text": "First chunk"},
        {"document": "paper2.pdf", "text": "Second chunk"},
    ]

    context, citations = assemble_context(chunks)

    expected = "\n\n".join([
        format_chunk(chunks[0], "S1"),
        format_chunk(chunks[1], "S2"),
    ])

    assert context == expected
    assert citations == {"S1": chunks[0], "S2": chunks[1]}


def test_assemble_context_empty():
    context, citations = assemble_context([])

    assert context == ""
    assert citations == {}


def test_assembled_context_respects_budget():
    chunks = [
        {"document": "paper.pdf", "text": "First"},
        {"document": "paper.pdf", "text": "Second"},
        {"document": "paper.pdf", "text": "Third"},
    ]

    budget = context_budget_for(chunks[:2])

    selected = build_context(chunks, budget, fake_count_tokens)
    context, citations = assemble_context(selected)

    assert selected == chunks[:2]
    assert fake_count_tokens(context) <= budget
    assert set(citations) == {"S1", "S2"}
