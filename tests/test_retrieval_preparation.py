
from types import SimpleNamespace
from uuid import UUID

from research_rag.retrieval.search import prepare_retrieved_chunks


def make_point(point_id, score, document, text):
    return SimpleNamespace(
        id=point_id,
        score=score,
        payload={
            "file_name": document,
            "text": text,
        },
    )


def test_prepare_retrieved_chunks():
    points = [
        make_point("point-1", 0.95, "DPO.pdf", "First chunk"),
        make_point("point-2", 0.87, "ReAct.pdf", "Second chunk"),
    ]

    result = prepare_retrieved_chunks(points)

    assert result == [
        {
            "rank": 1,
            "point_id": "point-1",
            "score": 0.95,
            "document": "DPO.pdf",
            "text": "First chunk",
        },
        {
            "rank": 2,
            "point_id": "point-2",
            "score": 0.87,
            "document": "ReAct.pdf",
            "text": "Second chunk",
        },
    ]


def test_empty_search_results():
    assert prepare_retrieved_chunks([]) == []


def test_uuid_is_converted_to_string():
    point_id = UUID("12345678-1234-5678-1234-567812345678")

    points = [
        make_point(point_id, 0.92, "DPO.pdf", "Sample text")
    ]

    result = prepare_retrieved_chunks(points)

    assert result[0]["point_id"] == str(point_id)
    assert isinstance(result[0]["point_id"], str)


def test_retrieval_order_is_preserved():
    points = [
        make_point("a", 0.99, "A.pdf", "Chunk A"),
        make_point("b", 0.85, "B.pdf", "Chunk B"),
        make_point("c", 0.70, "C.pdf", "Chunk C"),
    ]

    result = prepare_retrieved_chunks(points)

    assert [chunk["point_id"] for chunk in result] == [
        "a", "b", "c"
    ]
    assert [chunk["rank"] for chunk in result] == [1, 2, 3]
