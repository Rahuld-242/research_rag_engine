import json
from unittest.mock import Mock, mock_open

import pytest
import sentence_transformers
from langchain_core.exceptions import OutputParserException

from evaluations import run_rag_live


@pytest.mark.parametrize(
    ("answer", "expected_sources", "unknown_count"),
    [
        ("Square brackets [S1].", ["[S1]"], 0),
        ("Grouped [S10, S2, S3, S2].", ["[S2]", "[S3] UNKNOWN CITATION", "[S10]"], 1),
        ("Corner brackets 【S1】.", ["[S1]"], 0),
        ("Parentheses (S1).", ["[S1]"], 0),
        ("Mixed (S10), 【S2】, [S1].", ["[S1]", "[S2]", "[S10]"], 0),
        ("Repeated [S1], 【S1】, (S1), [S1].", ["[S1]"], 0),
        ("Unknown (S3), 【S3】 and known [S1].", ["[S1]", "[S3] UNKNOWN CITATION"], 1),
        ("No citations here.", [], 0),
        ("Mismatched delimiters [S1】 and (S2].", [], 0),
    ],
)
def test_live_citation_display(monkeypatch, capsys, answer, expected_sources, unknown_count):
    citations = {
        source_id: {"document": f"{source_id}.pdf", "rank": rank, "point_id": f"point-{rank}"}
        for rank, source_id in enumerate(("S1", "S2", "S10"), start=1)
    }
    monkeypatch.setenv("QDRANT_URL", "http://unused")
    monkeypatch.setattr("builtins.input", lambda _: "Research question")
    monkeypatch.setattr(run_rag_live, "load_embedding_model", Mock())
    monkeypatch.setattr(run_rag_live, "create_generation_llm", Mock())
    monkeypatch.setattr(run_rag_live, "QdrantClient", Mock())
    monkeypatch.setattr(run_rag_live, "answer_question", Mock(return_value=(answer, citations)))

    run_rag_live.main([])

    output = capsys.readouterr().out
    assert f"GENERATED ANSWER\n{'=' * 60}\n{answer}\n" in output
    sources = output.split("CITED SOURCES\n", 1)[1].split("RUN SUMMARY\n", 1)[0]
    assert [line for line in sources.splitlines() if line.startswith("[")] == expected_sources
    for source in expected_sources:
        if source.endswith("]"):
            chunk = citations[source[1:-1]]
            assert (
                f"{source}\nDocument: {chunk['document']}\n"
                f"Rank: {chunk['rank']}\nPoint ID: {chunk['point_id']}\n"
            ) in sources
    assert f"Retrieved chunks selected: {len(citations)}\n" in output
    assert f"Sources cited: {len(expected_sources)}\n" in output
    assert f"Unknown citations: {unknown_count}\n" in output


@pytest.fixture
def live_dependencies(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://unused")
    monkeypatch.setattr("builtins.input", lambda _: "Research question")
    monkeypatch.setattr(run_rag_live, "load_embedding_model", Mock())
    monkeypatch.setattr(run_rag_live, "create_generation_llm", Mock())
    monkeypatch.setattr(run_rag_live, "ChatOllama", Mock())
    monkeypatch.setattr(run_rag_live, "QdrantClient", Mock())
    model_factory = Mock()
    pipeline = Mock()
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", model_factory)
    monkeypatch.setattr(run_rag_live, "answer_question", pipeline)
    return model_factory, pipeline


@pytest.mark.parametrize("rerank", [False, True])
def test_live_rerank_flag(live_dependencies, capsys, rerank):
    model_factory, pipeline = live_dependencies
    chunk = {"document": "paper.pdf", "rank": 20, "point_id": "point-20"}
    if rerank:
        chunk["reranked_rank"] = 1
    pipeline.return_value = ("Answer [S1]", {"S1": chunk})

    run_rag_live.main(["--rerank"] if rerank else [])

    pipeline.assert_called_once()
    assert pipeline.call_args.kwargs["top_k"] == 20
    output = capsys.readouterr().out
    if rerank:
        model_factory.assert_called_once_with(run_rag_live.RERANKER_MODEL)
        assert pipeline.call_args.kwargs["reranker"] is model_factory.return_value
        assert "Dense rank: 20\nReranked rank: 1\n" in output
    else:
        model_factory.assert_not_called()
        assert pipeline.call_args.kwargs["reranker"] is None
        assert "Rank: 20\nPoint ID: point-20\n" in output
        assert "Reranked rank:" not in output


def test_live_reranker_load_failure_stops_run(live_dependencies):
    model_factory, pipeline = live_dependencies
    model_factory.side_effect = OSError("checkpoint unavailable")

    with pytest.raises(RuntimeError, match="Could not load cross-encoder reranker.*checkpoint unavailable"):
        run_rag_live.main(["--rerank"])

    pipeline.assert_not_called()


@pytest.mark.parametrize("verify", [False, True])
def test_live_verification_is_opt_in(live_dependencies, capsys, verify):
    _, pipeline = live_dependencies
    answer = "Pain decreased [S1]."
    citations = {"S1": {
        "text": "Pain decreased in the trial.", "document": "paper.pdf", "point_id": "p1", "rank": 1,
    }}
    pipeline.return_value = answer, citations
    llm = run_rag_live.ChatOllama.return_value
    structured = llm.with_structured_output.return_value
    structured.invoke.return_value = {"judgements": [{
        "unit_id": "U1",
        "verdict": "supported", "reason": "The trial reports decreased pain.",
        "supporting_source_ids": ["S1"],
    }]}

    run_rag_live.main(["--verify"] if verify else [])

    output = capsys.readouterr().out
    assert f"GENERATED ANSWER\n{'=' * 60}\n{answer}\n" in output
    if verify:
        run_rag_live.ChatOllama.assert_called_once_with(
            model=run_rag_live.GENERATION_MODEL, temperature=0, reasoning="low",
            num_ctx=8192, num_predict=4096,
        )
        structured.invoke.assert_called_once()
        assert "SUPPORTED — U1\nAnswer excerpt: Pain decreased [S1]." in output
        assert "[S1] paper.pdf (point p1)\nPain decreased in the trial." in output
    else:
        run_rag_live.ChatOllama.assert_not_called()
        assert "ANSWER GROUNDEDNESS" not in output
    run_rag_live.create_generation_llm.return_value.with_structured_output.assert_not_called()


@pytest.mark.parametrize(("error", "message"), [
    (RuntimeError("model unavailable"), "model unavailable"),
    (OutputParserException("Invalid json output:", llm_output=""), "empty final response"),
])
def test_live_verification_failure_is_explicit(live_dependencies, capsys, error, message):
    _, pipeline = live_dependencies
    pipeline.return_value = "The trial took place in June. [S1]", {
        "S1": {"document": "trial.pdf", "text": "The trial took place in June.", "rank": 1, "point_id": "p1"},
    }
    llm = run_rag_live.ChatOllama.return_value
    llm.with_structured_output.return_value.invoke.side_effect = error

    with pytest.raises(SystemExit, match=f"Claim verification failed: .*{message}"):
        run_rag_live.main(["--verify"])

    output = capsys.readouterr().out
    assert "The trial took place in June." in output
    assert "ANSWER GROUNDEDNESS" not in output


def test_save_and_replay_verification_inputs(live_dependencies, monkeypatch):
    _, pipeline = live_dependencies
    answer = "The trial took place in June. [S1]"
    citations = {"S1": {"text": "The trial took place in June.", "document": "paper.pdf",
                         "point_id": "p1", "rank": 1}}
    pipeline.return_value = answer, citations
    file = mock_open()
    monkeypatch.setattr(run_rag_live.Path, "open", file)
    verify = Mock()
    monkeypatch.setattr(run_rag_live, "run_verification", verify)

    run_rag_live.main(["--save-inputs", "capture.json"])
    saved = "".join(call.args[0] for call in file().write.call_args_list)
    assert json.loads(saved) == {"answer": answer, "citations": citations}
    verify.assert_not_called()

    monkeypatch.setattr(run_rag_live.Path, "open", mock_open(read_data=saved))
    monkeypatch.delenv("QDRANT_URL")
    run_rag_live.main(["--verify-inputs", "capture.json", "--capture-verification", "verifier.json"])

    pipeline.assert_called_once()
    verify.assert_called_once_with(answer, citations, capture_path=run_rag_live.Path("verifier.json"))
