import json
from pathlib import Path
from unittest.mock import Mock, mock_open

import pytest
from langchain_core.messages import AIMessage

from evaluations.verify_claims import UnitJudgements, verify_claims
from research_rag.generation.answer_generator import INSUFFICIENT_EVIDENCE


def judgement(unit_id, verdict="supported", source_ids=("S1",)):
    return {"unit_id": unit_id, "verdict": verdict, "reason": "Evidence assessment.",
            "supporting_source_ids": list(source_ids)}


def read_payload(messages):
    return json.loads(messages[-1].content.split("\n", 1)[1])


def test_units_keep_separate_citations_and_original_sources():
    answer = (
        "An uncited introduction.\n\n"
        "| Left | Right |\n| :--- | ---: |\n"
        r"| Pain decreased \| as measured [S1, S2]. | Sleep improved 【S2】. |" "\n"
        "| Uncited cell. | Unknown source (S99). |\n\n"
        "A cited summary (S1)."
    )
    original = "The trial reduced\N{NO-BREAK SPACE}pain\N{EM DASH}slightly.  \r\n\tSleep improved."
    citations = {
        "S1": {"document": "trial.pdf", "point_id": "p1", "text": original},
        "S2": {"document": "followup.pdf", "point_id": "p2", "text": "Sleep improved."},
        "S3": {"document": "unused.pdf", "text": "Unused context."},
        "S9": {"document": "blank.pdf", "text": " \n"},
    }
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.return_value = {"judgements": [
        judgement("U6", "unsupported", ()), judgement("U2", "partially supported"),
        judgement("U3", source_ids=("S2",)), judgement("U1", "non-factual", ()),
        judgement("U4", source_ids=("S3",)), judgement("U5", "contradicted", ("S2",)),
    ]}

    findings = verify_claims(answer, citations, llm).claims

    assert [(f.unit_id, f.citation_markers, f.citation_status, f.verdict) for f in findings] == [
        ("U1", [], "missing", "non-factual"), ("U2", ["S1", "S2"], "present", "partially supported"),
        ("U3", ["S2"], "present", "supported"), ("U4", [], "missing", "supported"),
        ("U5", ["S99"], "invalid", "contradicted"), ("U6", ["S1"], "present", "unsupported"),
    ]
    assert findings[1].answer_excerpt == r"Pain decreased \| as measured [S1, S2]."
    assert findings[1].evidence[0].model_dump() == {"source_id": "S1", **citations["S1"]}
    assert findings[3].evidence[0].source_id == "S3"
    assert findings[4].evidence[0].source_id == "S2"
    llm.with_structured_output.assert_called_once_with(UnitJudgements)
    invoke.assert_called_once()
    payload = read_payload(invoke.call_args.args[0])
    assert [unit["unit_id"] for unit in payload["units"]] == [f"U{index}" for index in range(1, 7)]
    assert payload["sources"] == {"S1": original, "S2": "Sleep improved.", "S3": "Unused context."}


@pytest.mark.parametrize(("result", "error"), [
    (None, "valid dictionary"),
    ({"judgements": []}, "Missing verifier judgements"),
    ({"judgements": [judgement("U2")]}, "unit 'U2'"),
    ({"judgements": [judgement("U1"), judgement("U1")]}, "duplicate"),
    ({"judgements": [judgement("U1") | {"reason": " "}]}, "blank"),
    ({"judgements": [judgement("U1", "unknown")]}, "verdict"),
    ({"judgements": [judgement("U1") | {"first_line": 99}]}, "Extra inputs"),
    ({"judgements": [judgement("U1") | {"quote": "invented"}]}, "Extra inputs"),
    ({"judgements": [judgement("U1") | {"citation_ids": ["S2"]}]}, "Extra inputs"),
    ({"judgements": [judgement("U1", source_ids=("S2",))]}, "Unknown or empty evidence source IDs"),
    ({"judgements": [judgement("U1", source_ids=("S1", "S1"))]}, "Duplicate evidence source IDs"),
    ({"judgements": [judgement("U1", "contradicted", ())]}, "IDs inconsistent"),
    ({"judgements": [judgement("U1", "non-factual")]}, "IDs inconsistent"),
])
def test_rejects_invalid_judgements(result, error):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = result

    with pytest.raises(ValueError, match=error):
        verify_claims("Pain decreased [S1].", {"S1": {"document": "trial.pdf", "text": "Pain decreased."}}, llm)


def test_captures_response_before_validation_failure(monkeypatch):
    llm = Mock()
    raw = {"judgements": [judgement("U99")]}
    llm.with_structured_output.return_value.invoke.return_value = {
        "raw": AIMessage(content=json.dumps(raw)),
        "parsed": UnitJudgements.model_validate(raw),
        "parsing_error": None,
    }
    file = mock_open()
    monkeypatch.setattr(Path, "open", file)

    with pytest.raises(ValueError, match="unit 'U99'"):
        verify_claims("Pain decreased [S1].", {"S1": {"document": "trial.pdf", "text": "Pain decreased."}},
                      llm, capture_path=Path("verifier.json"))

    llm.with_structured_output.assert_called_once_with(UnitJudgements, include_raw=True)
    captured = json.loads("".join(call.args[0] for call in file().write.call_args_list))
    assert captured == {
        "raw_content": json.dumps(raw), "parsed": raw, "parsing_error": None,
        "available_source_ids": ["S1"],
        "units": [{"unit_id": "U1", "text": "Pain decreased [S1]."}],
    }


def test_saved_dpo_uncited_table_statement_can_be_supported():
    root = Path(__file__).resolve().parents[1]
    input_path = root / "dpo_inputs.json"
    if not input_path.is_file():
        pytest.skip("Local DPO input capture is unavailable")
    saved = json.loads(input_path.read_text(encoding="utf-8"))
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke

    def judge(messages):
        payload = read_payload(messages)
        assert payload["sources"] == {key: chunk["text"] for key, chunk in saved["citations"].items()}
        assert "without explicit reward modeling" in payload["sources"]["S3"]
        results = []
        for unit in payload["units"]:
            if unit["text"].startswith("Eliminates an explicit"):
                assert unit["table_context"] == ["DPO", "**Reward modeling**"]
                results.append(judgement(unit["unit_id"], source_ids=("S3", "S5")))
            else:
                results.append(judgement(unit["unit_id"], "unsupported", ()))
        return {"judgements": results}

    invoke.side_effect = judge
    report = verify_claims(saved["answer"], saved["citations"], llm)
    finding, = [finding for finding in report.claims if finding.answer_excerpt.startswith("Eliminates an explicit")]
    assert (finding.verdict, finding.citation_status, finding.citation_markers) == ("supported", "missing", [])
    assert finding.supporting_source_ids == ["S3", "S5"]
    for evidence in finding.evidence:
        assert evidence.text == saved["citations"][evidence.source_id]["text"]
        assert evidence.point_id == saved["citations"][evidence.source_id]["point_id"]
    invoke.assert_called_once()


@pytest.mark.parametrize("answer", [INSUFFICIENT_EVIDENCE, ""])
def test_no_units_skips_verification_call(answer):
    llm = Mock()

    report = verify_claims(answer, {}, llm)

    assert report.claims == []
    llm.with_structured_output.assert_not_called()


def test_blank_context_cannot_support_claim_even_when_marker_is_present():
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.return_value = {"judgements": [judgement("U1", "unsupported", ())]}

    report = verify_claims("Pain decreased [S1].", {"S1": {"document": "trial.pdf", "text": " "}}, llm)

    assert report.claims[0].citation_status == "present"
    assert report.claims[0].verdict == "unsupported"
    assert read_payload(invoke.call_args.args[0])["sources"] == {}
