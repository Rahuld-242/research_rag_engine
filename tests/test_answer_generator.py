
from langchain_core.messages import AIMessage

from research_rag.generation.answer_generator import (
    generate_answer,
    INSUFFICIENT_EVIDENCE,
)


class FakeLLM:
    def __init__(self, answer="This is a grounded answer. [S1]"):
        self.answer = answer
        self.received_messages = None
        self.call_count = 0

    def invoke(self, messages):
        self.call_count += 1
        self.received_messages = messages
        return AIMessage(content=self.answer)


def test_generate_answer():
    llm = FakeLLM()

    result = generate_answer(
        question="What is RAG?",
        context="[S1] RAG combines retrieval and generation.",
        llm=llm,
    )

    assert result == "This is a grounded answer. [S1]"
    assert llm.call_count == 1


def test_empty_context():
    llm = FakeLLM()

    result = generate_answer(
        question="What is RAG?",
        context="",
        llm=llm,
    )

    assert result == INSUFFICIENT_EVIDENCE
    assert llm.call_count == 0


def test_whitespace_context():
    llm = FakeLLM()

    result = generate_answer(
        question="What is RAG?",
        context="   \n  ",
        llm=llm,
    )

    assert result == INSUFFICIENT_EVIDENCE
    assert llm.call_count == 0


def test_question_and_context_passed_to_llm():
    llm = FakeLLM()

    question = "How does dense retrieval work?"
    context = "[S1] Dense retrieval uses vector similarity."

    generate_answer(question, context, llm)

    assert llm.received_messages is not None
    assert len(llm.received_messages) == 2

    human_message = llm.received_messages[1].content

    assert question in human_message
    assert context in human_message


def test_system_prompt_contains_grounding_instructions():
    llm = FakeLLM()

    generate_answer(
        question="Explain DPO.",
        context="[S1] DPO optimizes preferences directly.",
        llm=llm,
    )

    system_message = llm.received_messages[0].content

    assert "only the supplied retrieved evidence" in system_message
    assert "Never invent source identifiers" in system_message
    assert "evidence is insufficient" in system_message
