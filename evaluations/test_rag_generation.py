
import json
import re
from pathlib import Path

from research_rag.retrieval.context_builder import (
    build_context,
    assemble_context,
    count_tokens,
)
from research_rag.generation.answer_generator import (
    create_generation_llm,
    generate_answer,
)


def main():
    baseline_path = (
        Path(__file__).resolve().parent
        / "results"
        / "dense_baseline.json"
    )

    with baseline_path.open(encoding="utf-8") as f:
        baseline = json.load(f)

    # Start with q2: Direct Preference Optimization
    query_data = next(
        q for q in baseline["queries"]
        if q["query_id"] == "q2"
    )

    question = query_data["query"]
    chunks = query_data["results"]

    # Temporary evidence budget for this smoke test
    token_budget = 2000

    selected_chunks = build_context(
        chunks,
        token_budget,
        count_tokens,
    )

    context, citations = assemble_context(selected_chunks)

    if not context:
        raise RuntimeError("No context fits the token budget.")

    print(f"Question: {question}")
    print(f"Selected chunks: {len(selected_chunks)}")
    print(f"Context tokens: {count_tokens(context)}")

    llm = create_generation_llm("gpt-oss:20b")

    answer = generate_answer(question, context, llm)

    print("\nGENERATED ANSWER\n")
    print(answer)

    cited_ids = set(re.findall(r"\[(S\d+)\]", answer))
    unknown_ids = cited_ids - set(citations)

    print("\nCITATION CHECK")
    print(f"Cited sources: {sorted(cited_ids)}")
    print(f"Unknown sources: {sorted(unknown_ids)}")

    
    print("\nSOURCE VERIFICATION")

    for source_id in sorted(cited_ids & set(citations)):
        chunk = citations[source_id]

        print(f"\n{'=' * 60}")
        print(f"Source: [{source_id}]")
        print(f"Document: {chunk['document']}")
        print(f"Original retrieval rank: {chunk['rank']}")
        print(f"Point ID: {chunk['point_id']}")
        print("-" * 60)
        print(chunk["text"])


if __name__ == "__main__":
    main()
