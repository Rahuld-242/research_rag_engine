
import argparse
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from research_rag.indexing.embeddings import load_embedding_model
from research_rag.generation.answer_generator import create_generation_llm
from research_rag.rag_pipeline import answer_question
from research_rag.retrieval.rerank import RERANKER_MODEL


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

COLLECTION_NAME = "research_chunks_formula_off_test"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
GENERATION_MODEL = "gpt-oss:20b"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the live research RAG pipeline.")
    parser.add_argument("--rerank", action="store_true", help="Enable cross-encoder reranking.")
    args = parser.parse_args(argv)

    qdrant_url = os.getenv("QDRANT_URL")

    if not qdrant_url:
        raise RuntimeError("QDRANT_URL is missing from .env")

    question = input("Enter your research question: ").strip()

    if not question:
        print("Question cannot be empty.")
        return

    reranker = None
    if args.rerank:
        print(f"\nLoading cross-encoder reranker ({RERANKER_MODEL})...")
        try:
            from sentence_transformers import CrossEncoder

            reranker = CrossEncoder(RERANKER_MODEL)
        except Exception as exc:
            raise RuntimeError(f"Could not load cross-encoder reranker {RERANKER_MODEL}: {exc}") from exc

    print("\nLoading embedding model...")
    embedding_model = load_embedding_model(EMBEDDING_MODEL)

    print("Initializing generation model...")
    llm = create_generation_llm(GENERATION_MODEL)

    print("Connecting to Qdrant...")
    client = QdrantClient(url=qdrant_url)

    try:
        print("\nRunning RAG pipeline...")

        answer, citations = answer_question(
            question=question,
            embedding_model=embedding_model,
            qdrant_client=client,
            llm=llm,
            collection_name=COLLECTION_NAME,
            top_k=20,
            token_budget=2000,
            reranker=reranker,
        )
    finally:
        client.close()

    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)
    print(answer)

    print("\n" + "=" * 60)
    print("CITED SOURCES")
    print("=" * 60)

    cited_ids = set(
        citation[1:-1]
        for citation in re.findall(r"\[S\d+\]|【S\d+】|\(S\d+\)", answer)
    )

    for source_id in sorted(cited_ids, key=lambda s: int(s[1:])):
        if source_id not in citations:
            print(f"[{source_id}] UNKNOWN CITATION")
            continue

        chunk = citations[source_id]

        print(f"\n[{source_id}]")
        print(f"Document: {chunk['document']}")
        if args.rerank:
            print(f"Dense rank: {chunk['rank']}")
            print(f"Reranked rank: {chunk['reranked_rank']}")
        else:
            print(f"Rank: {chunk['rank']}")
        print(f"Point ID: {chunk['point_id']}")

    unknown = cited_ids - set(citations)

    print("\n" + "=" * 60)
    print("RUN SUMMARY")
    print("=" * 60)
    print(f"Retrieved chunks selected: {len(citations)}")
    print(f"Sources cited: {len(cited_ids)}")
    print(f"Unknown citations: {len(unknown)}")


if __name__ == "__main__":
    main()
