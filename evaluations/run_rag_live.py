
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from qdrant_client import QdrantClient

from evaluations.verify_claims import VerificationReport, cited_source_ids, verify_claims
from research_rag.indexing.embeddings import load_embedding_model
from research_rag.generation.answer_generator import create_generation_llm
from research_rag.rag_pipeline import answer_question
from research_rag.retrieval.rerank import RERANKER_MODEL


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

COLLECTION_NAME = "research_chunks_formula_off_test"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
GENERATION_MODEL = "gpt-oss:20b"


def print_verification(report: VerificationReport) -> None:
    print("\nANSWER GROUNDEDNESS")
    if not report.claims:
        print("No answer units to verify.")

    for claim in report.claims:
        print(f"\n{claim.verdict.upper()} — {claim.unit_id}")
        print(f"Answer excerpt: {claim.answer_excerpt}")
        markers = ", ".join(f"[{source_id}]" for source_id in claim.citation_markers)
        print(f"Citation markers: {claim.citation_status}{f' ({markers})' if markers else ''}")
        print(f"Reason: {claim.reason}")
        if claim.evidence:
            print("Evidence for verdict:")
        for evidence in claim.evidence:
            point = f" (point {evidence.point_id})" if evidence.point_id is not None else ""
            print(f"[{evidence.source_id}] {evidence.document}{point}")
            print(evidence.text)


def run_verification(answer: str, citations: dict[str, dict], *, capture_path: Path | None = None) -> None:
    try:
        verifier = ChatOllama(
            model=GENERATION_MODEL,
            temperature=0,
            reasoning="low",
            num_ctx=8192,
            num_predict=4096,
        )
        report = verify_claims(answer, citations, verifier, capture_path=capture_path)
    except Exception as exc:
        raise SystemExit(f"Claim verification failed: {exc}") from None
    print_verification(report)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the live research RAG pipeline.")
    parser.add_argument("--rerank", action="store_true", help="Enable cross-encoder reranking.")
    parser.add_argument("--verify", action="store_true", help="Check answer groundedness against the selected context.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--save-inputs", type=Path, help="Save the answer and selected context as JSON.")
    inputs.add_argument("--verify-inputs", type=Path, help="Verify a saved answer against its selected context.")
    parser.add_argument("--capture-verification", type=Path, help="Save the raw and parsed verifier response as JSON.")
    args = parser.parse_args(argv)
    if args.capture_verification is not None and not (args.verify or args.verify_inputs is not None):
        parser.error("--capture-verification requires --verify or --verify-inputs")

    if args.verify_inputs is not None:
        if args.rerank:
            parser.error("--rerank requires live retrieval")
        try:
            data = json.loads(args.verify_inputs.read_text(encoding="utf-8"))
            answer, source_map = data["answer"], data["citations"]
            if not isinstance(answer, str) or not isinstance(source_map, dict):
                raise ValueError("expected an answer string and a source map under the 'citations' key")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"Could not load verification inputs: {exc}") from None
        run_verification(answer, source_map, capture_path=args.capture_verification)
        return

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

        answer, source_map = answer_question(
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

    citation_markers = cited_source_ids(answer)

    for source_id in sorted(citation_markers, key=lambda s: int(s[1:])):
        if source_id not in source_map:
            print(f"[{source_id}] UNKNOWN CITATION")
            continue

        chunk = source_map[source_id]

        print(f"\n[{source_id}]")
        print(f"Document: {chunk['document']}")
        if args.rerank:
            print(f"Dense rank: {chunk['rank']}")
            print(f"Reranked rank: {chunk['reranked_rank']}")
        else:
            print(f"Rank: {chunk['rank']}")
        print(f"Point ID: {chunk['point_id']}")

    unknown = citation_markers - source_map.keys()

    print("\n" + "=" * 60)
    print("RUN SUMMARY")
    print("=" * 60)
    print(f"Retrieved chunks selected: {len(source_map)}")
    print(f"Sources cited: {len(citation_markers)}")
    print(f"Unknown citations: {len(unknown)}")

    if args.save_inputs is not None:
        with args.save_inputs.open("x", encoding="utf-8") as file:
            json.dump({"answer": answer, "citations": source_map}, file, ensure_ascii=False, indent=2)
        print(f"Verification inputs saved to {args.save_inputs}")

    if args.verify:
        run_verification(answer, source_map, capture_path=args.capture_verification)


if __name__ == "__main__":
    main()
