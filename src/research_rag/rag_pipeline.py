from typing import TYPE_CHECKING

from research_rag.indexing.embeddings import embed_query
from research_rag.retrieval.search import (
    search_qdrant,
    prepare_retrieved_chunks
)
from research_rag.retrieval.context_builder import(
    build_context,
    assemble_context,
    count_tokens
)
from research_rag.generation.answer_generator import generate_answer

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer


def answer_question(
    question: str,
    embedding_model: "SentenceTransformer",
    qdrant_client: "QdrantClient",
    llm: "BaseChatModel",
    collection_name: str,
    top_k: int = 20,
    token_budget: int = 2000
) -> tuple[str, dict[str, dict]]:
    query_embed = embed_query(question, model = embedding_model)
    search_result = search_qdrant(qdrant_client, collection_name, query_embed, top_k)
    search_results = prepare_retrieved_chunks(search_result)
    chunks_within_budget = build_context(search_results, token_budget, count_tokens)
    context, citations = assemble_context(chunks_within_budget)
    response = generate_answer(question, context, llm = llm)
    return response, citations