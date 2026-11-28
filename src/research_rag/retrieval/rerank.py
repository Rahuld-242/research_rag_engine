from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def rerank_candidates(
    candidate_pairs: Sequence[tuple[str, str, dict]], model: "CrossEncoder"
) -> dict[str, list[dict]]:
    cross_encoder_pairs = [
        (query, result["text"])
        for query_id, query, result in candidate_pairs
    ]

    if not cross_encoder_pairs:
        return {}

    scores = model.predict(cross_encoder_pairs)

    if len(scores) != len(candidate_pairs):
        raise ValueError("Cross-encoder score count mismatch")

    reranked_by_query = {}
    for (query_id, query, result), score in zip(candidate_pairs, scores):
        if query_id not in reranked_by_query:
            reranked_by_query[query_id] = [(result, float(score))]
        else:
            reranked_by_query[query_id].append((result, float(score)))

    for results in reranked_by_query.values():
        results.sort(key=lambda x: x[1], reverse=True)

    # Preserve the original 'rank' and add the new ranking information.
    final_results_by_query = {}
    for query_id in reranked_by_query:
        reranked_results = []
        for new_rank, (result, score) in enumerate(
            reranked_by_query[query_id], start=1
        ):
            result["reranked_rank"] = new_rank
            result["reranker_score"] = score
            reranked_results.append(result)

        final_results_by_query[query_id] = reranked_results

    return final_results_by_query
