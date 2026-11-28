
import json
from pathlib import Path

from evaluations.run_judge_batch import find_pending_evaluations
from sentence_transformers import CrossEncoder

from research_rag.retrieval.rerank import RERANKER_MODEL, rerank_candidates


EVALUATION_DIR = Path(__file__).parent


def main() -> None:
    baseline_path = EVALUATION_DIR / "results" / "dense_baseline.json"
    output_path = EVALUATION_DIR / "results" / "cross_encoder_reranked.json"

    candidate_pairs = find_pending_evaluations(
        baseline_path, completed_pairs=set()
    )
    print(f"Total candidate pairs: {len(candidate_pairs)}")

    model = CrossEncoder(RERANKER_MODEL)

    final_results_by_query = rerank_candidates(candidate_pairs, model)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(final_results_by_query, file, indent=2)

    for query_id, results in final_results_by_query.items():
        print(query_id, len(results))

    print(f"Reranked results saved to: {output_path}")


if __name__ == "__main__":
    main()
