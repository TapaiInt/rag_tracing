"""F4.5: free heuristic scores, computed from the trace itself. No LLM call, no cost."""
from evals.fetch import Sample


def heuristic_scores(sample: Sample) -> list[dict]:
    return [
        {
            # 1 = the assistant said "I don't know". A spike means retrieval broke.
            "name": "refusal",
            "value": 1.0 if sample.refused else 0.0,
            "source": "heuristic",
            "data_type": "BOOLEAN",
        },
        {
            # Cohere's relevance for the best chunk; 0 when nothing was retrieved.
            # A drop means the index or the questions changed.
            "name": "top_rerank_score",
            "value": float(sample.top_rerank_score or 0.0),
            "source": "heuristic",
            "data_type": "NUMERIC",
            "comment": None if sample.chunks else "no chunks retrieved",
        },
    ]
