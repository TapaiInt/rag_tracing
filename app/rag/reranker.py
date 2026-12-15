import argparse
from functools import lru_cache

import cohere

from app.config import get_settings
from app.rag.retriever import retrieve
from app.tracing import get_langfuse

SUMMARY_KEYS = ("chunk_id", "source", "vector_rank", "vector_score", "rerank_rank", "rerank_score")


@lru_cache
def get_cohere_client() -> cohere.ClientV2:
    return cohere.ClientV2(api_key=get_settings().cohere_api_key.get_secret_value())


def summarize(chunk: dict) -> dict:
    return {key: chunk[key] for key in SUMMARY_KEYS if key in chunk}


def rerank(question: str, chunks: list[dict], top_n: int | None = None) -> list[dict]:
    if not chunks:
        return []
    s = get_settings()
    top_n = min(top_n or s.rerank_top_n, len(chunks))

    with get_langfuse().start_as_current_observation(
        name="rerank",
        as_type="span",
        input={
            "question": question,
            "top_n": top_n,
            "candidates": [summarize(c) for c in chunks],
        },
        metadata={"rerank_model": s.rerank_model},
    ) as span:
        response = get_cohere_client().rerank(
            model=s.rerank_model,
            query=question,
            documents=[c["text"] for c in chunks],
            top_n=top_n,
        )

        reranked = []
        for rank, result in enumerate(response.results, start=1):
            chunk = dict(chunks[result.index])
            chunk["rerank_rank"] = rank
            chunk["rerank_score"] = round(result.relevance_score, 4)
            reranked.append(chunk)

        kept = {c["chunk_id"] for c in reranked}
        billed = response.meta.billed_units if response.meta else None
        span.update(
            output={
                "reranked": [summarize(c) for c in reranked],
                "dropped": [c["chunk_id"] for c in chunks if c["chunk_id"] not in kept],
            },
            metadata={
                "top_rerank_score": reranked[0]["rerank_score"] if reranked else None,
                "search_units": billed.search_units if billed else None,
            },
        )

    return reranked


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve, then rerank, and show before/after.")
    parser.add_argument("question")
    args = parser.parse_args()

    candidates = retrieve(args.question)
    if not candidates:
        print("No chunks found. Is the index empty? Run: python -m scripts.ingest")
        return
    print("BEFORE (vector search):")
    for c in candidates:
        print(f"  {c['vector_rank']}. {c['vector_score']:.4f}  {c['chunk_id']}")

    print("AFTER (Cohere rerank):")
    for c in rerank(args.question, candidates):
        print(f"  {c['rerank_rank']}. {c['rerank_score']:.4f}  {c['chunk_id']:<22} (was #{c['vector_rank']})")
    get_langfuse().flush()


if __name__ == "__main__":
    main()
