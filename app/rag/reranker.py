import argparse

from functools import lru_cache

import cohere

from app.config import get_settings, Settings
from app.rag.retriever import retrieve

@lru_cache()
def get_cohere_client() -> cohere.ClientV2:
    s: Settings = get_settings()
    return cohere.ClientV2(api_key=s.cohere_api_key.get_secret_value())

def rerank(question: str, chunks: list[dict], top_n: int | None = None) -> list[dict]:
    if not chunks:
        return []
    s: Settings = get_settings()
    top_n = min(top_n or s.rerank_top_n, len(chunks))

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


if __name__ == "__main__":
    main()