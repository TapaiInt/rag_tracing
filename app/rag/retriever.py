import argparse

from app.config import get_settings
from app.rag.vectorstore import get_vectorstore

import argparse

from app.config import get_settings
from app.rag.vectorstore import get_vectorstore
from app.tracing import get_langfuse


def retrieve(question: str, k: int | None = None) -> list[dict]:
    s = get_settings()
    k = k or s.top_k

    with get_langfuse().start_as_current_observation(
        name="retrieve",
        as_type="retriever",
        input={"question": question, "k": k},
        metadata={"embedding_model": s.embedding_model, "collection": s.collection_name},
    ) as span:
        results = get_vectorstore().similarity_search_with_relevance_scores(question, k=k)

        chunks = []
        for rank, (doc, score) in enumerate(results, start=1):
            chunks.append({
                "chunk_id": doc.metadata.get("chunk_id"),
                "source": doc.metadata.get("source"),
                "text": doc.page_content,
                "vector_rank": rank,
                "vector_score": round(score, 4),
            })

        span.update(
            output=chunks,
            metadata={
                "returned": len(chunks),
                "top_score": chunks[0]["vector_score"] if chunks else None,
            },
        )
        if not chunks:
            span.update(level="WARNING", status_message="No chunks returned. Is the index empty?")

    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the index and show the top chunks.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=None, help="how many chunks (default: TOP_K)")
    args = parser.parse_args()

    chunks = retrieve(args.question, args.k)
    get_langfuse().flush()
    if not chunks:
        print("No chunks found. Is the index empty? Run: python -m scripts.ingest")
        return
    for c in chunks:
        preview = c["text"].replace("\n", " ")
        print(f"{c['vector_rank']}. {c['vector_score']:.4f}  {c['chunk_id']:<22} | {preview[:60]}")


if __name__ == "__main__":
    main()
