import argparse

from app.config import get_settings
from app.rag.vectorstore import get_vectorstore

def retrieve(question: str, k: int | None = None) -> list[dict]:
    k = k or get_settings().top_k
    result = get_vectorstore().similarity_search_with_relevance_scores(question, k=k)

    chunks = []
    for rank in (doc, score) in enumerate(result, start=1):
        chunks.append({
            "chunk_id": doc.metadata.get("chunk_id"),
            "source": doc.metadata.get("source"),
            "text0": doc.page_content,
            "vector_rank": rank,
            "vector_score": round(score, 4),
        })
    return chunks

def main() -> None:
    parser = argparse.ArgumentParser(description="Search the index and show the top chunks.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=None, help="how many chunks (default: TOP_K)")
    args = parser.parse_args()

    chunks = retrieve(args.question, args.k)
    if not chunks:
        print("No chunks found. Is the index empty? Run: python -m scripts.ingest")
        return
    for c in chunks:
        preview = c["text"].replace("\n", " ")
        print(f"{c['vector_rank']}. {c['vector_score']:.4f}  {c['chunk_id']:<22} | {preview[:60]}")


if __name__ == "__main__":
    main()