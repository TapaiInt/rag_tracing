import argparse
import hashlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import PROJECT_ROOT, get_settings
from app.rag.vectorstore import get_vectorstore, save_index_meta

SUPPORTED_SUFFIXES = {".txt", ".md"}

def load_documents(docs_dir: Path) -> list[Document]:
    document= []
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8")
            document.append(Document(page_content=text, metadata={"source": str(path.name)}))
    return document

def split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True
    )
    chunks = splitter.split_documents(documents)
    counters: Counter[str] = Counter()
    for chunk in chunks:
        source = chunk.metadata["source"]
        counters[source] += 1
        chunk.metadata["chunk_id"] = f"{source}#{counters[source]}"
    return chunks

def corpus_hash(documents: list[Document]) -> str:
    digest = hashlib.sha256()
    for doc in documents:
        digest.update(doc.metadata["source"].encode("utf-8"))
        digest.update(doc.page_content.encode("utf-8"))
    return digest.hexdigest()[:12]

def print_chunks(chunks: list[Document], limit: int) -> None:
    for chunk in chunks[:limit]:
        preview = chunk.page_content.replace("\n", " ")
        print(f"  {chunk.metadata['chunk_id']:<22} {len(chunk.page_content):>4} chars | {preview[:70]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Chroma index from data/docs.")
    parser.add_argument("--dry-run", action="store_true", help="split and show chunks, but don't embed or store")
    parser.add_argument("--show", type=int, default=5, help="how many chunks to preview")
    args = parser.parse_args()

    s = get_settings()
    docs_dir = PROJECT_ROOT / s.docs_dir
    documents = load_documents(docs_dir)
    if not documents:
        raise SystemExit(f"No .md or .txt files found in {docs_dir}")

    chunks = split_documents(documents, s.chunk_size, s.chunk_overlap)
    per_source = Counter(chunk.metadata["source"] for chunk in chunks)

    print(f"Loaded {len(documents)} documents -> {len(chunks)} chunks "
          f"(chunk_size={s.chunk_size}, chunk_overlap={s.chunk_overlap})")
    for source, count in sorted(per_source.items()):
        print(f"  {source:<22} {count} chunks")
    print("Preview:")
    print_chunks(chunks, args.show)

    if args.dry_run:
        print("\nDry run: nothing embedded or stored.")
        return

    vectorstore = get_vectorstore()
    vectorstore.reset_collection()
    vectorstore.add_documents(chunks, ids=[chunk.metadata["chunk_id"] for chunk in chunks])

    now = datetime.now(timezone.utc)
    meta = {
        "index_version": now.strftime("%Y%m%d-%H%M%S"),
        "built_at": now.isoformat(timespec="seconds"),
        "corpus_hash": corpus_hash(documents),
        "documents": len(documents),
        "chunks": len(chunks),
        "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap,
        "embedding_model": s.embedding_model,
        "collection_name": s.collection_name,
    }
    save_index_meta(meta)
    print(f"\nStored {len(chunks)} chunks in collection '{s.collection_name}'. "
          f"index_version={meta['index_version']}")


if __name__ == "__main__":
    main()