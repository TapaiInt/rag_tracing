import json
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from app.config import PROJECT_ROOT, get_settings

INDEX_META_FILE = "index_meta.json"

def chroma_path() -> Path:
    s = get_settings()
    return PROJECT_ROOT / s.chroma_dir

@lru_cache()
def get_vectorstore() -> Chroma:
    s = get_settings()
    embedding = OpenAIEmbeddings(model=s.embedding_model, api_key=s.openai_api_key)
    return Chroma(
        collection_name=s.collection_name,
        embedding_function=embedding,
        persist_directory=str(chroma_path()),
        collection_configuration={
            "hnsw": {
                "space": "cosine"
            }
        }
    )

def save_index_meta(meta:dict) -> None:
    path = chroma_path() / INDEX_META_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

def load_index_meta() -> dict:
    path = chroma_path() / INDEX_META_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
