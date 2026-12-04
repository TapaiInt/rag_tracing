from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr, model_validator

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file = ENV_FILE, env_file_encoding = "utf-8", extra = "ignore")

    openai_api_key: SecretStr
    cohere_api_key: SecretStr
    langfuse_public_key: SecretStr
    langfuse_secret_key: SecretStr
    langfuse_base_url: str

    app_version: str = "0.1.0"
    environment: str = Field(default="dev", validation_alias="LANGFUSE_TRACING_ENVIRONMENT")

    # --- models ---
    llm_model: str = "gpt-4o-mini"
    judge_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    rerank_model: str = "rerank-v3.5"

    # --- data and index ---
    docs_dir: str = "data/docs"
    chroma_dir: str = "chroma_db"
    collection_name: str = "docs"
    chunk_size: int = Field(default=300, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)

    # --- retrieval ---
    top_k: int = Field(default=6, gt=0)
    rerank_top_n: int = Field(default=3, gt=0)

    # --- prompt and evaluation ---
    prompt_name: str = "rag-answer"
    eval_db_path: str = "eval_results.db"

    @model_validator(mode="after")
    def check_relations(self) -> "Settings":
        if(self.chunk_overlap >= self.chunk_size):
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if(self.rerank_top_n > self.top_k):
            raise ValueError("RERANK_TOP_N must be smaller than or equal to TOP_K")
        return self

    @lru_cache()
    def get_settings() -> "Settings":
        return Settings()