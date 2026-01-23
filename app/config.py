from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "DocuMind AI"
    app_version: str = "1.0.0"
    log_level: str = "INFO"

    chunk_size: int = 1000
    chunk_overlap: int = 200

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    top_k_retrieval: int = 5
    similarity_threshold: float = 0.3

    llm_provider: Literal["openai", "ollama"] = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"

    chroma_persist_dir: Path = Path("./data/chroma")
    upload_dir: Path = Path("./data/uploads")
    metadata_file: Path = Path("./data/metadata.json")

    max_upload_files: int = 50
    max_file_size_mb: int = 50

    uvicorn_workers: int = 4
    indexing_concurrency: int = 4
    embedding_batch_size: int = 64
    memory_window_size: int = 10

    chroma_collection_name: str = Field(default="documind_documents")

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
