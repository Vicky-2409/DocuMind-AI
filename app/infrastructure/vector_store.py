from typing import Optional

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

from app.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class VectorStore:
    """ChromaDB vector store wrapper with document-scoped operations."""

    def __init__(
        self,
        settings: Settings,
        embedding_function: HuggingFaceEmbeddings,
    ):
        self.settings = settings
        self._store = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=embedding_function,
            persist_directory=str(settings.chroma_persist_dir),
        )

    @property
    def store(self) -> Chroma:
        return self._store

    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        self._store.add_documents(documents=documents, ids=ids)

    def delete_by_doc_id(self, doc_id: str) -> int:
        collection = self._store._collection
        results = collection.get(where={"doc_id": doc_id})
        ids = results.get("ids", [])
        if ids:
            collection.delete(ids=ids)
            logger.info("Deleted %d chunks for doc_id=%s", len(ids), doc_id)
        return len(ids)

    def similarity_search_with_scores(
        self,
        query: str,
        k: int,
        document_ids: Optional[list[str]] = None,
    ) -> list[tuple[Document, float]]:
        return self._store.similarity_search_with_relevance_scores(query, k=k)

    def count_by_doc_id(self, doc_id: str) -> int:
        collection = self._store._collection
        results = collection.get(where={"doc_id": doc_id})
        return len(results.get("ids", []))
