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

    def add_documents_in_batches(
        self,
        documents: list[Document],
        ids: list[str],
        batch_size: int,
    ) -> None:
        for start in range(0, len(documents), batch_size):
            end = start + batch_size
            batch_docs = documents[start:end]
            batch_ids = ids[start:end]
            self._store.add_documents(documents=batch_docs, ids=batch_ids)
            logger.debug(
                "Indexed batch %d-%d of %d chunks",
                start,
                min(end, len(documents)),
                len(documents),
            )

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all chunks belonging to a document. Returns count deleted."""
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
        search_kwargs: dict = {"k": k}
        if document_ids:
            if len(document_ids) == 1:
                search_kwargs["filter"] = {"doc_id": document_ids[0]}
            else:
                search_kwargs["filter"] = {"doc_id": {"$in": document_ids}}

        return self._store.similarity_search_with_relevance_scores(
            query, **search_kwargs
        )

    def count_by_doc_id(self, doc_id: str) -> int:
        collection = self._store._collection
        results = collection.get(where={"doc_id": doc_id})
        return len(results.get("ids", []))
