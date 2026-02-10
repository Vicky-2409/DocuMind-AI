import asyncio
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from app.config import Settings
from app.core.exceptions import IndexingError
from app.core.logging import LogContext, get_logger
from app.domain.models import DocumentStatus, QueryRecord, SourceCitation
from app.infrastructure.chunker import split_documents
from app.infrastructure.pdf_loader import extract_pages, pages_to_documents
from app.infrastructure.vector_store import VectorStore
from app.services.document_service import DocumentService

logger = get_logger(__name__)


class QueryStore:
    """In-memory store for query citations (per worker)."""

    def __init__(self):
        self._queries: dict[str, QueryRecord] = {}
        self._lock = Lock()

    def save(self, record: QueryRecord) -> None:
        with self._lock:
            self._queries[record.id] = record

    def get(self, query_id: str) -> QueryRecord | None:
        with self._lock:
            return self._queries.get(query_id)


class IndexingService:
    """Async PDF indexing pipeline: extract → chunk → embed → ChromaDB."""

    def __init__(
        self,
        settings: Settings,
        document_service: DocumentService,
        vector_store: VectorStore,
    ):
        self.settings = settings
        self.document_service = document_service
        self.vector_store = vector_store
        self._semaphore = asyncio.Semaphore(settings.indexing_concurrency)

    async def index_document(self, doc_id: str) -> None:
        async with self._semaphore:
            await asyncio.to_thread(self._index_document_sync, doc_id)

    def _index_document_sync(self, doc_id: str) -> None:
        log = LogContext(logger, doc_id=doc_id)
        record = self.document_service.get_document(doc_id)
        record.status = DocumentStatus.INDEXING
        record.error_message = None
        self.document_service.update_document(record)

        try:
            pdf_path = Path(record.file_path)
            if not pdf_path.exists():
                raise IndexingError(f"PDF file not found: {pdf_path}")

            self.vector_store.delete_by_doc_id(doc_id)

            pages = extract_pages(pdf_path)
            if not pages:
                raise IndexingError("No extractable text found in PDF")

            page_docs = pages_to_documents(pages, doc_id, record.filename)
            chunks = split_documents(page_docs, self.settings)

            chunk_ids = [f"{doc_id}_{uuid.uuid4().hex[:12]}" for _ in chunks]
            self.vector_store.add_documents_in_batches(
                chunks,
                chunk_ids,
                self.settings.embedding_batch_size,
            )

            record.status = DocumentStatus.INDEXED
            record.page_count = len(pages)
            record.chunk_count = len(chunks)
            record.updated_at = datetime.now(timezone.utc)
            self.document_service.update_document(record)
            log.info(
                "Indexing complete",
                pages=record.page_count,
                chunks=record.chunk_count,
            )

        except Exception as exc:
            log.error("Indexing failed", error=str(exc))
            record.status = DocumentStatus.FAILED
            record.error_message = str(exc)
            record.updated_at = datetime.now(timezone.utc)
            self.document_service.update_document(record)
            raise IndexingError(str(exc)) from exc

    async def reindex_document(self, doc_id: str) -> None:
        await self.index_document(doc_id)

    async def index_documents(self, doc_ids: list[str]) -> None:
        tasks = [self.index_document(doc_id) for doc_id in doc_ids]
        await asyncio.gather(*tasks, return_exceptions=True)
