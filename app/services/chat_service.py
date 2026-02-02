from app.core.exceptions import QueryNotFoundError
from app.domain.models import QueryRecord
from app.services.indexing_service import QueryStore
from app.services.rag_service import RAGService


class ChatService:
    """Orchestrates chat queries and citation retrieval."""

    def __init__(self, rag_service: RAGService, query_store: QueryStore):
        self.rag_service = rag_service
        self.query_store = query_store

    def ask(
        self,
        question: str,
        session_id: str,
        document_ids: list[str] | None = None,
    ) -> QueryRecord:
        return self.rag_service.query(
            question=question,
            session_id=session_id,
            document_ids=document_ids,
        )

    def get_sources(self, query_id: str) -> QueryRecord:
        record = self.query_store.get(query_id)
        if record is None:
            raise QueryNotFoundError(query_id)
        return record
