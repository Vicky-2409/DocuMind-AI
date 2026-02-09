import uuid
from datetime import datetime, timezone

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import Settings
from app.core.logging import get_logger
from app.domain.models import QueryRecord, SourceCitation
from app.infrastructure.llm_factory import SYSTEM_PROMPT, create_llm
from app.infrastructure.memory import SessionMemoryManager
from app.infrastructure.vector_store import VectorStore
from app.services.indexing_service import QueryStore

logger = get_logger(__name__)

UNKNOWN_RESPONSE = "I don't know based on the uploaded documents."


def _format_context(documents: list[Document]) -> str:
    parts: list[str] = []
    for i, doc in enumerate(documents, start=1):
        meta = doc.metadata
        doc_name = meta.get("doc_name", meta.get("source", "Unknown"))
        page = meta.get("page_number", "?")
        parts.append(
            f"[Source {i}] Document: {doc_name}, Page: {page}\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(parts)


def _build_sources(
    scored_docs: list[tuple[Document, float]],
) -> list[SourceCitation]:
    sources: list[SourceCitation] = []
    for doc, score in scored_docs:
        meta = doc.metadata
        snippet = doc.page_content[:300].strip()
        if len(doc.page_content) > 300:
            snippet += "..."
        sources.append(
            SourceCitation(
                document_id=meta.get("doc_id", ""),
                document_name=meta.get("doc_name", meta.get("source", "Unknown")),
                page_number=int(meta.get("page_number", 0)),
                snippet=snippet,
                relevance_score=round(float(score), 4),
            )
        )
    return sources


class RAGService:
    """Retrieval-augmented generation with strict grounding."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        memory_manager: SessionMemoryManager,
        query_store: QueryStore,
    ):
        self.settings = settings
        self.vector_store = vector_store
        self.memory_manager = memory_manager
        self.query_store = query_store
        self.llm = create_llm(settings)

    def query(
        self,
        question: str,
        session_id: str,
        document_ids: list[str] | None = None,
    ) -> QueryRecord:
        scored_docs = self.vector_store.similarity_search_with_scores(
            query=question,
            k=self.settings.top_k_retrieval,
            document_ids=document_ids,
        )

        filtered = [
            (doc, score)
            for doc, score in scored_docs
            if score >= self.settings.similarity_threshold
        ]

        if not filtered:
            answer = UNKNOWN_RESPONSE
            confidence = 0.0
            sources: list[SourceCitation] = []
        else:
            sources = _build_sources(filtered)
            confidence = round(
                sum(s for _, s in filtered) / len(filtered),
                4,
            )
            context = _format_context([doc for doc, _ in filtered])
            chat_history = self.memory_manager.get_history_text(session_id)

            prompt = SYSTEM_PROMPT.format(context=context, chat_history=chat_history)
            messages = [
                SystemMessage(content=prompt),
                HumanMessage(content=question),
            ]
            response = self.llm.invoke(messages)
            answer = str(response.content).strip()

            if not answer:
                answer = UNKNOWN_RESPONSE

        self.memory_manager.add_exchange(session_id, question, answer)

        record = QueryRecord(
            id=str(uuid.uuid4()),
            session_id=session_id,
            question=question,
            answer=answer,
            confidence_score=confidence,
            sources=sources,
            created_at=datetime.now(timezone.utc),
        )
        self.query_store.save(record)
        logger.info(
            "Query processed query_id=%s confidence=%.4f sources=%d",
            record.id,
            confidence,
            len(sources),
        )
        return record
