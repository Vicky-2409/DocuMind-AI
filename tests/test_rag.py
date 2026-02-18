from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.infrastructure.memory import SessionMemoryManager
from app.services.indexing_service import QueryStore
from app.services.rag_service import RAGService, UNKNOWN_RESPONSE


@pytest.fixture
def rag_service(settings):
    vector_store = MagicMock()
    memory = SessionMemoryManager(settings)
    query_store = QueryStore()
    with patch("app.services.rag_service.create_llm") as mock_llm_factory:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(
            content="DocuMind AI is a RAG chatbot based on page 1."
        )
        mock_llm_factory.return_value = mock_llm
        service = RAGService(settings, vector_store, memory, query_store)
    return service, vector_store, query_store


def test_rag_returns_sources_and_confidence(rag_service):
    service, vector_store, query_store = rag_service
    vector_store.similarity_search_with_scores.return_value = [
        (
            Document(
                page_content="DocuMind AI is a RAG chatbot for documents.",
                metadata={
                    "doc_id": "doc-1",
                    "doc_name": "guide.pdf",
                    "page_number": 1,
                },
            ),
            0.85,
        )
    ]

    record = service.query("What is DocuMind AI?", session_id="sess-1")

    assert record.confidence_score == 0.85
    assert len(record.sources) == 1
    assert record.sources[0].document_name == "guide.pdf"
    assert record.sources[0].page_number == 1
    assert "RAG chatbot" in record.answer
    assert query_store.get(record.id) is not None


def test_rag_unknown_when_no_relevant_context(rag_service):
    service, vector_store, _ = rag_service
    vector_store.similarity_search_with_scores.return_value = [
        (
            Document(
                page_content="Unrelated content.",
                metadata={"doc_id": "d", "doc_name": "x.pdf", "page_number": 1},
            ),
            0.1,
        )
    ]

    record = service.query("What is the weather?", session_id="sess-2")
    assert record.answer == UNKNOWN_RESPONSE
    assert record.confidence_score == 0.0
    assert record.sources == []
