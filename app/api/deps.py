from dataclasses import dataclass

from app.config import Settings, get_settings
from app.infrastructure.embeddings import create_embeddings
from app.infrastructure.memory import SessionMemoryManager
from app.infrastructure.vector_store import VectorStore
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.indexing_service import IndexingService, QueryStore
from app.services.rag_service import RAGService


@dataclass
class AppState:
    settings: Settings
    document_service: DocumentService
    indexing_service: IndexingService
    chat_service: ChatService
    query_store: QueryStore


_state: AppState | None = None


def init_app_state() -> AppState:
    global _state
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)

    embeddings = create_embeddings(settings)
    vector_store = VectorStore(settings, embeddings)
    document_service = DocumentService(settings)
    query_store = QueryStore()
    memory_manager = SessionMemoryManager(settings)
    rag_service = RAGService(settings, vector_store, memory_manager, query_store)
    chat_service = ChatService(rag_service, query_store)
    indexing_service = IndexingService(settings, document_service, vector_store)

    _state = AppState(
        settings=settings,
        document_service=document_service,
        indexing_service=indexing_service,
        chat_service=chat_service,
        query_store=query_store,
    )
    return _state


def get_app_state() -> AppState:
    if _state is None:
        return init_app_state()
    return _state


def get_document_service() -> DocumentService:
    return get_app_state().document_service


def get_indexing_service() -> IndexingService:
    return get_app_state().indexing_service


def get_chat_service() -> ChatService:
    return get_app_state().chat_service
