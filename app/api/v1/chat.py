from fastapi import APIRouter, Depends

from app.api.deps import get_chat_service
from app.schemas.chat import ChatQueryRequest, ChatQueryResponse, SourceItem
from app.services.chat_service import ChatService

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/query", response_model=ChatQueryResponse)
def query_chatbot(
    payload: ChatQueryRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatQueryResponse:
    record = chat_service.ask(
        question=payload.question,
        session_id=payload.session_id,
        document_ids=payload.document_ids,
    )
    return ChatQueryResponse(
        query_id=record.id,
        answer=record.answer,
        confidence_score=record.confidence_score,
        session_id=record.session_id,
        sources=[
            SourceItem(
                document_id=s.document_id,
                document_name=s.document_name,
                page_number=s.page_number,
                snippet=s.snippet,
                relevance_score=s.relevance_score,
            )
            for s in record.sources
        ],
    )
