from fastapi import APIRouter, Depends

from app.api.deps import get_chat_service
from app.schemas.chat import SourceItem
from app.schemas.source import SourceDetailResponse
from app.services.chat_service import ChatService

router = APIRouter(prefix="/sources", tags=["Sources"])


@router.get("/{query_id}", response_model=SourceDetailResponse)
def get_citation_sources(
    query_id: str,
    chat_service: ChatService = Depends(get_chat_service),
) -> SourceDetailResponse:
    record = chat_service.get_sources(query_id)
    return SourceDetailResponse(
        query_id=record.id,
        session_id=record.session_id,
        question=record.question,
        answer=record.answer,
        confidence_score=record.confidence_score,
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
        created_at=record.created_at,
    )
