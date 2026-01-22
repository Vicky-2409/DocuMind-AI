from typing import Optional

from pydantic import BaseModel, Field


class ChatQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(..., min_length=1, max_length=128)
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Optional list of document IDs to scope retrieval",
    )


class SourceItem(BaseModel):
    document_id: str
    document_name: str
    page_number: int
    snippet: str
    relevance_score: float


class ChatQueryResponse(BaseModel):
    query_id: str
    answer: str
    confidence_score: float
    sources: list[SourceItem]
    session_id: str
