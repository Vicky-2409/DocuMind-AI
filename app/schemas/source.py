from datetime import datetime

from pydantic import BaseModel

from app.schemas.chat import SourceItem


class SourceDetailResponse(BaseModel):
    query_id: str
    session_id: str
    question: str
    answer: str
    confidence_score: float
    sources: list[SourceItem]
    created_at: datetime
