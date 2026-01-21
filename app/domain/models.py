from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    PENDING = "pending"
    INDEXING = "indexing"
    INDEXED = "indexed"
    FAILED = "failed"


class DocumentRecord(BaseModel):
    id: str
    filename: str
    status: DocumentStatus = DocumentStatus.PENDING
    page_count: int = 0
    chunk_count: int = 0
    file_path: str
    error_message: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SourceCitation(BaseModel):
    document_id: str
    document_name: str
    page_number: int
    snippet: str
    relevance_score: float


class ChatMessage(BaseModel):
    role: str
    content: str


class QueryRecord(BaseModel):
    id: str
    session_id: str
    question: str
    answer: str
    confidence_score: float
    sources: list[SourceCitation]
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
