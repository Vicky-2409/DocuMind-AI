from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from app.domain.models import DocumentStatus


class DocumentResponse(BaseModel):
    id: str
    filename: str
    status: DocumentStatus
    page_count: int
    chunk_count: int
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int


class UploadDocumentItem(BaseModel):
    id: str
    filename: str
    status: DocumentStatus


class UploadResponse(BaseModel):
    documents: list[UploadDocumentItem]
    message: str = "Documents queued for indexing"


class ReindexResponse(BaseModel):
    id: str
    filename: str
    status: DocumentStatus
    message: str = "Document queued for re-indexing"


class DeleteResponse(BaseModel):
    id: str
    message: str = "Document deleted successfully"
