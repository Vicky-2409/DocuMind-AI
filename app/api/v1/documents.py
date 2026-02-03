from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile

from app.api.deps import get_document_service, get_indexing_service
from app.schemas.document import (
    DeleteResponse,
    DocumentListResponse,
    DocumentResponse,
    ReindexResponse,
    UploadDocumentItem,
    UploadResponse,
)
from app.services.document_service import DocumentService
from app.services.indexing_service import IndexingService

router = APIRouter(prefix="/documents", tags=["Documents"])


def _to_response(doc) -> DocumentResponse:
    return DocumentResponse(
        id=doc.id,
        filename=doc.filename,
        status=doc.status,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        error_message=doc.error_message,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    document_service: DocumentService = Depends(get_document_service),
    indexing_service: IndexingService = Depends(get_indexing_service),
) -> UploadResponse:
    records = await document_service.save_uploads(files)
    doc_ids = [r.id for r in records]

    async def run_indexing() -> None:
        await indexing_service.index_documents(doc_ids)

    background_tasks.add_task(run_indexing)

    return UploadResponse(
        documents=[
            UploadDocumentItem(id=r.id, filename=r.filename, status=r.status)
            for r in records
        ]
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    docs = document_service.list_documents()
    return DocumentListResponse(
        documents=[_to_response(d) for d in docs],
        total=len(docs),
    )


@router.get("/{doc_id}", response_model=DocumentResponse)
def get_document(
    doc_id: str,
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    return _to_response(document_service.get_document(doc_id))


@router.delete("/{doc_id}", response_model=DeleteResponse)
def delete_document(
    doc_id: str,
    document_service: DocumentService = Depends(get_document_service),
    indexing_service: IndexingService = Depends(get_indexing_service),
) -> DeleteResponse:
    document_service.get_document(doc_id)
    indexing_service.vector_store.delete_by_doc_id(doc_id)
    document_service.delete_document(doc_id)
    return DeleteResponse(id=doc_id)


@router.post("/{doc_id}/reindex", response_model=ReindexResponse)
async def reindex_document(
    doc_id: str,
    background_tasks: BackgroundTasks,
    document_service: DocumentService = Depends(get_document_service),
    indexing_service: IndexingService = Depends(get_indexing_service),
) -> ReindexResponse:
    record = document_service.get_document(doc_id)
    background_tasks.add_task(indexing_service.reindex_document, doc_id)
    return ReindexResponse(id=record.id, filename=record.filename, status=record.status)
