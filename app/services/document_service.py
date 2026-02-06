import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from fastapi import UploadFile

from app.config import Settings
from app.core.exceptions import DocumentNotFoundError, UploadValidationError
from app.core.logging import get_logger
from app.domain.models import DocumentRecord, DocumentStatus

logger = get_logger(__name__)


class DocumentService:
    """Manages PDF file storage and document metadata registry."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.upload_dir = settings.upload_dir
        self.metadata_file = settings.metadata_file
        self._lock = Lock()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.metadata_file.exists():
            self._save_all([])

    def _load_all(self) -> list[DocumentRecord]:
        with self._lock:
            if not self.metadata_file.exists():
                return []
            data = json.loads(self.metadata_file.read_text(encoding="utf-8"))
            return [DocumentRecord.model_validate(item) for item in data]

    def _save_all(self, records: list[DocumentRecord]) -> None:
        with self._lock:
            payload = [r.model_dump(mode="json") for r in records]
            self.metadata_file.write_text(
                json.dumps(payload, indent=2, default=str),
                encoding="utf-8",
            )

    def list_documents(self) -> list[DocumentRecord]:
        return self._load_all()

    def get_document(self, doc_id: str) -> DocumentRecord:
        for doc in self._load_all():
            if doc.id == doc_id:
                return doc
        raise DocumentNotFoundError(doc_id)

    def _validate_pdf(self, file: UploadFile, content: bytes) -> None:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise UploadValidationError(f"Invalid file type: {file.filename}")
        if len(content) > self.settings.max_file_size_bytes:
            raise UploadValidationError(
                f"File {file.filename} exceeds max size of "
                f"{self.settings.max_file_size_mb}MB"
            )
        if not content.startswith(b"%PDF"):
            raise UploadValidationError(f"File {file.filename} is not a valid PDF")

    async def save_uploads(self, files: list[UploadFile]) -> list[DocumentRecord]:
        if not files:
            raise UploadValidationError("No files provided")
        if len(files) > self.settings.max_upload_files:
            raise UploadValidationError(
                f"Maximum {self.settings.max_upload_files} files allowed per upload"
            )

        records = self._load_all()
        created: list[DocumentRecord] = []

        for file in files:
            content = await file.read()
            self._validate_pdf(file, content)

            doc_id = str(uuid.uuid4())
            safe_name = Path(file.filename or "document.pdf").name
            file_path = self.upload_dir / f"{doc_id}_{safe_name}"
            file_path.write_bytes(content)

            record = DocumentRecord(
                id=doc_id,
                filename=safe_name,
                status=DocumentStatus.PENDING,
                file_path=str(file_path),
            )
            records.append(record)
            created.append(record)
            logger.info("Saved upload doc_id=%s filename=%s", doc_id, safe_name)

        self._save_all(records)
        return created

    def update_document(self, record: DocumentRecord) -> DocumentRecord:
        records = self._load_all()
        updated = False
        for idx, doc in enumerate(records):
            if doc.id == record.id:
                record.updated_at = datetime.now(timezone.utc)
                records[idx] = record
                updated = True
                break

        if not updated:
            raise DocumentNotFoundError(record.id)

        self._save_all(records)
        return record

    def delete_document(self, doc_id: str) -> DocumentRecord:
        records = self._load_all()
        target: DocumentRecord | None = None
        remaining: list[DocumentRecord] = []

        for doc in records:
            if doc.id == doc_id:
                target = doc
            else:
                remaining.append(doc)

        if target is None:
            raise DocumentNotFoundError(doc_id)

        file_path = Path(target.file_path)
        if file_path.exists():
            file_path.unlink()

        self._save_all(remaining)
        logger.info("Deleted document doc_id=%s", doc_id)
        return target
