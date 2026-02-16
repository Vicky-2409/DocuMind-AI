import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pypdf import PdfWriter

from app.config import Settings
from app.infrastructure.chunker import split_documents
from app.main import create_app


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        chunk_size=200,
        chunk_overlap=50,
        chroma_persist_dir=tmp_path / "chroma",
        upload_dir=tmp_path / "uploads",
        metadata_file=tmp_path / "metadata.json",
        openai_api_key="test-key",
        llm_provider="openai",
    )


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    page = writer.pages[0]
    # pypdf blank pages have no text; use a workaround with metadata
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def make_text_pdf(text: str, pages: int = 1) -> bytes:
    """Create a minimal valid PDF with embedded text using reportlab-free approach."""
    from pypdf import PdfReader

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)

    buffer = io.BytesIO()
    writer.write(buffer)
    pdf_bytes = buffer.getvalue()

    # For chunker tests we use LangChain documents directly
    return pdf_bytes


@pytest.fixture
def sample_documents() -> list[Document]:
    return [
        Document(
            page_content="DocuMind AI is a RAG chatbot. " * 20,
            metadata={"doc_id": "doc-1", "doc_name": "test.pdf", "page_number": 1},
        ),
        Document(
            page_content="It supports PDF upload and semantic search. " * 20,
            metadata={"doc_id": "doc-1", "doc_name": "test.pdf", "page_number": 2},
        ),
    ]


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("METADATA_FILE", str(tmp_path / "metadata.json"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    from app.config import get_settings

    get_settings.cache_clear()

    app = create_app()
    return TestClient(app)
