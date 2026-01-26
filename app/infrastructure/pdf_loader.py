import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PageContent:
    page_number: int
    text: str


def _normalize_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned = []
    for para in paragraphs:
        lines = [line.strip() for line in para.split("\n") if line.strip()]
        if lines:
            cleaned.append(" ".join(lines))
    return "\n\n".join(cleaned)


def extract_pages(pdf_path: Path) -> list[PageContent]:
    """Extract text from PDF preserving page boundaries."""
    reader = PdfReader(str(pdf_path))
    pages: list[PageContent] = []

    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        normalized = _normalize_text(raw_text)
        if normalized.strip():
            pages.append(PageContent(page_number=idx, text=normalized))

    logger.info("Extracted %d pages from %s", len(pages), pdf_path.name)
    return pages


def pages_to_documents(
    pages: list[PageContent],
    doc_id: str,
    doc_name: str,
) -> list[Document]:
    """Convert page content to LangChain Document objects with metadata."""
    documents: list[Document] = []
    for page in pages:
        documents.append(
            Document(
                page_content=page.text,
                metadata={
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page_number": page.page_number,
                    "source": doc_name,
                },
            )
        )
    return documents
