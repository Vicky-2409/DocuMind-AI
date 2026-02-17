from langchain_core.documents import Document

from app.config import Settings
from app.infrastructure.chunker import split_documents


def test_split_documents_preserves_metadata(settings: Settings, sample_documents: list[Document]):
    chunks = split_documents(sample_documents, settings)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["doc_id"] == "doc-1"
        assert chunk.metadata["doc_name"] == "test.pdf"
        assert "page_number" in chunk.metadata
        assert "chunk_index" in chunk.metadata
        assert len(chunk.page_content) <= settings.chunk_size + 50


def test_split_respects_chunk_size(settings: Settings):
    long_text = "word " * 500
    docs = [
        Document(
            page_content=long_text,
            metadata={"doc_id": "d1", "doc_name": "a.pdf", "page_number": 1},
        )
    ]
    chunks = split_documents(docs, settings)
    assert len(chunks) >= 2
