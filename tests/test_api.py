import io

from pypdf import PdfWriter


def _minimal_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "DocuMind AI"


def test_list_documents_empty(client):
    response = client.get("/api/v1/documents")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 0
    assert data["documents"] == []


def test_upload_invalid_file(client):
    response = client.post(
        "/api/v1/documents/upload",
        files={"files": ("test.txt", b"not a pdf", "text/plain")},
    )
    assert response.status_code == 400


def test_upload_pdf(client):
    pdf_bytes = _minimal_pdf()
    response = client.post(
        "/api/v1/documents/upload",
        files={"files": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["documents"]) == 1
    assert data["documents"][0]["filename"] == "sample.pdf"

    list_response = client.get("/api/v1/documents")
    assert list_response.status_code == 200
    assert list_response.json()["total"] == 1


def test_get_document_not_found(client):
    response = client.get("/api/v1/documents/nonexistent-id")
    assert response.status_code == 404
