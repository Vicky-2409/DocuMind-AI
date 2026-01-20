class DocuMindError(Exception):
    """Base application error."""

    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class DocumentNotFoundError(DocuMindError):
    def __init__(self, document_id: str):
        super().__init__(f"Document not found: {document_id}", status_code=404)


class QueryNotFoundError(DocuMindError):
    def __init__(self, query_id: str):
        super().__init__(f"Query not found: {query_id}", status_code=404)


class IndexingError(DocuMindError):
    def __init__(self, message: str):
        super().__init__(message, status_code=500)


class UploadValidationError(DocuMindError):
    def __init__(self, message: str):
        super().__init__(message, status_code=400)
