from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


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


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(DocuMindError)
    async def documind_error_handler(_: Request, exc: DocuMindError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def generic_error_handler(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected error occurred."},
        )
