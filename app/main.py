from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.deps import init_app_state
from app.api.v1 import chat, documents, sources
from app.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import setup_logging


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_logging()
    init_app_state()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Production RAG-based document intelligence chatbot. "
            "Upload PDFs and ask questions grounded in your documents."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api = APIRouter(prefix="/api/v1")
    api.include_router(documents.router)
    api.include_router(chat.router)
    api.include_router(sources.router)

    @app.get("/health", tags=["Health"])
    def health():
        return {
            "status": "healthy",
            "service": settings.app_name,
            "version": settings.app_version,
        }

    app.include_router(api)
    register_exception_handlers(app)
    return app


app = create_app()
