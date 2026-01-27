from langchain_community.embeddings import HuggingFaceEmbeddings

from app.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def create_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    """Create HuggingFace sentence-transformers embedding model."""
    logger.info("Loading embedding model: %s", settings.embedding_model)
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
