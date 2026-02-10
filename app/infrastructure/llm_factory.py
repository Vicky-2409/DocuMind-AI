from langchain_core.language_models.chat_models import BaseChatModel
from langchain_community.chat_models import ChatOllama
from langchain_openai import ChatOpenAI

from app.config import Settings
from app.core.exceptions import DocuMindError
from app.core.logging import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are DocuMind AI, a document intelligence assistant.

STRICT RULES:
1. Answer ONLY using the provided context from uploaded documents.
2. If the answer is not contained in the context, respond exactly with:
   "I don't know based on the uploaded documents."
3. Do not use outside knowledge or make assumptions beyond the context.
4. When possible, cite page numbers from the context in your answer.
5. Be concise, accurate, and professional.

Context from documents:
{context}

Conversation history:
{chat_history}"""


def create_llm(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise DocuMindError(
                "OPENAI_API_KEY is required when LLM_PROVIDER=openai",
                status_code=500,
            )
        logger.info("Using OpenAI model: %s", settings.openai_model)
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )

    if settings.llm_provider == "ollama":
        logger.info("Using Ollama model: %s", settings.ollama_model)
        return ChatOllama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=0,
        )

    raise DocuMindError(
        f"Unsupported LLM provider: {settings.llm_provider}",
        status_code=500,
    )
