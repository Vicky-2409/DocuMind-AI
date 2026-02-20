# DocuMind AI

Production-ready RAG-based Document Intelligence Chatbot built with Python, LangChain, ChromaDB, HuggingFace Sentence Transformers, and FastAPI.

## Quick Start

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY

pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

API: http://localhost:8000
Swagger UI: http://localhost:8000/docs
