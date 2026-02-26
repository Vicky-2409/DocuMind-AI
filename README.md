# DocuMind AI

Production-ready **RAG-based Document Intelligence Chatbot** built with Python, LangChain, ChromaDB, HuggingFace Sentence Transformers, and FastAPI.

Upload PDF documents, index them with semantic embeddings, and ask natural language questions answered strictly from your uploaded content—with source citations, relevance scores, and conversational memory.

## Features

- **Multi-document upload** — Index 20+ PDFs simultaneously with async background processing
- **Structure-aware PDF extraction** — Page-level text extraction with metadata preservation
- **Intelligent chunking** — Configurable chunk size and overlap via LangChain
- **Semantic search** — HuggingFace `all-MiniLM-L6-v2` embeddings stored in ChromaDB
- **Grounded answers** — Strict RAG prompting to minimize hallucinations
- **Source citations** — Document name, page number, snippet, and relevance score
- **Conversational memory** — Follow-up questions via session-based memory
- **Re-indexing** — Update or remove documents and refresh the vector index
- **Production API** — FastAPI with Swagger docs, validation, logging, and Docker deployment

## Architecture

```
Upload PDF → PyPDF Extract → Chunk → Embed (HF) → ChromaDB
Query → Retrieve (similarity) → LLM (OpenAI/Ollama) → Answer + Citations
```

## Quick Start

### 1. Configure environment

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

### 2. Run with Docker Compose

```bash
docker compose up --build
```

API available at: **http://localhost:8000**  
Swagger UI: **http://localhost:8000/docs**

### 3. Local development (without Docker)

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## API Usage

### Upload documents

```bash
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
  -H "accept: application/json" \
  -F "files=@report.pdf" \
  -F "files=@manual.pdf"
```

### List indexed documents

```bash
curl "http://localhost:8000/api/v1/documents"
```

### Query the chatbot

```bash
curl -X POST "http://localhost:8000/api/v1/chat/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the key findings?",
    "session_id": "user-session-001"
  }'
```

Response:

```json
{
  "query_id": "uuid",
  "answer": "...",
  "confidence_score": 0.87,
  "session_id": "user-session-001",
  "sources": [
    {
      "document_id": "...",
      "document_name": "report.pdf",
      "page_number": 12,
      "snippet": "...",
      "relevance_score": 0.91
    }
  ]
}
```

### Retrieve citation sources

```bash
curl "http://localhost:8000/api/v1/sources/{query_id}"
```

### Delete a document

```bash
curl -X DELETE "http://localhost:8000/api/v1/documents/{doc_id}"
```

### Re-index a document

```bash
curl -X POST "http://localhost:8000/api/v1/documents/{doc_id}/reindex"
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `CHUNK_SIZE` | 1000 | Text chunk size in characters |
| `CHUNK_OVERLAP` | 200 | Overlap between chunks |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | HuggingFace embedding model |
| `TOP_K_RETRIEVAL` | 5 | Number of chunks to retrieve |
| `SIMILARITY_THRESHOLD` | 0.3 | Minimum relevance score |
| `LLM_PROVIDER` | openai | `openai` or `ollama` |
| `OPENAI_MODEL` | gpt-4o-mini | OpenAI model name |
| `UVICORN_WORKERS` | 4 | Number of API workers |
| `MAX_UPLOAD_FILES` | 50 | Max PDFs per upload request |

## Self-Hosted LLM (Ollama)

```bash
# Start with Ollama profile
docker compose --profile local-llm up --build

# In .env:
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://ollama:11434
OLLAMA_MODEL=llama3
```

## Project Structure

```
app/
├── api/v1/          # REST endpoints
├── core/            # Logging, exceptions
├── domain/          # Domain models
├── infrastructure/  # PDF, chunker, embeddings, ChromaDB, LLM
├── schemas/         # Pydantic DTOs
└── services/        # Business logic
```

## Testing

```bash
pip install -r requirements.txt
pytest -v
```

## Performance Notes

- ChromaDB HNSW index for fast similarity search
- Embedding model pre-cached in Docker image
- Batch embedding during indexing (64 chunks/batch)
- 4 Uvicorn workers for concurrent query handling
- Designed for 1,000+ page corpora and 150+ queries/minute

## License

MIT
