# docqa-rag

A Retrieval-Augmented Generation (RAG) pipeline for document Q&A. Upload PDF, DOCX, or TXT files and ask natural language questions — the system retrieves relevant chunks via semantic search and generates answers using an LLM.

## Architecture

```mermaid
graph LR
    subgraph Ingestion
        A[Upload Document] --> B[Parse PDF/DOCX/TXT]
        B --> C[Recursive Chunking]
        C --> D[Generate Embeddings]
        D --> E[(Qdrant)]
    end

    subgraph Query
        F[User Question] --> G[Embed Query]
        G --> H[Semantic Search]
        E --> H
        H --> I[Assemble Context]
        I --> J[LLM Generate Answer]
        J --> K[Answer + Sources]
    end
```

## Architecture Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| No LangChain | Custom pipeline | Shows deeper understanding of RAG internals; avoids unnecessary abstraction layer |
| Qdrant | Vector database | Purpose-built for vector search; supports filtering, payloads, and in-memory mode for tests |
| Custom text splitter | Recursive chunking | Paragraph → sentence → word fallback preserves semantic coherence better than fixed-size splits |
| Embedding abstraction | Interface pattern | Swap between sentence-transformers (free, local) and OpenAI embeddings via config |
| Async throughout | FastAPI + async Qdrant | Non-blocking I/O for concurrent requests; natural fit with FastAPI |
| Pydantic Settings | Config management | Type-safe configuration with env var support and validation |
| In-memory Qdrant for tests | No Docker in CI | Fast, isolated tests without external dependencies |
| Factory pattern for parsers | Parser registry | Easy to add new document formats without modifying existing code |

## How to Run

### Prerequisites
- Python 3.12+
- Docker & Docker Compose (for Qdrant)
- OpenAI API key (for `/qa/ask` endpoint)

### With Docker Compose

```bash
cp .env.example .env
# Edit .env — set OPENAI_API_KEY for LLM features

docker compose up --build
```

App runs at `http://localhost:8000`, Qdrant dashboard at `http://localhost:6333/dashboard`.

### Local Development

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Start Qdrant
docker run -d -p 6333:6333 qdrant/qdrant

cp .env.example .env
make dev
```

## How to Test

```bash
pip install -r requirements.txt
make test
```

Tests use Qdrant's in-memory mode — no Docker or external services needed.

```bash
# With coverage
make test-cov
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/documents/upload` | Upload a PDF, DOCX, or TXT file |
| `GET` | `/documents` | List all uploaded documents |
| `DELETE` | `/documents/{document_id}` | Remove a document and its vectors |
| `POST` | `/qa/ask` | Ask a question — returns RAG-generated answer with sources |
| `POST` | `/qa/search` | Semantic search only — returns matching chunks |
| `GET` | `/health` | Health check with Qdrant connectivity status |

### Example: Upload & Ask

```bash
# Upload a document
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@paper.pdf"

# Ask a question
curl -X POST http://localhost:8000/qa/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main findings?"}'
```

Interactive API docs available at `http://localhost:8000/docs`.
