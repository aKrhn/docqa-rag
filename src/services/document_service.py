import logging
from uuid import uuid4

from src.parsers.factory import get_parser
from src.services.chunking import recursive_split
from src.services.embedding import EmbeddingService
from src.services.vector_store import VectorStoreService
from src.config import settings

logger = logging.getLogger(__name__)


# In-memory document registry
_documents: dict[str, dict] = {}


class DocumentService:
    def __init__(
        self,
        embedding: EmbeddingService,
        vector_store: VectorStoreService,
    ):
        self._embedding = embedding
        self._vector_store = vector_store

    async def upload(self, file_path: str, filename: str) -> dict:
        document_id = str(uuid4())

        # Parse
        parser = get_parser(filename)
        parsed = parser.parse(file_path)
        logger.info(f"Parsed {filename}: {len(parsed.text)} chars")

        # Chunk
        chunks = recursive_split(
            parsed.text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        logger.info(f"Created {len(chunks)} chunks")

        # Embed
        texts = [c.text for c in chunks]
        vectors = await self._embedding.embed_texts(texts)

        # Store in Qdrant
        chunk_dicts = [
            {
                "text": c.text,
                "chunk_index": c.chunk_index,
                "start_char": c.start_char,
                "end_char": c.end_char,
            }
            for c in chunks
        ]
        await self._vector_store.upsert_chunks(document_id, chunk_dicts, vectors)

        # Track in memory
        from datetime import datetime

        _documents[document_id] = {
            "document_id": document_id,
            "filename": filename,
            "chunk_count": len(chunks),
            "created_at": datetime.now().isoformat(),
        }

        return {
            "document_id": document_id,
            "filename": filename,
            "chunk_count": len(chunks),
            "status": "processed",
        }

    async def delete(self, document_id: str) -> bool:
        if document_id not in _documents:
            return False
        await self._vector_store.delete_document(document_id)
        del _documents[document_id]
        return True

    def list_documents(self) -> list[dict]:
        return list(_documents.values())
