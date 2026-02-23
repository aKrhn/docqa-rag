from functools import lru_cache

from qdrant_client import AsyncQdrantClient

from src.config import settings
from src.services.embedding import EmbeddingService, create_embedding_service
from src.services.vector_store import VectorStoreService
from src.services.llm import LLMService
from src.services.document_service import DocumentService
from src.services.qa_service import QAService


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return create_embedding_service()


_qdrant_client: AsyncQdrantClient | None = None


async def get_qdrant_client() -> AsyncQdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = AsyncQdrantClient(
            host=settings.qdrant_host, port=settings.qdrant_port
        )
    return _qdrant_client


async def close_qdrant_client():
    global _qdrant_client
    if _qdrant_client is not None:
        await _qdrant_client.close()
        _qdrant_client = None


def get_vector_store(
    client: AsyncQdrantClient, embedding: EmbeddingService
) -> VectorStoreService:
    return VectorStoreService(client, settings.qdrant_collection, embedding.dimension)


def get_document_service(
    embedding: EmbeddingService, vector_store: VectorStoreService
) -> DocumentService:
    return DocumentService(embedding, vector_store)


def get_llm_service() -> LLMService:
    return LLMService()


def get_qa_service(
    embedding: EmbeddingService,
    vector_store: VectorStoreService,
    llm: LLMService,
) -> QAService:
    return QAService(embedding, vector_store, llm)
