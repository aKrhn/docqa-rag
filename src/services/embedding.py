from abc import ABC, abstractmethod
import asyncio
from functools import partial

from src.config import settings


class EmbeddingService(ABC):
    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        ...


class SentenceTransformerEmbedding(EmbeddingService):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self._dimension = self._model.get_sentence_embedding_dimension()

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, partial(self._model.encode, texts, normalize_embeddings=True)
        )
        return embeddings.tolist()

    async def embed_query(self, query: str) -> list[float]:
        results = await self.embed_texts([query])
        return results[0]


class OpenAIEmbedding(EmbeddingService):
    def __init__(self, model_name: str = "text-embedding-3-small"):
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._model_name = model_name
        self._dimension = 1536  # text-embedding-3-small default

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = await self._client.embeddings.create(
            input=texts, model=self._model_name
        )
        return [item.embedding for item in response.data]

    async def embed_query(self, query: str) -> list[float]:
        results = await self.embed_texts([query])
        return results[0]


def create_embedding_service() -> EmbeddingService:
    if settings.embedding_provider == "openai":
        return OpenAIEmbedding(settings.embedding_model)
    return SentenceTransformerEmbedding(settings.embedding_model)
