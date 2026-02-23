from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from uuid import uuid4

from src.config import settings


class VectorStoreService:
    def __init__(self, client: AsyncQdrantClient, collection: str, dimension: int):
        self._client = client
        self._collection = collection
        self._dimension = dimension

    async def ensure_collection(self):
        collections = await self._client.get_collections()
        existing = [c.name for c in collections.collections]
        if self._collection not in existing:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=self._dimension, distance=Distance.COSINE
                ),
            )

    async def upsert_chunks(
        self,
        document_id: str,
        chunks: list[dict],
        vectors: list[list[float]],
    ):
        points = [
            PointStruct(
                id=str(uuid4()),
                vector=vector,
                payload={
                    "document_id": document_id,
                    "chunk_index": chunk["chunk_index"],
                    "text": chunk["text"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]

        await self._client.upsert(
            collection_name=self._collection, points=points
        )

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        document_id: str | None = None,
    ) -> list[dict]:
        query_filter = None
        if document_id:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id", match=MatchValue(value=document_id)
                    )
                ]
            )

        results = await self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
        )

        return [
            {
                "text": point.payload["text"],
                "score": point.score,
                "document_id": point.payload["document_id"],
                "chunk_index": point.payload["chunk_index"],
                "metadata": {
                    "start_char": point.payload.get("start_char"),
                    "end_char": point.payload.get("end_char"),
                },
            }
            for point in results.points
        ]

    async def delete_document(self, document_id: str):
        await self._client.delete(
            collection_name=self._collection,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="document_id", match=MatchValue(value=document_id)
                    )
                ]
            ),
        )

    async def get_collection_info(self) -> dict:
        try:
            info = await self._client.get_collection(self._collection)
            return {
                "points_count": info.points_count,
                "vectors_count": info.vectors_count,
                "status": info.status.value,
            }
        except Exception:
            return {"status": "not_found"}
