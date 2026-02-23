import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient

from src.services.vector_store import VectorStoreService


@pytest_asyncio.fixture
async def qdrant_client():
    client = AsyncQdrantClient(":memory:")
    yield client
    await client.close()


@pytest_asyncio.fixture
async def vector_store(qdrant_client):
    vs = VectorStoreService(qdrant_client, "test_collection", 4)
    await vs.ensure_collection()
    return vs


@pytest.mark.asyncio
async def test_ensure_collection(qdrant_client):
    vs = VectorStoreService(qdrant_client, "new_collection", 4)
    await vs.ensure_collection()
    info = await vs.get_collection_info()
    assert info["status"] == "green"


@pytest.mark.asyncio
async def test_upsert_and_search(vector_store):
    chunks = [
        {"text": "Hello world", "chunk_index": 0, "start_char": 0, "end_char": 11},
        {"text": "Goodbye world", "chunk_index": 1, "start_char": 12, "end_char": 25},
    ]
    vectors = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]

    await vector_store.upsert_chunks("doc-1", chunks, vectors)

    results = await vector_store.search([1.0, 0.0, 0.0, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0]["text"] == "Hello world"
    assert results[0]["score"] > results[1]["score"]


@pytest.mark.asyncio
async def test_search_with_filter(vector_store):
    await vector_store.upsert_chunks(
        "doc-1",
        [{"text": "Doc 1 text", "chunk_index": 0, "start_char": 0, "end_char": 10}],
        [[1.0, 0.0, 0.0, 0.0]],
    )
    await vector_store.upsert_chunks(
        "doc-2",
        [{"text": "Doc 2 text", "chunk_index": 0, "start_char": 0, "end_char": 10}],
        [[0.0, 1.0, 0.0, 0.0]],
    )

    results = await vector_store.search([1.0, 0.0, 0.0, 0.0], top_k=5, document_id="doc-1")
    assert len(results) == 1
    assert results[0]["document_id"] == "doc-1"


@pytest.mark.asyncio
async def test_delete_document(vector_store):
    await vector_store.upsert_chunks(
        "doc-to-delete",
        [{"text": "Delete me", "chunk_index": 0, "start_char": 0, "end_char": 9}],
        [[1.0, 0.0, 0.0, 0.0]],
    )

    await vector_store.delete_document("doc-to-delete")

    results = await vector_store.search([1.0, 0.0, 0.0, 0.0], top_k=5, document_id="doc-to-delete")
    assert len(results) == 0
