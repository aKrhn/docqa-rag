import logging
from uuid import uuid4

from src.services.embedding import EmbeddingService
from src.services.vector_store import VectorStoreService
from src.services.llm import LLMService
from src.config import settings

logger = logging.getLogger(__name__)

# In-memory conversation history
_conversations: dict[str, list[dict]] = {}


class QAService:
    def __init__(
        self,
        embedding: EmbeddingService,
        vector_store: VectorStoreService,
        llm: LLMService,
    ):
        self._embedding = embedding
        self._vector_store = vector_store
        self._llm = llm

    async def ask(
        self,
        question: str,
        document_id: str | None = None,
        conversation_id: str | None = None,
        top_k: int | None = None,
    ) -> dict:
        k = top_k or settings.search_top_k
        conv_id = conversation_id or str(uuid4())

        # Embed question
        query_vector = await self._embedding.embed_query(question)

        # Retrieve relevant chunks
        chunks = await self._vector_store.search(query_vector, top_k=k, document_id=document_id)

        if not chunks:
            return {
                "answer": "I couldn't find any relevant information in the uploaded documents to answer your question.",
                "sources": [],
                "conversation_id": conv_id,
                "tokens_used": 0,
            }

        # Get conversation history
        history = _conversations.get(conv_id, [])

        # Generate answer
        llm_response = await self._llm.generate_answer(question, chunks, history)

        # Update conversation history
        if conv_id not in _conversations:
            _conversations[conv_id] = []
        _conversations[conv_id].append({"role": "user", "content": question})
        _conversations[conv_id].append({"role": "assistant", "content": llm_response.text})

        # Keep history bounded
        if len(_conversations[conv_id]) > 20:
            _conversations[conv_id] = _conversations[conv_id][-20:]

        return {
            "answer": llm_response.text,
            "sources": [
                {
                    "text": c["text"],
                    "score": c["score"],
                    "document_id": c["document_id"],
                    "chunk_index": c["chunk_index"],
                    "metadata": c.get("metadata", {}),
                }
                for c in chunks
            ],
            "conversation_id": conv_id,
            "tokens_used": llm_response.tokens_used,
        }

    async def search(
        self,
        query: str,
        document_id: str | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        k = top_k or settings.search_top_k
        query_vector = await self._embedding.embed_query(query)
        return await self._vector_store.search(query_vector, top_k=k, document_id=document_id)
