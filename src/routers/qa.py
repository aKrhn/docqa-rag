from fastapi import APIRouter

from src.config import settings
from src.dependencies import (
    get_embedding_service,
    get_qdrant_client,
    get_vector_store,
    get_llm_service,
    get_qa_service,
)
from src.models.schemas import AskRequest, AskResponse, SearchRequest, SearchResponse

router = APIRouter(prefix="/qa")


@router.post("/ask", response_model=AskResponse)
async def ask_question(req: AskRequest):
    embedding = get_embedding_service()
    client = await get_qdrant_client()
    vs = get_vector_store(client, embedding)
    llm = get_llm_service()
    qa = get_qa_service(embedding, vs, llm)
    result = await qa.ask(req.question, req.document_id, req.conversation_id, req.top_k)
    return result


@router.post("/search", response_model=SearchResponse)
async def semantic_search(req: SearchRequest):
    embedding = get_embedding_service()
    client = await get_qdrant_client()
    vs = get_vector_store(client, embedding)
    qa = get_qa_service(embedding, vs, get_llm_service())
    results = await qa.search(req.query, req.document_id, req.top_k)
    return {"results": results}
