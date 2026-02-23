from fastapi import APIRouter

from src.config import settings

router = APIRouter()


@router.get("/health")
async def health():
    return {
        "status": "ok",
        "embedding_model": settings.embedding_model,
        "embedding_provider": settings.embedding_provider,
        "qdrant_host": settings.qdrant_host,
    }
