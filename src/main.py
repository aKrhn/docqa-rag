import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.dependencies import get_qdrant_client, get_embedding_service, get_vector_store, close_qdrant_client
from src.routers import health, documents, qa

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting up...")
    embedding = get_embedding_service()
    logger.info(f"Embedding model loaded: {embedding.dimension}d")
    client = await get_qdrant_client()
    vs = get_vector_store(client, embedding)
    await vs.ensure_collection()
    logger.info("Qdrant collection ready")
    yield
    # Shutdown
    await close_qdrant_client()
    logger.info("Shut down complete")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Document Q&A (RAG Pipeline)",
        description="Upload documents and ask questions using Retrieval-Augmented Generation",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(qa.router)
    return app


app = create_app()
