import os
import tempfile

from fastapi import APIRouter, UploadFile, File, HTTPException

from src.config import settings
from src.dependencies import (
    get_embedding_service,
    get_qdrant_client,
    get_vector_store,
    get_document_service,
)
from src.models.schemas import DocumentUploadResponse

router = APIRouter(prefix="/documents")


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    # Validate extension
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in settings.allowed_extensions:
        raise HTTPException(400, f"Unsupported format: {ext}. Allowed: {settings.allowed_extensions}")

    # Validate size
    contents = await file.read()
    if len(contents) > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large. Max: {settings.max_file_size_mb}MB")

    # Write to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        embedding = get_embedding_service()
        client = await get_qdrant_client()
        vs = get_vector_store(client, embedding)
        await vs.ensure_collection()
        doc_service = get_document_service(embedding, vs)
        result = await doc_service.upload(tmp_path, file.filename or "unknown")
        return result
    finally:
        os.unlink(tmp_path)


@router.get("")
async def list_documents():
    embedding = get_embedding_service()
    client = await get_qdrant_client()
    vs = get_vector_store(client, embedding)
    doc_service = get_document_service(embedding, vs)
    return {"data": doc_service.list_documents()}


@router.delete("/{document_id}")
async def delete_document(document_id: str):
    embedding = get_embedding_service()
    client = await get_qdrant_client()
    vs = get_vector_store(client, embedding)
    doc_service = get_document_service(embedding, vs)
    deleted = await doc_service.delete(document_id)
    if not deleted:
        raise HTTPException(404, "Document not found")
    return {"message": "Document deleted"}
