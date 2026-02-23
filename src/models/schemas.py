from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    status: str = "processed"


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    created_at: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    document_id: str | None = None
    conversation_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class SourceChunk(BaseModel):
    text: str
    score: float
    document_id: str
    chunk_index: int
    metadata: dict = {}


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    conversation_id: str
    tokens_used: int = 0


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    document_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class SearchResponse(BaseModel):
    results: list[SourceChunk]
