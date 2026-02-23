from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "documents"

    # Embedding
    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # LLM
    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.1

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Search
    search_top_k: int = 5

    # App
    max_file_size_mb: int = 20
    allowed_extensions: list[str] = [".pdf", ".docx", ".txt"]

    model_config = {"env_file": ".env", "env_prefix": "DOCQA_"}


settings = Settings()
