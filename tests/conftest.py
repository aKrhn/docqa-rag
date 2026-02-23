import pytest


@pytest.fixture(autouse=True)
def _reset_documents():
    """Reset in-memory document store between tests."""
    from src.services.document_service import _documents
    _documents.clear()
    yield
    _documents.clear()
