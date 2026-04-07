import pytest
from src.vector_store import get_qdrant_client, ensure_collection
from src.config import settings

COLLECTION = settings.qdrant_collection


def test_qdrant_reachable_and_collection_exists():
    client = get_qdrant_client()
    ensure_collection(client, COLLECTION)
    collections = [c.name for c in client.get_collections().collections]
    assert COLLECTION in collections, f"Expected '{COLLECTION}' in {collections}"
