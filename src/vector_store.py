from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from src.config import settings


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


def ensure_collection(
    client: QdrantClient,
    name: str,
    vector_size: int = 384,
) -> None:
    existing = {c.name for c in client.get_collections().collections}
    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
