"""
Stage 2 — Hybrid retrieval pipeline.

Pipeline:
  1. Dense retrieval    — Qdrant vector search (bge-small-en-v1.5, cosine)
  2. Sparse retrieval   — BM25 over all stored nodes (rank-bm25)
  3. Fusion             — Reciprocal Rank Fusion via QueryFusionRetriever
  4. Reranking          — Cross-encoder (bge-reranker-base)

Public API:
  build_query_engine() -> RetrieverQueryEngine
  retrieve(query, engine) -> list[NodeWithScore]
"""

import json

from llama_index.core import Settings as LISettings, StorageContext, VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.config import settings
from src.vector_store import get_qdrant_client


# ── LlamaIndex globals ────────────────────────────────────────────────────────

def _configure_llamaindex() -> None:
    LISettings.embed_model = HuggingFaceEmbedding(model_name=settings.embedding_model)
    LISettings.llm = OpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
    )


# ── Node loading from Qdrant (for BM25) ──────────────────────────────────────

def _load_all_nodes(client: QdrantClient) -> list[TextNode]:
    """Scroll every stored point and reconstruct LlamaIndex TextNodes for BM25."""
    nodes: list[TextNode] = []
    offset = None

    while True:
        batch, next_offset = client.scroll(
            collection_name=settings.qdrant_collection,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for pt in batch:
            raw = pt.payload.get("_node_content")
            if raw is None:
                continue
            data = json.loads(raw) if isinstance(raw, str) else raw
            node = TextNode(
                text=data.get("text", ""),
                id_=str(pt.id),
                metadata={
                    k: v
                    for k, v in pt.payload.items()
                    if not k.startswith("_") and k not in ("doc_id", "ref_doc_id", "document_id")
                },
            )
            nodes.append(node)

        if next_offset is None:
            break
        offset = next_offset

    return nodes


# ── Retriever construction ────────────────────────────────────────────────────

def _build_vector_retriever(client: QdrantClient):
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
    )
    return index.as_retriever(similarity_top_k=settings.top_k_retrieval)


def _build_bm25_retriever(nodes: list[TextNode]):
    return BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=settings.top_k_retrieval,
    )


def _build_reranker():
    return SentenceTransformerRerank(
        model=settings.reranker_model,
        top_n=settings.top_k_rerank,
    )


# ── Public API ────────────────────────────────────────────────────────────────

def build_query_engine(client: QdrantClient | None = None) -> RetrieverQueryEngine:
    """
    Build and return a hybrid RAG query engine.

    Args:
        client: Optional QdrantClient. Created from settings if not provided.

    Returns:
        RetrieverQueryEngine ready to call .query(question)
    """
    _configure_llamaindex()
    client = client or get_qdrant_client()

    nodes = _load_all_nodes(client)
    print(f"[retriever] Loaded {len(nodes)} nodes for BM25 index")

    vector_retriever = _build_vector_retriever(client)
    bm25_retriever = _build_bm25_retriever(nodes)

    hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=settings.top_k_retrieval,
        num_queries=1,          # no query expansion — keeps latency low
        mode="reciprocal_rerank",
        use_async=False,
    )

    reranker = _build_reranker()

    synthesizer = get_response_synthesizer(response_mode="compact")

    return RetrieverQueryEngine(
        retriever=hybrid_retriever,
        node_postprocessors=[reranker],
        response_synthesizer=synthesizer,
    )


def retrieve(query: str, engine: RetrieverQueryEngine) -> list[NodeWithScore]:
    """Return reranked nodes for a query without generating an LLM answer."""
    return engine.retriever.retrieve(query)
