import pytest
from llama_index.core.schema import NodeWithScore

from src.retriever import build_query_engine, retrieve
from src.vector_store import get_qdrant_client


@pytest.fixture(scope="module")
def engine():
    client = get_qdrant_client()
    return build_query_engine(client)


def test_retrieve_returns_results(engine):
    results = retrieve("science fiction film about space", engine)
    assert len(results) > 0, "Expected at least one result"


def test_retrieve_respects_top_k(engine):
    from src.config import settings
    results = retrieve("romantic comedy", engine)
    # hybrid fusion can return up to 2x top_k before rerank; after rerank = top_k_rerank
    assert len(results) <= settings.top_k_retrieval * 2


def test_result_has_text_and_metadata(engine):
    results = retrieve("detective mystery murder", engine)
    assert len(results) > 0
    top: NodeWithScore = results[0]
    assert len(top.node.text) > 20
    assert top.score is not None


def test_query_engine_answer(engine):
    """End-to-end: retrieval + LLM synthesis (uses OpenAI — skipped if no key)."""
    from src.config import settings
    if not settings.openai_api_key:
        pytest.skip("OPENAI_API_KEY not set")
    response = engine.query("What is the plot of a famous science fiction movie?")
    assert len(str(response)) > 20
