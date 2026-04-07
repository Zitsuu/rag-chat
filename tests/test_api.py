"""
Tests for the FastAPI layer.
Uses httpx.AsyncClient with ASGITransport — no server process needed.
"""

import pytest
import httpx
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["qdrant_reachable"] is True
    assert body["vectors_indexed"] > 0


def test_collections(client):
    r = client.get("/collections")
    assert r.status_code == 200
    assert "collections" in r.json()


def test_query_no_key(client, monkeypatch):
    """Should return 503 when OpenAI key is missing."""
    import src.config as cfg
    monkeypatch.setattr(cfg.settings, "openai_api_key", "")
    r = client.post("/query", json={"question": "What is a sci-fi movie about space?"})
    assert r.status_code == 503


def test_query_short_input(client):
    """Request validation: question too short."""
    r = client.post("/query", json={"question": "hi"})
    assert r.status_code == 422
