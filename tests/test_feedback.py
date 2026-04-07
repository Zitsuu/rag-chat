import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_submit_positive_feedback(client):
    r = client.post("/feedback", json={
        "question": "What is a sci-fi movie?",
        "answer": "A movie set in the future.",
        "rating": "positive",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["id"] >= 1
    assert "recorded" in body["message"]


def test_submit_negative_feedback_with_comment(client):
    r = client.post("/feedback", json={
        "question": "Tell me about horror films.",
        "answer": "Horror films are scary.",
        "rating": "negative",
        "comment": "Answer was too vague.",
    })
    assert r.status_code == 200
    assert r.json()["id"] >= 1


def test_invalid_rating(client):
    r = client.post("/feedback", json={
        "question": "Some question here.",
        "answer": "Some answer here.",
        "rating": "meh",
    })
    assert r.status_code == 422


def test_feedback_stats(client):
    r = client.get("/feedback/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] >= 2
    assert body["positive"] >= 1
    assert body["negative"] >= 1
    assert 0.0 <= body["positive_rate"] <= 1.0
    assert isinstance(body["recent"], list)
