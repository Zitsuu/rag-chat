"""
FastAPI service for the RAG chat system.

Endpoints:
  GET  /health            — liveness + Qdrant reachability check
  POST /query             — hybrid retrieval + LLM answer
  GET  /collections       — Qdrant collection stats
  POST /feedback          — submit thumbs up/down on an answer
  GET  /feedback/stats    — aggregated feedback metrics

Run with:
  uvicorn api.main:app --reload --port 8000
"""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.feedback import get_stats, init_db, insert_feedback
from api.models import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    Source,
)
from src.config import settings
from src.retriever import build_query_engine
from src.vector_store import get_qdrant_client


# ── Startup / shutdown ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    client = get_qdrant_client()
    app.state.qdrant = client
    app.state.engine = build_query_engine(client)
    print("[api] Query engine ready.")
    yield


app = FastAPI(
    title="RAG Chat API",
    description="Hybrid retrieval (vector + BM25 + reranking) over Wikipedia Movie Plots",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    try:
        cols = app.state.qdrant.get_collections().collections
        col_names = [c.name for c in cols]
        reachable = True
        count = 0
        if settings.qdrant_collection in col_names:
            count = app.state.qdrant.count(settings.qdrant_collection).count
    except Exception:
        reachable = False
        count = 0

    return HealthResponse(
        status="ok" if reachable else "degraded",
        qdrant_reachable=reachable,
        vectors_indexed=count,
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not settings.openai_api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY not configured. Add it to your .env file.",
        )

    t0 = time.perf_counter()

    try:
        response = app.state.engine.query(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = (time.perf_counter() - t0) * 1000

    sources: list[Source] = []
    seen_ids: set[str] = set()
    for node_with_score in response.source_nodes:
        node = node_with_score.node
        if node.node_id in seen_ids:
            continue
        seen_ids.add(node.node_id)
        meta = node.metadata or {}
        sources.append(
            Source(
                title=meta.get("title", "Unknown"),
                year=meta.get("year", ""),
                genre=meta.get("genre", ""),
                director=meta.get("director", ""),
                excerpt=node.text[:400],
                score=round(node_with_score.score or 0.0, 4),
            )
        )

    return QueryResponse(
        answer=str(response),
        sources=sources,
        latency_ms=round(latency_ms, 1),
    )


@app.get("/collections")
def collections():
    cols = app.state.qdrant.get_collections().collections
    result = {}
    for c in cols:
        result[c.name] = app.state.qdrant.count(c.name).count
    return {"collections": result}


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(req: FeedbackRequest):
    fid = insert_feedback(req.question, req.answer, req.rating, req.comment)
    return FeedbackResponse(id=fid, message="Feedback recorded. Thank you!")


@app.get("/feedback/stats")
def feedback_stats():
    return get_stats()
