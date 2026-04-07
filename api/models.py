from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


class Source(BaseModel):
    title: str
    year: str
    genre: str
    director: str
    excerpt: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    qdrant_reachable: bool
    vectors_indexed: int


class FeedbackRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    answer: str = Field(..., min_length=1)
    rating: str = Field(..., pattern="^(positive|negative)$")
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    id: int
    message: str
