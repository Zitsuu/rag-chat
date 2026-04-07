# RAG Chat

A production-grade Retrieval Augmented Generation (RAG) system built as a portfolio project. It ingests documents, indexes them into Qdrant with BGE embeddings, and answers questions using OpenAI with hybrid retrieval and reranking.

## Setup

```bash
# 1. Create and activate venv
python -m venv venv
venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
copy .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 4. Start Qdrant
docker compose up -d

# 5. Run all tests
pytest tests/ -v

# 6. Start FastAPI (in one terminal)
uvicorn api.main:app --reload --port 8000

# 7. Start Streamlit UI (in another terminal)
streamlit run app.py

# 8. Run RAGAS evaluation (requires OPENAI_API_KEY)
python -m src.evaluate

# --- OR run the entire stack with Docker ---
docker compose up --build
# API  → http://localhost:8000
# UI   → http://localhost:8501
# Docs → http://localhost:8000/docs
```

## Status

| Stage | Description | Status |
|-------|-------------|--------|
| Stage 1 | Project scaffold + local Qdrant setup | Complete |
| Stage 2 | Dataset ingestion + hybrid retrieval pipeline | Complete |
| Stage 3a | FastAPI `/query` + `/health` + `/collections` endpoints | Complete |
| Stage 3b | Streamlit chat UI with source citations | Complete |
| Stage 3c | RAGAS evaluation (faithfulness, relevancy, precision, recall) | Complete |
| Stage 4 | Feedback endpoint (`POST /feedback`, `GET /feedback/stats`) + UI thumbs | Complete |
| Stage 5 | Full Docker stack (Qdrant + API + Streamlit + HF model cache volume) | Complete |
