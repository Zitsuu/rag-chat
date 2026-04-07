"""
Stage 2 — Dataset download and ingestion into Qdrant.

Dataset: Wikipedia Movie Plots (Kaggle: jrobischon/wikipedia-movie-plots)
  - 35K movies with Wikipedia plot summaries
  - Chunked by CHUNK_SIZE/CHUNK_OVERLAP from config
  - Embedded with BAAI/bge-small-en-v1.5 (384-dim)
  - Stored in Qdrant collection

Usage:
    python -m src.ingest [--limit N]   # --limit for quick smoke tests
"""

import argparse
import os
import zipfile
from pathlib import Path

import pandas as pd
from llama_index.core import Document, Settings as LISettings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.config import settings
from src.vector_store import ensure_collection, get_qdrant_client

KAGGLE_DATASET = "jrobischon/wikipedia-movie-plots"
DATA_DIR = Path("data/documents")
RAW_CSV = DATA_DIR / "wiki_movie_plots_deduped.csv"


# ── 1. Download ───────────────────────────────────────────────────────────────

def download_dataset() -> None:
    if RAW_CSV.exists():
        print(f"[ingest] CSV already present: {RAW_CSV}")
        return

    print(f"[ingest] Downloading {KAGGLE_DATASET} …")
    # kaggle datasets download writes a zip to cwd
    os.system(
        f"kaggle datasets download -d {KAGGLE_DATASET} -p {DATA_DIR} --unzip"
    )
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"Download failed. Expected {RAW_CSV}.\n"
            "Make sure ~/.kaggle/kaggle.json has your real credentials."
        )
    print(f"[ingest] Downloaded → {RAW_CSV}")


# ── 2. Load & clean ───────────────────────────────────────────────────────────

def load_documents(limit: int | None = None) -> list[Document]:
    df = pd.read_csv(RAW_CSV, on_bad_lines="skip")
    if limit:
        df = df.head(limit)

    # Keep rows that have a non-trivial plot
    df = df.dropna(subset=["Plot"])
    df = df[df["Plot"].str.len() > 100]

    docs = []
    for _, row in df.iterrows():
        text = (
            f"Title: {row.get('Title', 'Unknown')}\n"
            f"Year: {row.get('Release Year', 'Unknown')}\n"
            f"Genre: {row.get('Genre', 'Unknown')}\n"
            f"Director: {row.get('Director', 'Unknown')}\n"
            f"Cast: {row.get('Cast', 'Unknown')}\n\n"
            f"{row['Plot']}"
        )
        docs.append(
            Document(
                text=text,
                metadata={
                    "title": str(row.get("Title", "")),
                    "year": str(row.get("Release Year", "")),
                    "genre": str(row.get("Genre", "")),
                    "director": str(row.get("Director", "")),
                },
            )
        )
    print(f"[ingest] Loaded {len(docs)} documents")
    return docs


# ── 3. Index into Qdrant ──────────────────────────────────────────────────────

def index_documents(docs: list[Document]) -> None:
    # Configure LlamaIndex globals
    LISettings.embed_model = HuggingFaceEmbedding(model_name=settings.embedding_model)
    LISettings.chunk_size = settings.chunk_size
    LISettings.chunk_overlap = settings.chunk_overlap

    client: QdrantClient = get_qdrant_client()
    ensure_collection(client, settings.qdrant_collection, vector_size=384)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection,
    )

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    splitter = SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    print("[ingest] Embedding and indexing — this may take a few minutes …")
    VectorStoreIndex.from_documents(
        docs,
        storage_context=storage_context,
        transformations=[splitter],
        show_progress=True,
    )
    print("[ingest] Done.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only ingest first N rows (useful for quick tests)",
    )
    args = parser.parse_args()

    download_dataset()
    docs = load_documents(limit=args.limit)
    index_documents(docs)


if __name__ == "__main__":
    main()
