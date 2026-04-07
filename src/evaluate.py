"""
Stage 3c — RAGAS evaluation of the RAG pipeline.

Metrics measured:
  - faithfulness        : are claims in the answer supported by context?
  - answer_relevancy    : does the answer address the question?
  - context_precision   : are retrieved chunks relevant?
  - context_recall      : does context cover the ground truth?

Usage:
  python -m src.evaluate [--output data/eval/results.json]

Requires OPENAI_API_KEY in .env (RAGAS uses an LLM as judge).
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from langchain_openai import OpenAIEmbeddings as LCOpenAIEmbeddings
from openai import OpenAI as OpenAIClient
from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.llms import llm_factory
from ragas.metrics._answer_relevance import answer_relevancy
from ragas.metrics._context_precision import context_precision
from ragas.metrics._context_recall import context_recall
from ragas.metrics._faithfulness import faithfulness

from src.config import settings
from src.retriever import build_query_engine
from src.vector_store import get_qdrant_client

# ── Eval set ──────────────────────────────────────────────────────────────────
# Handcrafted questions + ground-truth answers derived from movies in the dataset
# (first 500 rows, 1900s–1910s era films that are in our ingested subset).

EVAL_SET = [
    {
        "question": "What is the plot of a film featuring a poor man who falls in love?",
        "ground_truth": "A poor man falls in love, faces obstacles related to class differences, and the story resolves around their relationship.",
    },
    {
        "question": "Describe a silent film involving mistaken identity or disguise.",
        "ground_truth": "A character disguises themselves or is mistaken for someone else, leading to comic or dramatic situations that are eventually resolved.",
    },
    {
        "question": "What happens in a story about a villain who kidnaps someone?",
        "ground_truth": "A villain kidnaps a character, usually a woman, and the hero must rescue them, often through a chase or confrontation.",
    },
    {
        "question": "Tell me about a movie involving a treasure hunt or hidden gold.",
        "ground_truth": "Characters search for hidden treasure or gold, facing rivals or dangers along the way before finding or losing the treasure.",
    },
    {
        "question": "What is the story of a film about a man returning home after a long absence?",
        "ground_truth": "A man returns home after years away to find things changed — family conflicts, lost love, or altered circumstances form the central drama.",
    },
]


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(eval_set: list[dict], engine) -> list[dict]:
    """Run each question through the query engine, collect answers and contexts."""
    rows = []
    for item in eval_set:
        q = item["question"]
        print(f"  -> {q[:70]}")
        response = engine.query(q)
        contexts = [n.node.text for n in response.source_nodes]
        rows.append(
            {
                "question": q,
                "answer": str(response),
                "contexts": contexts,
                "ground_truth": item["ground_truth"],
            }
        )
    return rows


def run_ragas(rows: list[dict]) -> dict:
    """Score with RAGAS. Returns metric name -> float."""
    openai_client = OpenAIClient(api_key=settings.openai_api_key)
    llm = llm_factory("gpt-4o-mini", client=openai_client)
    embeddings = LCOpenAIEmbeddings(api_key=settings.openai_api_key)

    # Configure old-style singleton metrics with our LLM/embeddings
    faithfulness.llm = llm          # type: ignore[attr-defined]
    answer_relevancy.llm = llm      # type: ignore[attr-defined]
    answer_relevancy.embeddings = embeddings  # type: ignore[attr-defined]
    context_precision.llm = llm     # type: ignore[attr-defined]
    context_recall.llm = llm        # type: ignore[attr-defined]

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"],
            reference=r["ground_truth"],
        )
        for r in rows
    ]
    ds = EvaluationDataset(samples=samples)
    result = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    # EvaluationResult stores scores in its dataframe
    df = result.to_pandas()
    metric_cols = [c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")]
    return {col: round(float(df[col].mean()), 4) for col in metric_cols if df[col].dtype.kind in "fi"}


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="data/eval/results.json",
        help="Path to save evaluation results JSON",
    )
    args = parser.parse_args()

    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is required for RAGAS evaluation (LLM-as-judge).")

    print("[eval] Building query engine…")
    client = get_qdrant_client()
    engine = build_query_engine(client)

    print(f"[eval] Running {len(EVAL_SET)} questions through pipeline…")
    rows = run_pipeline(EVAL_SET, engine)

    print("[eval] Scoring with RAGAS…")
    scores = run_ragas(rows)

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": settings.openai_model,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "top_k_retrieval": settings.top_k_retrieval,
        "top_k_rerank": settings.top_k_rerank,
        "num_questions": len(EVAL_SET),
        "scores": scores,
        "detail": rows,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))

    print("\n[eval] Results:")
    for metric, score in scores.items():
        bar = "#" * int(score * 20)
        print(f"  {metric:<25} {score:.4f}  {bar}")
    print(f"\n[eval] Saved -> {out_path}")


if __name__ == "__main__":
    main()
