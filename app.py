"""
Streamlit chat UI for the RAG Chat system.

Calls the FastAPI backend at FASTAPI_URL (default http://localhost:8000).

Run with:
  streamlit run app.py
"""

import httpx
import streamlit as st

FASTAPI_URL = "http://localhost:8000"

st.set_page_config(page_title="RAG Chat — Movie Plots", page_icon="🎬", layout="wide")

st.title("🎬 RAG Chat — Wikipedia Movie Plots")
st.caption(
    "Ask anything about movies. Powered by hybrid retrieval (vector + BM25 + reranking) over 35K Wikipedia plot summaries."
)

# ── Session state ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar: health check ─────────────────────────────────────────────────────

with st.sidebar:
    st.header("System Status")
    try:
        h = httpx.get(f"{FASTAPI_URL}/health", timeout=5).json()
        st.success(f"API: {h['status']}")
        st.metric("Vectors indexed", h["vectors_indexed"])
        st.metric("Qdrant", "✅ reachable" if h["qdrant_reachable"] else "❌ down")
    except Exception as e:
        st.error(f"API unreachable: {e}")
        st.info("Start the API with:\n```\nuvicorn api.main:app --reload\n```")

    st.divider()
    st.markdown("**Example questions**")
    examples = [
        "What are some sci-fi films about artificial intelligence?",
        "Tell me about a famous Hitchcock thriller",
        "What movies involve time travel?",
        "Recommend a classic romantic comedy",
        "What is the plot of a Charlie Chaplin film?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending_question = ex

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Chat history ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander(f"📚 Sources ({len(msg['sources'])}) — {msg['latency_ms']:.0f} ms"):
                for s in msg["sources"]:
                    st.markdown(
                        f"**{s['title']}** ({s['year']}) · {s['genre']} · dir. {s['director']}  \n"
                        f"*Score: {s['score']}*  \n> {s['excerpt']}..."
                    )
                    st.divider()

# ── Input ─────────────────────────────────────────────────────────────────────

# Handle example button click
question = st.session_state.pop("pending_question", None)
typed = st.chat_input("Ask about movies…")
question = typed or question

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating…"):
            try:
                resp = httpx.post(
                    f"{FASTAPI_URL}/query",
                    json={"question": question},
                    timeout=60,
                )
                if resp.status_code == 503:
                    answer = "⚠️ OpenAI API key not configured. Add `OPENAI_API_KEY` to your `.env` file."
                    sources, latency_ms = [], 0.0
                elif resp.status_code != 200:
                    answer = f"❌ API error {resp.status_code}: {resp.text}"
                    sources, latency_ms = [], 0.0
                else:
                    data = resp.json()
                    answer = data["answer"]
                    sources = data["sources"]
                    latency_ms = data["latency_ms"]
            except httpx.ConnectError:
                answer = "❌ Cannot reach the API. Make sure `uvicorn api.main:app --reload` is running."
                sources, latency_ms = [], 0.0

        st.markdown(answer)
        if sources:
            with st.expander(f"Sources ({len(sources)}) — {latency_ms:.0f} ms"):
                for s in sources:
                    st.markdown(
                        f"**{s['title']}** ({s['year']}) · {s['genre']} · dir. {s['director']}  \n"
                        f"*Score: {s['score']}*  \n> {s['excerpt']}..."
                    )
                    st.divider()

        # Feedback buttons
        if answer and not answer.startswith("❌") and not answer.startswith("⚠️"):
            col1, col2, _ = st.columns([1, 1, 8])
            if col1.button("👍", key=f"up_{len(st.session_state.messages)}"):
                httpx.post(f"{FASTAPI_URL}/feedback", json={
                    "question": question, "answer": answer, "rating": "positive"
                }, timeout=5)
                st.toast("Thanks for the feedback!", icon="✅")
            if col2.button("👎", key=f"down_{len(st.session_state.messages)}"):
                httpx.post(f"{FASTAPI_URL}/feedback", json={
                    "question": question, "answer": answer, "rating": "negative"
                }, timeout=5)
                st.toast("Thanks — we'll use this to improve.", icon="📝")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources, "latency_ms": latency_ms}
    )
