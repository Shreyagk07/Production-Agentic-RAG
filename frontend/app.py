"""Agentic RAG — Chat page (Streamlit).

A polished chat UI over the backend:
  * sidebar: backend health, document upload (file/URL), settings
  * chat: live agent-step status, token-streamed answer, citation cards,
    grounding/confidence badge, abstention notice, and per-query
    latency/tokens/cache indicators
  * conversation memory: prior turns are sent so follow-ups resolve in context

Run from the project root:
    streamlit run frontend/app.py
"""

from __future__ import annotations

from typing import Any

import requests
import streamlit as st

from lib.api import APIClient, default_backend_url

# --- Page config + theme polish ----------------------------------------------
st.set_page_config(page_title="Agentic RAG", page_icon="📚", layout="wide")

st.markdown(
    """
    <style>
      .badge-row { margin: 0.35rem 0 0.15rem 0; }
      .badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-right: 6px; margin-bottom: 4px;
        border: 1px solid transparent;
      }
      .badge-green { background:#e6f4ea; color:#137333; border-color:#cde9d6; }
      .badge-amber { background:#fef7e0; color:#a66b00; border-color:#fbe6b3; }
      .badge-red   { background:#fce8e6; color:#c5221f; border-color:#f6c9c6; }
      .badge-blue  { background:#e8f0fe; color:#1a56db; border-color:#cfe0fd; }
      .badge-gray  { background:#f1f3f4; color:#3c4043; border-color:#e0e3e6; }
      .source-loc  { font-weight:600; color:#1A1A2E; }
    </style>
    """,
    unsafe_allow_html=True,
)

MAX_HISTORY_TURNS = 6

# Human-friendly labels for the agent's live steps.
STEP_LABELS = {
    "planning": "🧭 Planning sub-queries…",
    "retrieving": "🔎 Retrieving…",
    "grading": "🧪 Grading retrieved context…",
    "reformulating": "♻️ Retrieval weak — reformulating & retrying…",
    "synthesizing": "✍️ Synthesizing grounded answer…",
    "grounding": "🛡️ Checking grounding…",
    "cache": "⚡ Cache hit — returning instantly…",
}


# --- Rendering helpers -------------------------------------------------------
def _badges_html(meta: dict[str, Any]) -> str:
    """Build the per-answer badge row (grounding, cache, latency, tokens)."""

    parts: list[str] = []

    if meta.get("cache_hit"):
        sim = meta.get("cache_similarity")
        sim_txt = f" · {sim:.2f}" if isinstance(sim, (int, float)) else ""
        parts.append(f"<span class='badge badge-blue'>⚡ Cache hit{sim_txt}</span>")

    if meta.get("abstained"):
        parts.append("<span class='badge badge-red'>⚠️ Abstained · low confidence</span>")
    else:
        grounding = meta.get("grounding_score")
        if isinstance(grounding, (int, float)):
            if grounding >= 0.8:
                cls, label = "badge-green", "High"
            elif grounding >= 0.6:
                cls, label = "badge-amber", "Medium"
            else:
                cls, label = "badge-red", "Low"
            parts.append(
                f"<span class='badge {cls}'>🛡️ Grounding {grounding:.2f} · {label}</span>"
            )

    latency = meta.get("latency_ms")
    if isinstance(latency, (int, float)):
        parts.append(f"<span class='badge badge-gray'>⏱ {latency:.0f} ms</span>")

    total_tokens = (meta.get("usage") or {}).get("total_tokens")
    if total_tokens:
        parts.append(f"<span class='badge badge-gray'>🔢 {total_tokens} tokens</span>")
    elif meta.get("cache_hit"):
        parts.append("<span class='badge badge-gray'>🔢 0 tokens · $0</span>")

    return f"<div class='badge-row'>{''.join(parts)}</div>"


def _render_sources(sources: list[dict[str, Any]]) -> None:
    """Render citation cards inside an expander."""

    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            loc = src.get("source", "unknown")
            if src.get("page") is not None:
                loc += f" · p.{src['page']}"
            score = src.get("score")
            score_txt = f" · relevance {score * 100:.0f}%" if isinstance(score, (int, float)) else ""
            st.markdown(
                f"<span class='source-loc'>[{i}] {loc}</span>{score_txt}",
                unsafe_allow_html=True,
            )
            content = src.get("content", "")
            st.caption(content[:400] + ("…" if len(content) > 400 else ""))
            if i < len(sources):
                st.divider()


def _render_assistant(msg: dict[str, Any]) -> None:
    """Render a stored assistant message (answer + badges + sub-queries + sources)."""

    st.markdown(msg.get("content", ""))
    st.markdown(_badges_html(msg), unsafe_allow_html=True)
    sub_queries = msg.get("sub_queries") or []
    if len(sub_queries) > 1:
        with st.expander(f"🧭 Planned {len(sub_queries)} sub-queries"):
            for q in sub_queries:
                st.markdown(f"- {q}")
    _render_sources(msg.get("sources", []))


def _stream_and_render(client: APIClient, question: str, k: int, history: list[dict]) -> dict[str, Any]:
    """Stream a query, render it live, and return the stored message dict."""

    status_ph = st.empty()
    answer_ph = st.empty()
    answer = ""
    sources: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}

    try:
        for event in client.stream_query(question, k=k, history=history):
            etype = event.get("type")
            if etype == "status":
                step = event.get("step")
                label = STEP_LABELS.get(step, "…")
                if step == "retrieved":
                    label = f"🔎 Retrieved {event.get('chunks')} chunks (attempt {event.get('attempt')})"
                status_ph.caption(label)
            elif etype == "sources":
                sources = event.get("sources", [])
            elif etype == "token":
                answer += event.get("text", "")
                answer_ph.markdown(answer + " ▌")
            elif etype == "done":
                meta = event
            elif etype == "error":
                status_ph.empty()
                st.error(event.get("detail", "Unknown error"))
                return {"role": "assistant", "content": "⚠️ " + event.get("detail", "Error")}
    except requests.RequestException as exc:
        status_ph.empty()
        st.error(f"Could not reach the backend: {exc}")
        return {"role": "assistant", "content": "⚠️ Backend connection failed."}

    status_ph.empty()
    final_answer = meta.get("answer") or answer
    answer_ph.markdown(final_answer)

    msg: dict[str, Any] = {
        "role": "assistant",
        "content": final_answer,
        "sources": sources,
        "grounding_score": meta.get("grounding_score"),
        "abstained": meta.get("abstained", False),
        "latency_ms": meta.get("latency_ms"),
        "usage": meta.get("usage"),
        "cache_hit": meta.get("cache_hit", False),
        "cache_similarity": meta.get("cache_similarity"),
        "sub_queries": meta.get("sub_queries"),
    }
    # Render the rest (badges, sub-queries, sources) below the streamed answer.
    st.markdown(_badges_html(msg), unsafe_allow_html=True)
    if msg.get("sub_queries") and len(msg["sub_queries"]) > 1:
        with st.expander(f"🧭 Planned {len(msg['sub_queries'])} sub-queries"):
            for q in msg["sub_queries"]:
                st.markdown(f"- {q}")
    _render_sources(sources)
    return msg


# --- Session state -----------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar -----------------------------------------------------------------
with st.sidebar:
    st.title("📚 Agentic RAG")
    st.caption("Reliable, cited, honest document Q&A.")

    backend_url = st.text_input("Backend URL", value=default_backend_url())
    client = APIClient(backend_url)

    # Health indicator
    try:
        health = client.health()
        st.success(f"● Online · {health.get('app_name', 'backend')}")
    except Exception:  # noqa: BLE001
        st.error("● Backend offline — start it with uvicorn.")

    st.divider()
    st.subheader("Add documents")
    uploaded = st.file_uploader("PDF / TXT / MD", type=["pdf", "txt", "md", "markdown"])
    if st.button("Ingest file", use_container_width=True, disabled=uploaded is None):
        try:
            with st.spinner("Ingesting…"):
                res = client.ingest_file(uploaded.name, uploaded.getvalue(), uploaded.type)
            st.success(f"✅ {res['source']} → {res['chunks_indexed']} chunks")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Ingest failed: {exc}")

    url = st.text_input("…or a web URL", placeholder="https://…")
    if st.button("Ingest URL", use_container_width=True, disabled=not url):
        try:
            with st.spinner("Ingesting…"):
                res = client.ingest_url(url)
            st.success(f"✅ {res['source']} → {res['chunks_indexed']} chunks")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Ingest failed: {exc}")

    st.divider()
    st.subheader("Settings")
    k = st.slider("Chunks per sub-query (k)", min_value=1, max_value=10, value=4)
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Tip: ingesting new documents clears the answer cache.")

# --- Main chat area ----------------------------------------------------------
st.title("Ask your documents")
st.caption(
    "Answers are grounded in your uploaded documents, with citations and an honest "
    "“I don’t know” when the documents don’t support an answer."
)

# Render prior conversation.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            _render_assistant(message)

# Handle new input.
if prompt := st.chat_input("Ask about your documents…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build conversation history (prior turns only) for follow-up resolution.
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ][-MAX_HISTORY_TURNS:]

    with st.chat_message("assistant"):
        assistant_msg = _stream_and_render(client, prompt, k=k, history=history)
    st.session_state.messages.append(assistant_msg)
