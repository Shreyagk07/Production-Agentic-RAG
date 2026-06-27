# Production Agentic RAG

A reliable, **agentic** document-Q&A system that gives accurate, grounded, **cited**
answers — and honestly says *"I can't answer that confidently from these documents"*
instead of hallucinating when the documents don't support an answer. Built entirely
in **Python** with **free** tools (no paid APIs).

> **Status:** ✅ Complete (Phases 0–11). Pure-Python backend + frontend, agentic
> corrective RAG, semantic caching, RAGAS evaluation in CI, Langfuse tracing,
> Docker, and deployment.

<!-- Replace USER/REPO to show the live CI status of the eval suite: -->
<!-- ![Eval](https://github.com/USER/REPO/actions/workflows/eval.yml/badge.svg) -->

---

## Why this is more than "embed-and-retrieve" RAG

| Feature | What it does |
| --- | --- |
| **Agentic query planning** | Decomposes complex, multi-part questions into sub-queries, retrieves per sub-query, then synthesizes one answer. |
| **Hybrid retrieval + re-ranking** | Dense vector search **+** BM25 keyword search, fused with Reciprocal Rank Fusion, then re-ranked by a cross-encoder. |
| **Corrective RAG loop** | Grades retrieved context; if it's too weak, reformulates the query and retries (bounded) before answering. |
| **Grounding score + honest abstention** | Scores how well the answer is supported by sources; abstains below a threshold instead of guessing. |
| **Inline citations** | Every answer shows the exact source chunks (document + page) it used. |
| **Semantic caching** | Caches answers by question-embedding similarity — paraphrased repeats return instantly at $0 LLM cost. |
| **Live evaluation dashboard** | RAGAS metrics (faithfulness, answer relevancy, context precision/recall) shown as charts and run in CI. |
| **Per-query transparency** | Shows token usage and latency for every answer. |
| **Conversation memory** | Follow-up questions resolve context from earlier turns. |

---

## Architecture

```mermaid
flowchart TB
  U([User]) --> FE[Streamlit UI]
  FE -->|/ingest, /query/stream SSE| API[FastAPI backend]

  subgraph ING [Ingestion]
    direction LR
    LD[Loaders<br/>PDF / TXT / URL] --> CK[Chunk<br/>+ metadata] --> EMB[(BGE embeddings<br/>local)] --> VS[(FAISS)]
  end
  API --> ING

  subgraph AG [LangGraph agent]
    direction TB
    P[Plan sub-queries] --> R[Hybrid retrieve]
    R --> GD{Context<br/>sufficient?}
    GD -- no, retries left --> RF[Reformulate] --> R
    GD -- yes / out of tries --> S[Synthesize answer]
    S --> GR{Well<br/>grounded?}
    GR -- no --> AB[Abstain honestly]
    GR -- yes --> AN[Answer + citations]
  end
  API --> AG

  R --> VS
  R --> BM[(BM25 index)]
  R --> RR[Cross-encoder<br/>re-ranker]
  S --> LLM[(Groq / Gemini)]

  API <-->|paraphrase hit = $0| SC[(Semantic cache)]
  AG -.traces.-> LF[(Langfuse)]
  EVAL[RAGAS eval harness<br/>CI on push] -.scores.-> API
```

### Request flow (a single question)
1. **Conversation memory** rewrites a follow-up into a standalone question.
2. **Semantic cache** check — a paraphrased repeat returns instantly ($0).
3. **Plan** — the agent decomposes the question into sub-queries.
4. **Retrieve (hybrid)** — dense + BM25 per sub-query → RRF fusion → cross-encoder re-rank → merge/dedupe.
5. **Grade** — is the context good enough? If not, **reformulate & retry** (bounded).
6. **Synthesize** — one grounded, cited answer over the merged evidence.
7. **Ground-check** — score support; **abstain** if below threshold.
8. Stream steps + answer over SSE; cache the result; trace everything to Langfuse.

---

## Tech stack (all free, Python core)

- **Backend:** FastAPI + Python 3.11+
- **Frontend:** Streamlit (themed, multipage)
- **Agent / orchestration:** LangGraph + LangChain
- **Embeddings:** `sentence-transformers` (BGE-small) — local, no API key
- **Re-ranker:** HuggingFace cross-encoder (`ms-marco-MiniLM-L-6-v2`) — local
- **Vector store:** FAISS (embedded, local) — swappable to Chroma/pgvector/Qdrant via `core/vectorstore.py`
- **Keyword search:** BM25 (`rank_bm25`)
- **LLM:** Groq free tier (default) → Google Gemini free tier (fallback)
- **Semantic cache:** embedding-cosine cache (local JSON) — swappable to Redis via `core/semantic_cache.py`
- **Evaluation:** RAGAS
- **Observability:** Langfuse (free cloud tier)
- **Deploy:** backend on Hugging Face Spaces / Render, frontend on Streamlit Cloud, CI via GitHub Actions

> **Swap seams** are isolated on purpose: `core/vectorstore.py` (vector DB),
> `core/llm.py` (LLM provider), `core/semantic_cache.py` (cache), and
> `core/keyword_index.py` (keyword search) are the only files to change to move to
> production infra.

---

## Repository layout

```
.
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app, lifespan warmup, routers
│   │   ├── config.py               # typed settings (pydantic-settings)
│   │   ├── schemas.py              # API request/response models
│   │   ├── core/                   # SWAP SEAMS: embeddings, vectorstore, llm,
│   │   │                           #   reranker, keyword_index, semantic_cache,
│   │   │                           #   observability
│   │   ├── services/               # ingestion, retrieval, generation, rag,
│   │   │                           #   streaming, answer_cache
│   │   ├── agent/                  # LangGraph: state, planner, graph,
│   │   │                           #   corrective, contextualize
│   │   └── api/                    # ingestion, query, eval routers
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py                      # Chat page
│   ├── pages/1_Evaluation_Dashboard.py
│   ├── lib/api.py                  # backend HTTP/SSE client
│   ├── .streamlit/config.toml      # custom theme
│   ├── requirements.txt
│   └── Dockerfile
├── eval/
│   ├── eval_set.json               # fixed Q/ground-truth set
│   ├── run_eval.py                 # RAGAS harness -> results/metrics.json
│   └── requirements.txt
├── samples/agentic_rag_overview.md # demo document
├── .github/workflows/eval.yml      # CI: run RAGAS on push
├── docker-compose.yml              # local full stack
├── render.yaml                     # backend deploy blueprint
└── .env.example
```

---

## Quickstart (local)

### 1. Backend

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt

cp .env.example .env        # add GROQ_API_KEY (or GOOGLE_API_KEY)
uvicorn app.main:app --reload --app-dir backend
```

Open <http://127.0.0.1:8000/docs>. (First start downloads ~210 MB of models, then caches them.)

### 2. Frontend (second terminal)

```bash
pip install -r frontend/requirements.txt
streamlit run frontend/app.py
```

Open <http://localhost:8501>, upload a document in the sidebar, and chat.

### 3. Evaluation

```bash
pip install -r eval/requirements.txt
python eval/run_eval.py            # writes eval/results/metrics.json
```

### Or: one-command full stack with Docker

```bash
cp .env.example .env               # add your key(s)
docker compose up --build
# backend → http://localhost:8000 , frontend → http://localhost:8501
```

---

## API keys (all free)

| Service | Used for | Get a key |
| --- | --- | --- |
| **Groq** (default LLM) | answer generation, grading, planning | <https://console.groq.com/keys> |
| **Google Gemini** (fallback LLM) | same, if no Groq key | <https://aistudio.google.com/app/apikey> |
| **Langfuse** (optional) | tracing dashboard | <https://cloud.langfuse.com> |

You only need **one** LLM key. Langfuse is optional (tracing disables itself if unset).

---

## Deployment (free tiers)

### Backend → Hugging Face Docker Space (recommended; 16 GB RAM free)
1. Create a new **Space** → SDK: **Docker** → blank.
2. Push this repo to the Space (or connect the GitHub repo).
3. In the Space **README front matter**, set the app port:
   ```yaml
   ---
   title: Agentic RAG Backend
   sdk: docker
   app_port: 8000
   ---
   ```
4. **Settings → Variables and secrets:** add `GROQ_API_KEY`, optionally
   `GOOGLE_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and
   `SEED_SAMPLE_ON_STARTUP=true` (so the demo answers out of the box).
5. The Space builds `backend/Dockerfile`; your API is at `https://<user>-<space>.hf.space`.

### Backend → Render (alternative)
Use `render.yaml` (New → Blueprint). **Heads-up:** the free 512 MB instance will
likely OOM under PyTorch + models — fine for a test, upgrade for stability.

### Frontend → Streamlit Community Cloud
1. <https://share.streamlit.io> → **New app** → pick this repo.
2. **Main file path:** `frontend/app.py` (it uses `frontend/requirements.txt`).
3. **Advanced → Secrets / env:** set `BACKEND_URL` to your deployed backend URL.
4. Deploy → your public app URL.

> The vector index is **ephemeral** on free tiers (resets on restart). With
> `SEED_SAMPLE_ON_STARTUP=true` the sample doc is re-ingested automatically;
> users can also upload their own via the sidebar (persists until the next restart).
> For durable storage, attach a volume/persistent disk (paid) or point
> `core/vectorstore.py` at a hosted Qdrant/pgvector.

---

## Results (RAGAS)

Generated by `python eval/run_eval.py` over the fixed eval set in `eval/eval_set.json`.
**Replace the numbers below with your latest run** (`eval/results/metrics.json`):

| Metric | Score (0–1) | What it measures |
| --- | --- | --- |
| Faithfulness | _e.g. 0.95_ | Answer is supported by retrieved context (anti-hallucination) |
| Answer relevancy | _e.g. 0.89_ | Answer actually addresses the question |
| Context precision | _e.g. 0.92_ | Retrieved context is on-point (low noise) |
| Context recall | _e.g. 0.85_ | All needed information was retrieved |

Runs automatically in CI on every push (`.github/workflows/eval.yml`); the
`ragas-metrics` artifact contains the JSON.

---

## Semantic caching impact

Paraphrased repeat questions are served from the embedding cache — no LLM call.
Measure on your machine by asking a question, then a paraphrase (the UI shows a
**⚡ Cache hit** badge). Representative figures:

| | Latency | LLM tokens | Cost |
| --- | --- | --- | --- |
| **Cache miss** (full agentic run) | _~1,500–4,000 ms_ | _~1k–3k_ | LLM-priced |
| **Cache hit** (paraphrase) | **_~5–20 ms_** | **0** | **$0** |

On repeat-heavy traffic this is a large latency and cost reduction with zero
quality loss (the cache self-invalidates whenever documents change).

---

## One hard problem I solved

**Streaming vs. honest abstention were in direct conflict.** The headline
reliability feature is that the system *abstains* rather than hallucinate — but
you can only decide to abstain *after* you've generated the full answer and scored
its grounding. Naive token-streaming would stream a confident answer and then have
to retract it, which would completely undermine the feature (and the user's trust).

**Solution:** I split the stream into two layers. The genuinely slow part — the
agent's reasoning (planning, each retrieval attempt, grading, reformulation,
grounding) — is streamed live via `langgraph.astream(stream_mode="updates")`, so
the user sees real progress immediately. Only *after* the grounding/abstention
decision is final do I stream the **decided** answer token-by-token. The result
feels fully streamed, yet the system never emits an answer it would later retract.
The seam is clean enough that true token-level streaming for *non-abstaining*
answers could drop into the same generator later. See
`backend/app/services/streaming.py`.

---

## Build progress

- [x] **Phase 0** — Project setup (structure, venv, deps, health check)
- [x] **Phase 1** — Ingestion pipeline (PDF/text/URL → chunk → embed → FAISS)
- [x] **Phase 2** — Baseline retrieval + generation (`/query`, Groq/Gemini, citations)
- [x] **Phase 3** — Hybrid retrieval + re-ranking (dense + BM25 → RRF → cross-encoder)
- [x] **Phase 4** — Agentic query planning (LangGraph: plan → retrieve → synthesize)
- [x] **Phase 5** — Corrective RAG loop + grounding score + honest abstention
- [x] **Phase 6** — Streaming (SSE) + structured citations
- [x] **Phase 7** — Semantic caching (paraphrase-aware, $0 repeat answers)
- [x] **Phase 8** — Evaluation harness (RAGAS, 4 metrics, JSON output, CI)
- [x] **Phase 9** — Observability (Langfuse traces: steps, tokens, latency, cost)
- [x] **Phase 10** — Streamlit UI/UX (chat, citations, badges, eval dashboard)
- [x] **Phase 11** — Dockerize, deploy, document

---

## License

MIT — see `LICENSE` (add one if you intend to open-source).
