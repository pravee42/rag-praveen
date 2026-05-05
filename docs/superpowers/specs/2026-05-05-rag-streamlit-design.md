# RAG Streamlit App — Design Spec
**Date:** 2026-05-05
**Project:** College RAG project (NVIDIA NIM + FAISS + Streamlit)

---

## Overview

A two-file Streamlit RAG application that lets users ingest documents (PDF, TXT, URLs) and chat with them using NVIDIA NIM's LLaMA 3 70B. Augmented with live DuckDuckGo web search on every query. API key entered at runtime in the sidebar.

---

## Architecture

### Files

| File | Responsibility |
|------|---------------|
| `backend.py` | `RAGBackend` class — all RAG logic (embeddings, FAISS, ingestion, retrieval, web search, LLM calls) |
| `app.py` | Streamlit UI — imports `RAGBackend`, manages session state, renders chat and sidebar |

Existing files (`rag_nemo_streamlit.py`, `server.py`, `static/`) are preserved as-is.

### `RAGBackend` (backend.py)

- `__init__()`: Initializes `SentenceTransformer('all-MiniLM-L6-v2')`, FAISS `IndexFlatL2(384)`, empty `chunks` list, and `DDGS` instance. NVIDIA client starts as `None`.
- `set_client(api_key)`: Initializes or replaces the `OpenAI` client pointed at `https://integrate.api.nvidia.com/v1`.
- `extract_text_from_pdf(file_path) -> str | None`
- `extract_text_from_txt(file_path) -> str | None`
- `extract_text_from_url(url) -> str | None`: Fetches and strips HTML via BeautifulSoup.
- `chunk_text(text, chunk_size=500, overlap=100) -> list[str]`
- `add_to_knowledge_base(text, source_name, source_type) -> int`: Embeds chunks, adds to FAISS, stores `{text, source, type}` dicts. Returns chunk count.
- `web_search(query, max_results=3) -> list[dict]`: Returns `{text, source, type="web_search", title}` dicts.
- `retrieve(query, top_k=6) -> list[dict]`: Top-k from FAISS + web search results combined.
- `query_llm(context_chunks, user_question) -> str`: Formats context with source labels, calls LLaMA 3 70B (`temperature=0.2`, `max_tokens=1024`).
- `reset()`: Clears `chunks`, reinitializes FAISS index.

---

## UI Layout (app.py)

### Sidebar
- **API Key** — `st.text_input(..., type="password")`, stored in `st.session_state.api_key`. On change, calls `backend.set_client(key)`. All ingestion/chat actions are disabled (show a warning) if no key is set.
- **Data Ingestion**:
  - URL text input + "Add URL" button
  - File uploader (PDF/TXT) + "Process File" button
  - "Reset Knowledge Base" button (calls `backend.reset()`, preserves chat history)
- **Knowledge Base Stats**: `st.metric` showing current chunk count.

### Main Area — Chat UI
- Full chat history rendered with `st.chat_message("user")` / `st.chat_message("assistant")` from `st.session_state.messages`.
- `st.chat_input("Ask a question...")` pinned at bottom.
- Each assistant message followed by a collapsible `st.expander("Sources")` listing source name + type badge for each unique source used.

---

## Data Flow

1. **Ingestion**: File/URL → text extraction → chunk (500 chars, 100 overlap) → embed (`all-MiniLM-L6-v2`) → FAISS + chunks list.
2. **Query**: User message → FAISS top-6 (if index non-empty) + DuckDuckGo top-3 → combined context → LLaMA 3 70B → answer appended to chat history with sources.
3. **Reset**: Clears FAISS index and chunks list. Chat history unchanged.
4. **API key update**: `set_client()` replaces the OpenAI client instance without restarting the app.

---

## Dependencies (requirements.txt — no changes needed)

```
sentence-transformers
faiss-cpu
requests
beautifulsoup4
pypdf
openai
numpy<2.0
watchdog
fastapi
uvicorn
python-multipart
duckduckgo-search
streamlit
```

`streamlit` should be added to `requirements.txt`.

---

## What Is NOT in Scope

- Persistent storage (knowledge base is in-memory, lost on restart) — acceptable for a college demo.
- Multi-user sessions — single shared backend instance via `st.cache_resource`.
- Streaming LLM responses — `stream=False` for simplicity.
- Docker / deployment — run locally with `streamlit run app.py`.
