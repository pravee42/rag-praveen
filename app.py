import streamlit as st
import tempfile
import os
from backend import RAGBackend

st.set_page_config(page_title="RAG Chat", page_icon="🤖", layout="wide")


@st.cache_resource
def get_backend():
    return RAGBackend()


backend = get_backend()

# --- Session state init ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "api_key" not in st.session_state:
    st.session_state.api_key = ""

# --- Sidebar ---
with st.sidebar:
    st.title("⚙️ Settings")

    api_key = st.text_input("NVIDIA API Key", type="password", value=st.session_state.api_key)
    if api_key != st.session_state.api_key:
        st.session_state.api_key = api_key
        backend.set_client(api_key)

    has_key = bool(st.session_state.api_key)

    st.divider()
    st.subheader("📥 Data Ingestion")

    url_input = st.text_input("Website URL", placeholder="https://example.com", disabled=not has_key)
    if st.button("Add URL", disabled=not has_key or not url_input):
        with st.spinner(f"Fetching {url_input}..."):
            text = backend.extract_text_from_url(url_input)
            if text:
                count = backend.add_to_knowledge_base(text, url_input, "url")
                st.success(f"Added {count} chunks.")
            else:
                st.error("Could not fetch URL.")

    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], disabled=not has_key)
    if uploaded_file and st.button("Process File", disabled=not has_key):
        suffix = os.path.splitext(uploaded_file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        with st.spinner("Processing..."):
            text = (
                backend.extract_text_from_pdf(tmp_path)
                if suffix == ".pdf"
                else backend.extract_text_from_txt(tmp_path)
            )
            os.remove(tmp_path)
            if text:
                count = backend.add_to_knowledge_base(text, uploaded_file.name, suffix[1:])
                st.success(f"Added {count} chunks from {uploaded_file.name}.")
            else:
                st.error("Could not extract text.")

    st.divider()
    st.metric("Knowledge Base", f"{len(backend.chunks)} chunks")
    if st.button("🗑️ Reset Knowledge Base", disabled=not has_key):
        backend.reset()
        st.success("Knowledge base cleared.")
        st.rerun()

    if not has_key:
        st.warning("Enter your API key to get started.")

# --- Main Chat UI ---
st.title("🤖 RAG Chat")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    badge = f"`{src['type']}`"
                    st.markdown(f"{badge} {src['name']}")

if prompt := st.chat_input("Ask a question...", disabled=not has_key):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            docs = backend.retrieve(prompt)
            answer = backend.query_llm(docs, prompt)

        st.markdown(answer)

        sources = []
        seen = set()
        for doc in docs:
            if doc["source"] not in seen:
                sources.append({"name": doc["source"], "type": doc["type"]})
                seen.add(doc["source"])

        if sources:
            with st.expander("Sources"):
                for src in sources:
                    st.markdown(f"`{src['type']}` {src['name']}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
