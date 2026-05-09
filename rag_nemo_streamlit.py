import streamlit as st
import requests
from bs4 import BeautifulSoup
import pypdf
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from openai import OpenAI
import os
import tempfile

# --- Configuration ---
# API Key provided by the user
NVIDIA_API_KEY = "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"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

# --- Backend Logic ---
@st.cache_resource
def get_backend():
    return RAGBackend()

class RAGBackend:
    def __init__(self):
        print("Initializing Embedding Model...")
        self.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.dimension = 384
        self.index = faiss.IndexFlatL2(self.dimension)
        self.chunks = []
        self.client = OpenAI(
            base_url=NVIDIA_BASE_URL,
            api_key=NVIDIA_API_KEY
        )

    def extract_text_from_pdf(self, file_path):
        text = ""
        try:
            reader = pypdf.PdfReader(file_path)
            for page in reader.pages:
                text += page.extract_text() + "\n"
        except Exception as e:
            st.error(f"Error reading PDF: {e}")
            return None
        return text

    def extract_text_from_txt(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            st.error(f"Error reading TXT: {e}")
            return None

    def extract_text_from_url(self, url):
        try:
            response = requests.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            for script in soup(["script", "style"]):
                script.extract()
            text = soup.get_text(separator='\n')
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)
            return text
        except Exception as e:
            st.error(f"Error fetching URL: {e}")
            return None

    def chunk_text(self, text, chunk_size=500, overlap=100):
        chunks = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += chunk_size - overlap
        return chunks

    def add_to_knowledge_base(self, text, source_name="Unknown"):
        if not text:
            return 0
        new_chunks = self.chunk_text(text)
        if not new_chunks:
            return 0
        
        # Prefixed with source for better context visibility mostly, 
        # but for embedding using raw text is fine.
        # process chunks
        embeddings = self.embed_model.encode(new_chunks)
        embeddings = np.array(embeddings).astype('float32')
        self.index.add(embeddings)
        self.chunks.extend(new_chunks)
        return len(new_chunks)

    def retrieve(self, query, top_k=6):
        if self.index.ntotal == 0:
            return []
        query_embedding = self.embed_model.encode([query])
        query_embedding = np.array(query_embedding).astype('float32')
        distances, indices = self.index.search(query_embedding, top_k)
        results = []
        for idx in indices[0]:
            if idx != -1 and idx < len(self.chunks):
                results.append(self.chunks[idx])
        return results

    def query_llm(self, context_chunks, user_question):
        context = "\n\n".join(context_chunks)
        prompt = f"""You are a helpful AI assistant.
Answer the question using ONLY the context provided below.
If the answer is partially available, provide what you can found in the context.
If the answer is not in the context at all, say: “I don’t know from given data.”

CONTEXT:
{context}

QUESTION:
{user_question}

ANSWER:
"""
        try:
            completion = self.client.chat.completions.create(
                model="meta/llama3-70b-instruct",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                top_p=0.7,
                max_tokens=1024,
                stream=False
            )
            return completion.choices[0].message.content
        except Exception as e:
            return f"Error querying NVIDIA API: {e}"

# --- Streamlit UI ---
st.set_page_config(page_title="RAG Grid (NeMo)", layout="wide")

st.title("🤖 RAG Desktop (Streamlit + NeMo)")

backend = get_backend()

with st.sidebar:
    st.header("Data Ingestion")
    
    # URL Input
    url_input = st.text_input("Ingest Website URL")
    if st.button("Add URL"):
        if url_input:
            with st.spinner(f"Fetching {url_input}..."):
                text = backend.extract_text_from_url(url_input)
                if text:
                    count = backend.add_to_knowledge_base(text, source_name=url_input)
                    st.success(f"Added {count} chunks from URL.")
    
    st.divider()
    
    # File Uploader
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=['pdf', 'txt'])
    if uploaded_file is not None:
        # Save to temp file to reuse text extraction logic
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        if st.button("Process File"):
            with st.spinner("Processing file..."):
                text = None
                if uploaded_file.name.lower().endswith('.pdf'):
                    text = backend.extract_text_from_pdf(tmp_path)
                elif uploaded_file.name.lower().endswith('.txt'):
                    text = backend.extract_text_from_txt(tmp_path)
                
                if text:
                    count = backend.add_to_knowledge_base(text, source_name=uploaded_file.name)
                    st.success(f"Added {count} chunks from {uploaded_file.name}")
                os.remove(tmp_path) 
                # Clean up temp file

st.subheader("Ask a Question")
question = st.text_input("Enter your question related to the documents:")

if st.button("Ask"):
    if question:
        with st.spinner("Thinking..."):
            retrieved_chunks = backend.retrieve(question)
            if not retrieved_chunks:
                st.warning("No relevant information found in the documents.")
            else:
                answer = backend.query_llm(retrieved_chunks, question)
                st.write("### Answer:")
                st.write(answer)
                
                with st.expander("View Retrieved Context"):
                    for i, chunk in enumerate(retrieved_chunks):
                        st.markdown(f"**Chunk {i+1}:**")
                        st.text(chunk)
