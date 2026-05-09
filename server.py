import os
import tempfile
import shutil
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import requests
from bs4 import BeautifulSoup
import pypdf
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from openai import OpenAI
from duckduckgo_search import DDGS

# --- Configuration ---
# API Key provided by the user
NVIDIA_API_KEY = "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"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

# --- Backend Logic (Ported & Enhanced) ---
class RAGBackend:
    def __init__(self):
        print("Initializing Embedding Model...")
        self.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.dimension = 384
        self.index = faiss.IndexFlatL2(self.dimension)
        # Store chunks as dicts to include metadata (source, type)
        # Structure: {"text": str, "source": str, "type": "pdf"|"txt"|"url"|"web_search"}
        self.chunks = [] 
        self.client = OpenAI(
            base_url=NVIDIA_BASE_URL,
            api_key=NVIDIA_API_KEY
        )
        self.ddgs = DDGS()

    def extract_text_from_pdf(self, file_path):
        text = ""
        try:
            reader = pypdf.PdfReader(file_path)
            for page in reader.pages:
                text += page.extract_text() + "\n"
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return None
        return text

    def extract_text_from_txt(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"Error reading TXT: {e}")
            return None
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
            print(f"Error fetching URL: {e}")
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

    def add_to_knowledge_base(self, text, source_name="Unknown", source_type="unknown"):
        if not text:
            return 0
        new_text_chunks = self.chunk_text(text)
        if not new_text_chunks:
            return 0
        
        # Create chunk objects
        new_chunk_objects = [{"text": chunk, "source": source_name, "type": source_type} for chunk in new_text_chunks]

        embeddings = self.embed_model.encode(new_text_chunks)
        embeddings = np.array(embeddings).astype('float32')
        self.index.add(embeddings)
        self.chunks.extend(new_chunk_objects)
        return len(new_chunk_objects)

    def web_search(self, query, max_results=3):
        print(f"Searching web for: {query}")
        results = []
        try:
            # simple text search
            search_results = self.ddgs.text(query, max_results=max_results)
            if search_results:
                for res in search_results:
                    # Construct a text blob from title and body
                    content = f"Title: {res['title']}\nSnippet: {res['body']}"
                    results.append({"text": content, "source": res['href'], "type": "web_search", "title": res['title']})
        except Exception as e:
            print(f"DuckDuckGo Search error: {e}")
        return results

    def retrieve(self, query, top_k=6):
        # 1. Retrieve from Vector DB
        vector_results = []
        if self.index.ntotal > 0:
            query_embedding = self.embed_model.encode([query])
            query_embedding = np.array(query_embedding).astype('float32')
            distances, indices = self.index.search(query_embedding, top_k)
            
            for idx in indices[0]:
                if idx != -1 and idx < len(self.chunks):
                    # Append distance/score if needed, here just the object
                    vector_results.append(self.chunks[idx])
        
        # 2. Perform Web Search (Dynamic, not stored in DB permanently for this simple flow, 
        # or we could store it. For now, let's mix it in context)
        # We only web search if the user wants it, but here we enforce it as per requirement.
        web_results = self.web_search(query)
        
        # Combine
        return vector_results + web_results

    def query_llm(self, context_chunks, user_question):
        # Format context with sources
        formatted_context = ""
        for i, chunk in enumerate(context_chunks):
            formatted_context += f"Source ({chunk['type']}): {chunk['source']}\nContent: {chunk['text']}\n\n"

        prompt = f"""You are a helpful AI assistant.
Answer the question using ONLY the context provided below.
If the answer is partially available, provide what you can found in the context.
If the answer is not in the context at all, try to answer from your general knowledge but mention that it's not in the provided documents.

CONTEXT:
{formatted_context}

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

# --- FastAPI App ---
app = FastAPI(title="RAG Web App")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Backend Instance
backend = RAGBackend()

# Mount Static Files (Frontend)
# We will create a 'static' directory for HTML/JS/CSS
if not os.path.exists("static"):
    os.makedirs("static")
app.mount("/static", StaticFiles(directory="static", html=True), name="static")

# Models
class ChatRequest(BaseModel):
    message: str

class UrlRequest(BaseModel):
    url: str

# Routes
@app.get("/")
async def read_root():
    return {"message": "Welcome to RAG Web App API. Visit /static/index.html for UI."}

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    # Save to temp
    suffix = os.path.splitext(file.filename)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    
    text = None
    if suffix == ".pdf":
        text = backend.extract_text_from_pdf(tmp_path)
    elif suffix == ".txt":
        text = backend.extract_text_from_txt(tmp_path)
    
    os.remove(tmp_path)
    
    if text:
        count = backend.add_to_knowledge_base(text, source_name=file.filename, source_type=suffix[1:])
        return {"filename": file.filename, "chunks_added": count}
    else:
        raise HTTPException(status_code=400, detail="Could not extract text.")

@app.post("/api/crawl")
async def crawl_url(request: UrlRequest):
    text = backend.extract_text_from_url(request.url)
    if text:
        count = backend.add_to_knowledge_base(text, source_name=request.url, source_type="url")
        return {"url": request.url, "chunks_added": count}
    else:
        raise HTTPException(status_code=400, detail="Could not crawl URL.")

@app.get("/api/chunks")
async def get_chunks():
    return backend.chunks

@app.post("/api/chat")
async def chat(request: ChatRequest):
    # Retrieve
    docs = backend.retrieve(request.message)
    # Generate
    answer = backend.query_llm(docs, request.message)
    
    # Extract unique sources for UI
    sources = []
    seen = set()
    for doc in docs:
        if doc['source'] not in seen:
            sources.append({"name": doc['source'], "type": doc['type']})
            seen.add(doc['source'])
            
    return {
        "answer": answer,
        "sources": sources,
        "context": docs # Optional: return context for debug
    }

@app.delete("/api/reset")
async def reset_kb():
    backend.chunks = []
    backend.index = faiss.IndexFlatL2(backend.dimension)
    return {"message": "Knowledge base reset."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
