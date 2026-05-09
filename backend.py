from typing import Optional
import requests
from bs4 import BeautifulSoup
import pypdf
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from openai import OpenAI
from ddgs import DDGS
import tempfile
import os


NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


class RAGBackend:
    def __init__(self):
        self.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.dimension = 384
        self.index = faiss.IndexFlatL2(self.dimension)
        self.chunks = []
        self.client = None
        self.ddgs = DDGS()

    def set_client(self, api_key: str):
        self.client = OpenAI(base_url=NVIDIA_BASE_URL, api_key=api_key)

    def extract_text_from_pdf(self, file_path: str) -> Optional[str]:
        try:
            reader = pypdf.PdfReader(file_path)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            print(f"PDF error: {e}")
            return None

    def extract_text_from_txt(self, file_path: str) -> Optional[str]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"TXT error: {e}")
            return None

    def extract_text_from_url(self, url: str) -> Optional[str]:
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            for tag in soup(["script", "style"]):
                tag.extract()
            lines = (line.strip() for line in soup.get_text(separator='\n').splitlines())
            return '\n'.join(line for line in lines if line)
        except Exception as e:
            print(f"URL error: {e}")
            return None

    def chunk_text(self, text: str, chunk_size=500, overlap=100) -> list[str]:
        chunks, start = [], 0
        while start < len(text):
            chunks.append(text[start:start + chunk_size])
            start += chunk_size - overlap
        return chunks

    def add_to_knowledge_base(self, text: str, source_name: str, source_type: str) -> int:
        if not text:
            return 0
        text_chunks = self.chunk_text(text)
        if not text_chunks:
            return 0
        embeddings = np.array(self.embed_model.encode(text_chunks)).astype('float32')
        self.index.add(embeddings)
        self.chunks.extend({"text": c, "source": source_name, "type": source_type} for c in text_chunks)
        return len(text_chunks)

    def web_search(self, query: str, max_results=3) -> list[dict]:
        results = []
        try:
            for res in self.ddgs.text(query, max_results=max_results):
                results.append({
                    "text": f"Title: {res['title']}\nSnippet: {res['body']}",
                    "source": res['href'],
                    "type": "web_search",
                    "title": res['title'],
                })
        except Exception as e:
            print(f"Web search error: {e}")
        return results

    def retrieve(self, query: str, top_k=6) -> list[dict]:
        vector_results = []
        if self.index.ntotal > 0:
            query_emb = np.array(self.embed_model.encode([query])).astype('float32')
            _, indices = self.index.search(query_emb, top_k)
            vector_results = [
                self.chunks[i] for i in indices[0] if i != -1 and i < len(self.chunks)
            ]
        return vector_results + self.web_search(query)

    def query_llm(self, context_chunks: list[dict], question: str) -> str:
        if not self.client:
            return "Please enter your NVIDIA API key in the sidebar."
        context = "\n\n".join(
            f"Source ({c['type']}): {c['source']}\nContent: {c['text']}"
            for c in context_chunks
        )
        prompt = f"""You are a helpful AI assistant.
Answer the question using the context provided below.
If the answer is not in the context, answer from general knowledge but mention it.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
        try:
            completion = self.client.chat.completions.create(
                model="meta/llama-3.3-70b-instruct",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                top_p=0.7,
                max_tokens=1024,
                stream=False,
            )
            return completion.choices[0].message.content
        except Exception as e:
            return f"Error: {e}"

    def reset(self):
        self.chunks = []
        self.index = faiss.IndexFlatL2(self.dimension)
