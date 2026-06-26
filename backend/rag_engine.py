"""
RAG Engine: Document ingestion, chunking, embedding, and retrieval.
Uses ChromaDB for vector storage with a self-contained TF-IDF embedding
(no external model downloads required). Swap for sentence-transformers
or OpenAI embeddings in production for better semantic quality.
"""

import os
import re
import math
import hashlib
from pathlib import Path
from typing import Optional
import chromadb
from chromadb import EmbeddingFunction, Embeddings, Documents

# ── Config ────────────────────────────────────────────────────────────────────

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "enterprise_knowledge"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5


# ── Embedding ─────────────────────────────────────────────────────────────────

class TFIDFEmbedding(EmbeddingFunction):
    """
    Lightweight TF-IDF hash embedding — zero external downloads.
    Produces 256-dim vectors via hashing trick + TF weighting.
    For production: replace with sentence-transformers all-MiniLM-L6-v2
    or OpenAI text-embedding-3-small for superior semantic understanding.
    """
    DIM = 256

    def __call__(self, input: Documents) -> Embeddings:
        results = []
        for text in input:
            vec = [0.0] * self.DIM
            words = re.findall(r'\b\w+\b', text.lower())
            if not words:
                results.append(vec)
                continue
            counts: dict[str, int] = {}
            for w in words:
                counts[w] = counts.get(w, 0) + 1
            total = len(words)
            for w, cnt in counts.items():
                tf = cnt / total
                idx = int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM
                vec[idx] += tf
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            results.append([v / norm for v in vec])
        return results


# ── ChromaDB setup ────────────────────────────────────────────────────────────

def get_collection():
    """Return (or create) the ChromaDB collection."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = TFIDFEmbedding()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, source: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Paragraph-aware chunking with configurable size and overlap.
    Breaks at paragraph boundaries first, then falls back to sentence splits.
    """
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 <= chunk_size:
            current_chunk = (current_chunk + "\n\n" + para).strip()
        else:
            if current_chunk:
                chunks.append({
                    "text": current_chunk,
                    "source": source,
                    "chunk_index": len(chunks),
                })
            # Include overlap from end of previous chunk
            overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
            current_chunk = (overlap_text + "\n\n" + para).strip() if overlap_text else para

    if current_chunk:
        chunks.append({
            "text": current_chunk,
            "source": source,
            "chunk_index": len(chunks),
        })

    return chunks


# ── Ingestion ─────────────────────────────────────────────────────────────────

def ingest_text(text: str, filename: str, metadata: Optional[dict] = None) -> dict:
    """Ingest plain text into the vector store."""
    if not text.strip():
        return {"status": "error", "message": "Empty document"}

    collection = get_collection()
    chunks = chunk_text(text, source=filename)
    if not chunks:
        return {"status": "error", "message": "No text extracted"}

    ids, documents, metadatas = [], [], []
    for chunk in chunks:
        chunk_id = hashlib.md5(
            f"{filename}::{chunk['chunk_index']}::{chunk['text'][:50]}".encode()
        ).hexdigest()
        ids.append(chunk_id)
        documents.append(chunk["text"])
        metadatas.append({
            "source": filename,
            "chunk_index": chunk["chunk_index"],
            **(metadata or {}),
        })

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return {
        "status": "success",
        "filename": filename,
        "chunks_ingested": len(chunks),
    }


def ingest_file(file_path: str) -> dict:
    """Ingest a .txt or .pdf file from disk."""
    path = Path(file_path)
    if not path.exists():
        return {"status": "error", "message": f"File not found: {file_path}"}

    filename = path.name
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            return {"status": "error", "message": f"PDF read error: {e}"}
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")

    return ingest_text(text, filename)


def ingest_folder(folder_path: str) -> list[dict]:
    """Ingest all .txt and .pdf files from a folder."""
    results = []
    for ext in ("*.txt", "*.pdf"):
        for file in Path(folder_path).glob(ext):
            results.append(ingest_file(str(file)))
    return results


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Semantic retrieval with keyword boost.
    Returns top_k chunks sorted by relevance score.
    """
    collection = get_collection()
    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        similarity = round(1 - dist, 4)
        # Keyword boost for exact term matches
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        chunk_words = set(re.findall(r'\b\w+\b', doc.lower()))
        keyword_overlap = len(query_words & chunk_words) / max(len(query_words), 1)
        boosted_score = min(1.0, similarity + keyword_overlap * 0.05)

        chunks.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "chunk_index": meta.get("chunk_index", 0),
            "score": boosted_score,
            "metadata": meta,
        })

    chunks.sort(key=lambda x: x["score"], reverse=True)
    return chunks


# ── Management ────────────────────────────────────────────────────────────────

def list_documents() -> list[str]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    all_meta = collection.get(include=["metadatas"])["metadatas"]
    return sorted(set(m.get("source", "") for m in all_meta))


def delete_document(filename: str) -> dict:
    collection = get_collection()
    collection.delete(where={"source": filename})
    return {"status": "success", "deleted": filename}


def collection_stats() -> dict:
    collection = get_collection()
    count = collection.count()
    docs = list_documents()
    return {
        "total_chunks": count,
        "total_documents": len(docs),
        "documents": docs,
    }
