"""
FastAPI server for the Enterprise Knowledge Assistant.
Endpoints:
  POST /upload         — Upload a document (txt or pdf)
  POST /ask            — Ask a question
  GET  /documents      — List ingested documents
  DELETE /documents/{name} — Remove a document
  GET  /stats          — Knowledge base statistics
  GET  /health         — Health check
"""

import os
import io
import sys

# Add backend dir to path
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

from rag_engine import (
    ingest_text,
    ingest_folder,
    retrieve,
    list_documents,
    delete_document,
    collection_stats,
)
from answer_generator import generate_answer, rewrite_query

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Enterprise Knowledge Assistant",
    description="RAG-powered Q&A over internal documents",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Models ────────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5
    rewrite: Optional[bool] = True   # Enable query rewriting


class AskResponse(BaseModel):
    question: str
    rewritten_question: Optional[str]
    answer: str
    sources: list[dict]
    confidence: float
    chunks_used: int


# ── Startup: auto-ingest sample docs ─────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """Auto-ingest sample documents on first run."""
    sample_dir = os.path.join(os.path.dirname(__file__), "..", "sample_docs")
    sample_dir = os.path.abspath(sample_dir)
    if os.path.isdir(sample_dir):
        stats = collection_stats()
        if stats["total_chunks"] == 0:
            print(f"[startup] Ingesting sample documents from {sample_dir}...")
            results = ingest_folder(sample_dir)
            for r in results:
                print(f"  ✓ {r}")
        else:
            print(f"[startup] Knowledge base already has {stats['total_chunks']} chunks, skipping auto-ingest.")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Health check."""
    return {"status": "ok", "service": "Enterprise Knowledge Assistant"}


@app.get("/stats")
def stats():
    """Return knowledge base statistics."""
    return collection_stats()


@app.get("/documents")
def get_documents():
    """List all ingested documents."""
    docs = list_documents()
    return {"documents": docs, "count": len(docs)}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a .txt or .pdf document for ingestion.
    The file is read, chunked, embedded, and stored in ChromaDB.
    """
    allowed = {".txt", ".pdf"}
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}. Allowed: {allowed}")

    content = await file.read()

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(content))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"PDF parse error: {e}")
    else:
        text = content.decode("utf-8", errors="ignore")

    result = ingest_text(text, file.filename or "uploaded_file.txt")

    if result["status"] == "error":
        raise HTTPException(status_code=422, detail=result["message"])

    return result


@app.delete("/documents/{filename}")
def remove_document(filename: str):
    """Remove all chunks of a specific document from the knowledge base."""
    docs = list_documents()
    if filename not in docs:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
    return delete_document(filename)


@app.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest):
    """
    Main Q&A endpoint.
    1. Optionally rewrite query for better retrieval
    2. Retrieve top-k relevant chunks via semantic search
    3. Generate answer using Claude with retrieved context
    4. Return answer + sources + confidence
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Step 1: Optional query rewriting
    rewritten = None
    search_query = req.question
    if req.rewrite:
        rewritten = rewrite_query(req.question)
        if rewritten != req.question:
            search_query = rewritten

    # Step 2: Retrieve relevant chunks
    chunks = retrieve(search_query, top_k=req.top_k or 5)

    # Step 3: Generate answer
    result = generate_answer(req.question, chunks)

    return AskResponse(
        question=req.question,
        rewritten_question=rewritten if rewritten != req.question else None,
        answer=result["answer"],
        sources=result["sources"],
        confidence=result["confidence"],
        chunks_used=len(chunks),
    )


# ── Serve React frontend (if built) ──────────────────────────────────────────

frontend_dist = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
if os.path.isdir(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
