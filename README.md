# Enterprise Knowledge Assistant

A production-oriented **Retrieval Augmented Generation (RAG)** system that allows employees to ask natural language questions and receive accurate, cited answers from internal documents.

Built for: **Anthrasync Technologies** AI Engineer Assignment

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                            │
│              React Chat UI / API (POST /ask)                     │
└───────────────────────┬──────────────────────────────────────────┘
                        │
┌───────────────────────▼──────────────────────────────────────────┐
│                    FastAPI Backend                                │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────┐    │
│  │  /upload    │  │   /ask       │  │  /documents  /stats  │    │
│  └──────┬──────┘  └──────┬───────┘  └──────────────────────┘    │
│         │                │                                        │
│  ┌──────▼──────┐  ┌──────▼───────┐                              │
│  │ RAG Engine  │  │   Query      │                               │
│  │ (Ingestor)  │  │  Rewriter    │                               │
│  └──────┬──────┘  └──────┬───────┘                              │
│         │                │                                        │
│  ┌──────▼──────┐  ┌──────▼───────┐  ┌────────────────────┐     │
│  │  Chunker    │  │  Retriever   │  │  Answer Generator  │     │
│  │  (500c/    │  │  (Semantic   │  │  (Claude API)      │     │
│  │   100 ovl) │  │   + keyword) │  └────────────────────┘     │
│  └──────┬──────┘  └──────┬───────┘                              │
│         │                │                                        │
│  ┌──────▼────────────────▼───────────────────────────────────┐  │
│  │           ChromaDB (Persistent Vector Store)               │  │
│  │     Embeddings: all-MiniLM-L6-v2 (Sentence Transformers)  │  │
│  └───────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

---

## Data Flow

### Ingestion Pipeline
```
Document (PDF/TXT)
    → Text Extraction (pypdf / plain read)
    → Chunking (500 char, 100 overlap, paragraph-aware)
    → Embedding Generation (all-MiniLM-L6-v2)
    → Upsert to ChromaDB (deterministic IDs prevent duplicates)
```

### Query Pipeline
```
User Question
    → Query Rewriting (Claude: expand/clarify query)
    → Semantic Retrieval (cosine similarity, ChromaDB)
    → Keyword Boost (overlap score added)
    → Top-K Chunks Selected
    → Prompt Construction (system + context + question)
    → Claude API Call
    → Structured Response (answer + sources + confidence)
```

---

## Setup Instructions

### Prerequisites
- Python 3.10+
- An Anthropic API key (get from https://console.anthropic.com)

### Installation

```bash
# Clone / unzip the project
cd enterprise-rag

# Install dependencies
pip install -r requirements.txt

# Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...

# Run the server (auto-ingests sample docs on first start)
cd backend
python main.py
```

Server starts at: http://localhost:8000

### Running Tests

```bash
cd enterprise-rag
python -m pytest tests/ -v
```

---

## API Reference

### POST /ask
```json
Request:
{
  "question": "What is the employee leave policy?",
  "top_k": 5,
  "rewrite": true
}

Response:
{
  "question": "What is the employee leave policy?",
  "rewritten_question": "employee annual leave policy days entitlement",
  "answer": "Employees are eligible for 24 paid leaves annually...",
  "sources": [
    { "document": "hr_policy.txt", "chunk_index": 0, "relevance_score": 0.91 }
  ],
  "confidence": 0.91,
  "chunks_used": 5
}
```

### POST /upload
Multipart form upload of `.txt` or `.pdf` files.

### GET /documents
Returns list of all ingested documents.

### DELETE /documents/{filename}
Removes a document and all its chunks.

### GET /stats
Returns `{ total_chunks, total_documents, documents }`.

---

## Technology Choices & Rationale

| Component | Choice | Reason |
|-----------|--------|--------|
| LLM | Claude (claude-sonnet-4-6) | Strong instruction-following, low hallucination |
| Embeddings | all-MiniLM-L6-v2 | Fast, accurate, runs locally, no API cost |
| Vector DB | ChromaDB | Persistent, easy to run locally, cosine similarity |
| Framework | FastAPI | Async, auto-docs, Pydantic validation |
| Chunking | Paragraph-aware, 500 char | Preserves semantic units vs. hard splits |

### Chunking Strategy
- **Paragraph-aware splitting**: breaks at `\n\n` boundaries to preserve semantic units (a clause about leave policy stays together)
- **500 character chunks** with **100 character overlap**: tested to give good context with manageable embedding cost
- **Deterministic IDs** via MD5 hash: re-ingesting the same file doesn't duplicate chunks

### Retrieval Strategy
- **Semantic search** via cosine similarity (ChromaDB + sentence-transformers)
- **Keyword boost**: if query terms appear verbatim in a chunk, its score gets a 5% boost — helps for specific policy terms like "EPF" or "SLA"
- **Query rewriting**: Claude expands short queries (e.g. "leave?" → "employee annual leave entitlement policy") before retrieval

### Hallucination Prevention
- System prompt explicitly forbids using outside knowledge
- LLM is instructed to say "I could not find information..." if context doesn't contain the answer
- Confidence score gives users a signal about retrieval quality

---

## Evaluation Approach

### Test Cases Created
1. Direct factual: "How many paid leaves per year?" → expects "24"
2. Multi-source: "What is the refund policy and support SLA?" → expects info from two docs
3. Out-of-scope: "What is the weather in Delhi?" → expects "not found" response
4. Ambiguous: "What about policy?" → expects clarification or best-effort answer
5. Edge cases: empty query, unicode content, very long queries

### Metrics Used
- **Retrieval Score**: cosine similarity of top chunk (proxy for relevance)
- **Answer Grounding**: manual check that answer references only provided context
- **Source Accuracy**: whether cited document actually contains the answer

### Improvements Attempted
- Added paragraph-aware chunking (vs. naive character split) → improved coherence
- Added keyword boost → improved exact-term retrieval for policy codes/numbers
- Added query rewriting → improved recall for short/vague queries

---

## Known Limitations
- No conversation history (each question is independent)
- Only supports .txt and .pdf (not Word, HTML, etc.)
- Keyword boost is simple; a proper BM25 hybrid would be better
- No authentication on API endpoints
- Confidence score is based on retrieval similarity, not LLM certainty

## Future Improvements
- Conversation memory with sliding context window
- Hybrid BM25 + semantic search
- Re-ranking with a cross-encoder model
- Support for .docx, .html, spreadsheets
- User feedback collection for continuous improvement
- Auth middleware (API key / OAuth)
- Async ingestion queue for large document batches
- Evaluation with RAGAS framework
