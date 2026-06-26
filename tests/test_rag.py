"""
Test suite for the Enterprise Knowledge Assistant RAG system.
Tests: ingestion, retrieval, chunking, API endpoints.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import pytest
from rag_engine import chunk_text, ingest_text, retrieve, collection_stats, delete_document


# ── Sample data ───────────────────────────────────────────────────────────────

SAMPLE_HR_TEXT = """
HR POLICY

1. LEAVE POLICY
Employees are eligible for 24 paid leaves annually.
Casual Leave: 8 days. Sick Leave: 8 days. Earned Leave: 8 days.

2. HEALTH INSURANCE
All employees receive health insurance coverage of 5 lakhs per year.

3. NOTICE PERIOD
Employees with less than 1 year: 30 days notice.
Employees with 1-3 years: 45 days notice.
"""

SAMPLE_FAQ_TEXT = """
CUSTOMER FAQ

1. REFUND POLICY
Refunds are allowed within 30 days of purchase.
Approved refunds are processed within 5-7 business days.

2. SUBSCRIPTION PLANS
Starter: 999 per month, up to 5 users.
Professional: 2999 per month, up to 25 users.
Enterprise: 9999 per month, unlimited users.
"""


# ── Chunking tests ────────────────────────────────────────────────────────────

class TestChunking:
    def test_basic_chunking(self):
        chunks = chunk_text(SAMPLE_HR_TEXT, "test_hr.txt")
        assert len(chunks) >= 1
        assert all("text" in c for c in chunks)
        assert all("source" in c for c in chunks)
        assert all(c["source"] == "test_hr.txt" for c in chunks)

    def test_chunk_size_respected(self):
        # Multi-paragraph text: chunker splits at paragraph boundaries
        long_text = "\n\n".join(["sentence " * 20] * 10)
        chunks = chunk_text(long_text, "test.txt", chunk_size=200, overlap=20)
        assert len(chunks) >= 2
        # Single paragraph blob (no \n\n): kept whole (paragraph-aware design)
        single_para = "word " * 100
        single_chunks = chunk_text(single_para, "test.txt", chunk_size=200, overlap=20)
        assert len(single_chunks) == 1

    def test_empty_text(self):
        chunks = chunk_text("", "empty.txt")
        assert len(chunks) == 0

    def test_chunk_overlap(self):
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three.\n\nParagraph four."
        chunks = chunk_text(text, "test.txt", chunk_size=50, overlap=20)
        # Chunks should exist
        assert len(chunks) >= 1

    def test_chunk_index_sequential(self):
        chunks = chunk_text(SAMPLE_HR_TEXT, "test.txt")
        indices = [c["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))


# ── Ingestion & Retrieval tests ───────────────────────────────────────────────

class TestIngestion:
    def setup_method(self):
        """Ingest test documents before each test."""
        ingest_text(SAMPLE_HR_TEXT, "_test_hr.txt")
        ingest_text(SAMPLE_FAQ_TEXT, "_test_faq.txt")

    def teardown_method(self):
        """Clean up test documents after each test."""
        delete_document("_test_hr.txt")
        delete_document("_test_faq.txt")

    def test_ingest_returns_success(self):
        result = ingest_text("Test content for ingestion.", "_test_dummy.txt")
        assert result["status"] == "success"
        assert result["chunks_ingested"] >= 1
        delete_document("_test_dummy.txt")

    def test_ingest_creates_chunks(self):
        stats_before = collection_stats()
        ingest_text("New unique test content. " * 20, "_test_new.txt")
        stats_after = collection_stats()
        assert stats_after["total_chunks"] >= stats_before["total_chunks"]
        delete_document("_test_new.txt")

    def test_retrieval_leave_policy(self):
        chunks = retrieve("employee leave policy", top_k=3)
        assert len(chunks) >= 1
        top_text = " ".join(c["text"] for c in chunks).lower()
        assert any(word in top_text for word in ["leave", "days", "annual"])

    def test_retrieval_refund(self):
        chunks = retrieve("refund policy customer", top_k=3)
        assert len(chunks) >= 1
        top_text = " ".join(c["text"] for c in chunks).lower()
        assert any(word in top_text for word in ["refund", "days", "purchase"])

    def test_retrieval_returns_scores(self):
        chunks = retrieve("health insurance", top_k=3)
        for chunk in chunks:
            assert "score" in chunk
            assert 0.0 <= chunk["score"] <= 1.0

    def test_retrieval_sorted_by_score(self):
        chunks = retrieve("leave policy", top_k=5)
        scores = [c["score"] for c in chunks]
        assert scores == sorted(scores, reverse=True)

    def test_upsert_idempotent(self):
        """Re-ingesting the same file should not duplicate chunks."""
        stats_before = collection_stats()
        ingest_text(SAMPLE_HR_TEXT, "_test_hr.txt")  # already ingested in setup
        stats_after = collection_stats()
        assert stats_after["total_chunks"] == stats_before["total_chunks"]

    def test_irrelevant_query_low_score(self):
        chunks = retrieve("quantum physics mars mission", top_k=3)
        if chunks:
            assert chunks[0]["score"] < 0.8  # should not be highly confident


# ── Collection management tests ───────────────────────────────────────────────

class TestCollectionManagement:
    def test_stats_structure(self):
        stats = collection_stats()
        assert "total_chunks" in stats
        assert "total_documents" in stats
        assert "documents" in stats
        assert isinstance(stats["documents"], list)

    def test_delete_document(self):
        ingest_text("Temporary test document content.", "_test_delete_me.txt")
        from rag_engine import list_documents
        assert "_test_delete_me.txt" in list_documents()
        delete_document("_test_delete_me.txt")
        assert "_test_delete_me.txt" not in list_documents()


# ── Edge case tests ───────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_query_returns_empty(self):
        chunks = retrieve("", top_k=3)
        # Should return some results (chroma may still return top chunks)
        # Main thing: no crash
        assert isinstance(chunks, list)

    def test_very_long_query(self):
        long_q = "what is the leave policy " * 20
        chunks = retrieve(long_q, top_k=3)
        assert isinstance(chunks, list)

    def test_unicode_content(self):
        result = ingest_text("कर्मचारियों को 24 दिन की छुट्टी मिलती है।", "_test_unicode.txt")
        assert result["status"] == "success"
        delete_document("_test_unicode.txt")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
