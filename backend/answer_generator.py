"""
Answer generator: takes retrieved chunks and a user question,
calls Groq to produce a grounded, cited answer.
"""

import os
from openai import OpenAI

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 1024

SYSTEM_PROMPT = """You are an Enterprise Knowledge Assistant. Your job is to answer employee and customer questions accurately using ONLY the provided document excerpts.

Rules:
1. Answer ONLY based on the provided context. Do NOT use outside knowledge.
2. If the answer is not found in the context, say: "I could not find information about this in the available documents."
3. Be concise and direct. Use bullet points for lists.
4. Always cite your sources using [Source: filename] at the end of relevant statements.
5. Never hallucinate or guess. Accuracy is critical.
6. If multiple documents have relevant info, synthesize them clearly.
"""

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)


def generate_answer(question: str, chunks: list[dict]) -> dict:
    """
    Call Groq with the question + retrieved chunks.
    Returns answer text + source citations + confidence score.
    """
    if not chunks:
        return {
            "answer": "I could not find any relevant information in the knowledge base for your question.",
            "sources": [],
            "confidence": 0.0,
        }

    # Build context from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[Excerpt {i+1} from: {chunk['source']}]\n{chunk['text']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    user_message = f"""Context from knowledge base:

{context}

---

Question: {question}

Please answer the question based only on the context above.
Cite sources where appropriate.
"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=MAX_TOKENS,
            temperature=0,
        )

        answer_text = response.choices[0].message.content

        # Extract unique sources
        sources = []
        seen = set()

        for chunk in chunks:
            src = chunk["source"]
            if src not in seen:
                seen.add(src)
                sources.append(
                    {
                        "document": src,
                        "chunk_index": chunk["chunk_index"],
                        "relevance_score": chunk["score"],
                    }
                )

        scores = [c["score"] for c in chunks[:3]]
        confidence = round(sum(scores) / len(scores), 3) if scores else 0.0

        return {
            "answer": answer_text,
            "sources": sources,
            "confidence": confidence,
        }

    except Exception:
        return _fallback_answer(question, chunks)


def _fallback_answer(question: str, chunks: list[dict]) -> dict:
    """
    Fallback when API key is missing or request fails.
    """
    if not chunks:
        return {
            "answer": "No relevant information found.",
            "sources": [],
            "confidence": 0.0,
        }

    best = chunks[0]

    answer = (
        f"[Demo mode]\n\n"
        f"Most relevant excerpt from **{best['source']}**:\n\n"
        f"{best['text'][:600]}..."
    )

    sources = [
        {
            "document": c["source"],
            "chunk_index": c["chunk_index"],
            "relevance_score": c["score"],
        }
        for c in chunks[:3]
    ]

    confidence = round(chunks[0]["score"], 3)

    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
    }


def rewrite_query(question: str) -> str:
    """
    Rewrite/expand the user query for better retrieval.
    """
    if not GROQ_API_KEY:
        return question

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": f"""Rewrite this search query to be more specific for document retrieval.

Return ONLY the rewritten query.

Query: {question}""",
                }
            ],
            max_tokens=100,
            temperature=0,
        )

        return response.choices[0].message.content.strip()

    except Exception:
        return question