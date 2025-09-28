# src/rag.py
from src.retriever import retrieve
from src.reranker import rerank
import os
import requests
import re

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Two prompt templates for brevity control
PROMPT_SHORT = """You are a helpful HR assistant. Use the context below and answer the user's question in 1 short paragraph (no more than 2-3 sentences). Keep it concise. 
Context:
{context}

Question: {question}

Answer briefly and include "SOURCES:" with the chunk ids."""
PROMPT_TINY = """You are a helpful HR assistant. Using the context below, answer the user's question in exactly 1 short sentence (no extra explanation). 
Context:
{context}

Question: {question}

Answer in one sentence and include "SOURCES:" with the chunk ids."""

def build_context_snippets(ranked, top_k=2, max_chars_per_chunk=400, max_total_chars=900):
    """
    Build a compact context: take up to top_k chunks, truncate each to max_chars_per_chunk,
    and stop if total exceeds max_total_chars.
    """
    context_parts = []
    total = 0
    for c in ranked[:top_k]:
        text = c.get("text", "")
        chunk = text[:max_chars_per_chunk]
        if total + len(chunk) > max_total_chars:
            remaining = max_total_chars - total
            if remaining <= 0:
                break
            chunk = chunk[:remaining]
            context_parts.append(f"[id:{c['id']}] {chunk}")
            break
        context_parts.append(f"[id:{c['id']}] {chunk}")
        total += len(chunk)
    return "\n\n---\n".join(context_parts)

def call_groq_chat(prompt, model="llama-3.3-70b-versatile", max_tokens=120, temperature=0.0):
    """
    Call Groq OpenAI-compatible chat completions endpoint.
    Small max_tokens -> shorter answers.
    """
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY not set in environment")

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature
    }
    r = requests.post(GROQ_API_URL, json=payload, headers=headers, timeout=30)
    r.raise_for_status()
    return r.json().get("choices", [{}])[0].get("message", {}).get("content", "") or ""

def truncate_to_sentences(text, max_sentences=2):
    """Keep only the first max_sentences sentences (rough split)."""
    # naive sentence split
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    if not parts:
        return text
    return " ".join(parts[:max_sentences]).strip()

def answer_query(question, k=6, rerank_top=5, mode="short"):
    """
    mode:
      - "short": short paragraph (2-3 sentences). Uses small context and max_tokens ~140.
      - "tiny": one-sentence ultra-short answer. Uses smaller context and max_tokens ~60 and truncates to 1 sentence.
    """
    # 1) retrieve & rerank
    candidates = retrieve(question, k=k)
    ranked = rerank(question, candidates, alpha=0.5)

    # 2) choose truncation & prompt based on mode
    if mode == "tiny":
        context = build_context_snippets(ranked, top_k=1, max_chars_per_chunk=300, max_total_chars=500)
        prompt = PROMPT_TINY.format(context=context, question=question)
        max_tokens = 60
        keep_sentences = 1
    else:  # short (default)
        context = build_context_snippets(ranked, top_k=2, max_chars_per_chunk=400, max_total_chars=900)
        prompt = PROMPT_SHORT.format(context=context, question=question)
        max_tokens = 140
        keep_sentences = 2  # allow up to 2 sentences

    # 3) call LLM
    try:
        raw_answer = call_groq_chat(prompt, max_tokens=max_tokens)
    except Exception as e:
        # fallback — produce short summary from top chunk(s) if Groq unavailable
        fallback_text = (ranked[0]["text"][:300] + "...") if ranked else "No context available."
        raw_answer = f"Could not call Groq API: {e}. Fallback: {fallback_text}"

    # 4) postprocess: truncate to limited sentences and remove long lists/extra bullets
    cleaned = raw_answer.replace("\n\n", " ").replace("\n", " ").strip()
    cleaned = re.sub(r'[\*\-]{1,}\s*', '', cleaned)  # remove some bullet markers
    final_answer = truncate_to_sentences(cleaned, max_sentences=keep_sentences)

    return {
        "answer": final_answer,
        "sources": [c["id"] for c in ranked[:rerank_top]],
        "ranked": ranked[:rerank_top]
    }
