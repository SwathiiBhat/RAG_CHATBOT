

from sentence_transformers import SentenceTransformer
import numpy as np
import faiss                     # <-- ADD THIS LINE
from src.embed_store import MODEL, load_faiss

def retrieve(query: str, k=10):
    index, meta = load_faiss()
    q_emb = MODEL.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0: continue
        item = meta[idx]
        results.append({"id": item.get("id"), "text": item.get("text"), "score": float(score)})
    return results
