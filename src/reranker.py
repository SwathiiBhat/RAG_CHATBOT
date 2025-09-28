from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity
from src.embed_store import MODEL
import numpy as np

def bm25_score(query, candidates_texts, tokenizer=lambda s: s.split()):
    tokenized = [tokenizer(t) for t in candidates_texts]
    bm25 = BM25Okapi(tokenized)
    return bm25.get_scores(tokenizer(query))

def cosine_score(query, candidates_texts):
    q_emb = MODEL.encode([query], convert_to_numpy=True)
    c_embs = MODEL.encode(candidates_texts, convert_to_numpy=True)
    from sklearn.preprocessing import normalize
    qn = normalize(q_emb)
    cn = normalize(c_embs)
    sims = (qn @ cn.T).flatten()
    return sims

def rerank(query, candidates, alpha=0.5):
    texts = [c["text"] for c in candidates]
    bm25_scores = bm25_score(query, texts)
    cos_scores = cosine_score(query, texts)
    combined = alpha * (cos_scores / (cos_scores.max()+1e-9)) + (1-alpha) * (bm25_scores / (bm25_scores.max()+1e-9))
    order = combined.argsort()[::-1]
    ranked = []
    for i in order:
        item = candidates[i].copy()
        item["rerank_score"] = float(combined[i])
        item["bm25"] = float(bm25_scores[i])
        item["cosine"] = float(cos_scores[i])
        ranked.append(item)
    return ranked
