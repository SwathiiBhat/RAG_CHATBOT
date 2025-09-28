from src.rag import answer_query
import numpy as np
import faiss
from src.embed_store import MODEL, load_faiss
from sentence_transformers import SentenceTransformer

res = answer_query("What is the leave policy?")
print(res)
