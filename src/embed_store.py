from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pickle
from pathlib import Path

MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384
MODEL = SentenceTransformer(MODEL_NAME)

# Split documents into smaller chunks
def split_text(document_text, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(document_text)

def embed_texts(texts):
    return MODEL.encode(texts, show_progress_bar=True, convert_to_numpy=True)

def build_faiss_index(documents, index_path="models/faiss.index"):
    """documents: list of dicts with {'id': ..., 'text': ...}"""
    all_chunks = []
    metadata = []

    for doc in documents:
        chunks = split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            metadata.append({"id": f"{doc['id']}_chunk{i}", "text": chunk})

    embeddings = embed_texts(all_chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    Path("models").mkdir(exist_ok=True)
    faiss.write_index(index, index_path)

    with open("models/faiss_meta.pkl", "wb") as f:
        pickle.dump(metadata, f)

    return index_path

def load_faiss(index_path="models/faiss.index"):
    index = faiss.read_index(index_path)
    with open("models/faiss_meta.pkl", "rb") as f:
        meta = pickle.load(f)
    return index, meta
