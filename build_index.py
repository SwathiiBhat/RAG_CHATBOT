# build_index.py (run from project root)
from src.ingest import extract_text_from_pdf, clean_text
from src.chunker import chunk_text
from src.embed_store import embed_texts, build_faiss_index
from pathlib import Path

# Paths
pdf_path = "data/HR-Policy.pdf"   # your file
txt_path = "data/hr_policy.txt"

# 1. extract + clean
raw = extract_text_from_pdf(pdf_path)
cleaned = clean_text(raw)
Path("data").mkdir(exist_ok=True)
Path(txt_path).write_text(cleaned, encoding="utf-8")

# 2. chunk
chunks = chunk_text(cleaned, chunk_size=250, overlap=50)

# 3. embed and store - but truncate metadata text to reduce returned size
embs = embed_texts(chunks)

MAX_META_CHARS = 600
meta = [{"id": i, "text": (c[:MAX_META_CHARS] + ("..." if len(c) > MAX_META_CHARS else ""))} for i, c in enumerate(chunks)]

build_faiss_index(embs, meta)
print("Built FAISS index with truncated metadata.")
