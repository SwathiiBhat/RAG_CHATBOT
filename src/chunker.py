# src/chunker.py
from typing import List

def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> List[str]:
    """
    Chunk by words (approx tokens). Default chunk ~250 words with 50-word overlap.
    Adjust chunk_size and overlap to tune size.
    """
    tokens = text.split()
    chunks = []
    i = 0
    n = len(tokens)
    while i < n:
        chunk_tokens = tokens[i:i + chunk_size]
        chunks.append(" ".join(chunk_tokens))
        i += chunk_size - overlap
    return chunks
