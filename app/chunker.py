# app/chunker.py
import re
from typing import List

def clean_whitespace(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """
    Simple chunker that splits by sentences up to chunk_size words.
    chunk_size and overlap are in words for simplicity.
    """
    text = clean_whitespace(text)
    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)]
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap
    return chunks
