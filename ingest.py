# ingest.py
import os
import uuid
from pathlib import Path
from tqdm import tqdm
from PyPDF2 import PdfReader

from app.chunker import chunk_text
from app.embedding import embedder
from app.pinecone_client import upsert_vectors, init_pinecone, ensure_index
from app.config import settings

DOCS_DIR = Path("documents")

def extract_text_from_pdf(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    text_parts = []
    for page in reader.pages:
        try:
            txt = page.extract_text()
            if txt:
                text_parts.append(txt)
        except Exception:
            continue
    return "\n".join(text_parts)

def main():
    # initialize pinecone
    init_pinecone()
    ensure_index()

    all_vectors = []
    for pdf in DOCS_DIR.glob("*.pdf"):
        text = extract_text_from_pdf(pdf)
        if not text:
            print(f"Skipping {pdf.name}: no text")
            continue
        chunks = chunk_text(text, chunk_size=400, overlap=80)  # tuned for mental health docs
        # embed by batch
        embeddings = embedder.embed_texts(chunks)
        # sanity check: first vector length should match Pinecone dimension
        if embeddings and len(embeddings[0]) != settings.pinecone_index_dim:
            raise ValueError(
                f"Embedding dimension {len(embeddings[0])} != Pinecone index dim {settings.pinecone_index_dim}. "
                "Update PINECONE_INDEX_DIM or switch embedding model."
            )
        for i, emb in enumerate(embeddings):
            vid = f"{pdf.stem}__chunk__{i}"
            metadata = {
                "source": str(pdf.name),
                "chunk_index": i,
                "text_preview": chunks[i][:300]
            }
            all_vectors.append({"id": vid, "values": emb, "metadata": metadata})

    if all_vectors:
        print(f"Upserting {len(all_vectors)} vectors...")
        upsert_vectors(all_vectors)
        print("Ingestion complete.")
    else:
        print("No vectors to upsert.")

if __name__ == "__main__":
    main()
