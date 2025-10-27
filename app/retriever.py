# app/retriever.py
from .pinecone_client import query_vectors
from .embedding import embedder

def retrieve(query: str, top_k: int = 4):
    q_emb = embedder.embed_texts([query])[0]
    matches = query_vectors(q_emb, top_k=top_k)
    # each match has .id, .metadata, .score
    contexts = []
    for m in matches:
        meta = m.metadata or {}
        text = meta.get("text_preview", "")
        # store the id and full metadata for debugging
        contexts.append({
            "id": m.id,
            "source": meta.get("source"),
            "chunk_index": int(meta.get("chunk_index")) if meta.get("chunk_index") is not None else None,
            "score": getattr(m, "score", None),
            "text": text
        })
    return contexts
