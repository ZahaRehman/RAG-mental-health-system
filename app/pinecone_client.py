# app/pinecone_client.py
import os
from pinecone import Pinecone, ServerlessSpec
from .config import settings
from typing import List, Dict

_pc = None

def init_pinecone():
    global _pc
    if _pc is None:
        _pc = Pinecone(api_key=settings.pinecone_api_key)
    return _pc

def ensure_index():
    """
    Create index if missing. Uses the dimension from settings.
    """
    pc = init_pinecone()
    name = settings.pinecone_index_name
    dim = settings.pinecone_index_dim
    metric = settings.pinecone_index_metric or "cosine"
    # list existing
    existing = pc.list_indexes()
    # support both IndexList and raw lists
    try:
        existing_names = existing.names()
    except Exception:
        existing_names = [getattr(i, "name", getattr(i, "id", None) or (i.get("name") if isinstance(i, dict) else None)) for i in existing]
    if name not in existing_names:
        region = settings.pinecone_environment or "us-east-1"
        pc.create_index(
            name=name,
            dimension=dim,
            metric=metric,
            spec=ServerlessSpec(cloud="aws", region=region),
        )
    else:
        # validate dimension/metric
        info = pc.describe_index(name)
        existing_dim = getattr(info, "dimension", None) or (info.get("dimension") if isinstance(info, dict) else None)
        existing_metric = getattr(info, "metric", None) or (info.get("metric") if isinstance(info, dict) else None)
        if existing_dim and int(existing_dim) != int(dim):
            raise RuntimeError(
                f"Pinecone index '{name}' exists with dim={existing_dim}, but config requires dim={dim}. "
                "Delete the index in Pinecone console or via API and rerun, or update PINECONE_INDEX_DIM to match."
            )
        if existing_metric and str(existing_metric).lower() != str(metric).lower():
            raise RuntimeError(
                f"Pinecone index '{name}' exists with metric={existing_metric}, but config requires metric={metric}. "
                "Delete the index and rerun, or update PINECONE_INDEX_METRIC to match."
            )
    return pc.Index(name)

def get_index():
    pc = init_pinecone()
    return ensure_index()

def upsert_vectors(vectors: List[Dict]):
    """
    vectors: list of dicts: {"id": str, "values": [...], "metadata": {...}}
    """
    idx = get_index()
    # upsert in batches of 100
    BATCH = 100
    for i in range(0, len(vectors), BATCH):
        batch = vectors[i:i+BATCH]
        idx.upsert(vectors=batch)

def query_vectors(query_embedding, top_k=5):
    idx = get_index()
    res = idx.query(vector=query_embedding, top_k=top_k, include_metadata=True)
    # res.matches is list of matches
    return res.matches
