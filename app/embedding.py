# app/embedding.py
import math
from typing import List
import requests
from .config import settings

def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]

class Embedder:
    def __init__(self):
        self.backend = (settings.embedding_backend or "sentence-transformers").lower()
        if self.backend == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            self.st_model = SentenceTransformer(settings.st_model_name)
            self._embed = self._embed_with_st
        elif self.backend == "ollama":
            self.ollama_url = settings.ollama_url.rstrip("/") + "/api/embeddings"
            self.ollama_model = settings.ollama_embed_model
            self._embed = self._embed_with_ollama
        else:
            raise ValueError("Unsupported embedding backend: " + self.backend)

    def _embed_with_st(self, texts: list[str]) -> list[list[float]]:
        vectors = self.st_model.encode(texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    def _embed_with_ollama(self, texts: list[str]) -> list[list[float]]:
        vectors: List[List[float]] = []
        for text in texts:
            payload = {"model": self.ollama_model, "input": text}
            resp = requests.post(self.ollama_url, json=payload, timeout=60)
            if resp.status_code == 404:
                raise RuntimeError(
                    "Ollama embeddings endpoint not found at "
                    f"{self.ollama_url}. Update Ollama or use 'sentence-transformers' backend."
                )
            resp.raise_for_status()
            data = resp.json()
            vec = data.get("embedding") or data.get("data", [{}])[0].get("embedding")
            if not isinstance(vec, list):
                raise ValueError("Invalid embedding response from Ollama")
            vectors.append(_l2_normalize([float(x) for x in vec]))
        return vectors

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

# singleton
embedder = Embedder()
