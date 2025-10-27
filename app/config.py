# app/config.py
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Embeddings backend: "sentence-transformers" or "ollama"
    embedding_backend: str = "sentence-transformers"
    # SentenceTransformers model name
    st_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ollama_url: str = "http://localhost:11434"
    mistral_model: str = "mistral:latest"
    # Ollama embedding model (e.g., "nomic-embed-text", "mxbai-embed-large", or "snowflake-arctic-embed:l")
    ollama_embed_model: str = "mxbai-embed-large"

    pinecone_api_key: str
    pinecone_environment: str | None = None
    pinecone_index_name: str = "mh-rag-index"
    # Must match the embedding model dimension (MiniLM-L6-v2: 384)
    pinecone_index_dim: int = 384
    pinecone_index_metric: str = "cosine"

    host: str = "0.0.0.0"
    port: int = 8001

    # Pydantic v2 settings config
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", case_sensitive=False)

settings = Settings()
