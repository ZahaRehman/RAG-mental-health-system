Run the API

1) Create a `.env` file (same folder as this README) with at least:

```
# Server
HOST=0.0.0.0
PORT=8001

# Pinecone
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=us-east-1

# Embeddings / Generation (defaults shown)
EMBEDDING_BACKEND=sentence-transformers
ST_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
OLLAMA_URL=http://localhost:11434
MISTRAL_MODEL=mistral:latest
OLLAMA_EMBED_MODEL=mxbai-embed-large
```

2) (Optional) Ingest PDF documents into Pinecone:

```
venv\Scripts\python.exe ingest.py
```

3) Start the API server (defaults to `PORT` from `.env`, 8080 in code):

```
venv\Scripts\uvicorn.exe app.main:app --host %HOST% --port %PORT% --reload
```

You can also run it via the module entrypoint:

```
venv\Scripts\python.exe -m app.main
```

Change the port

- Override via `.env`: set `PORT=9000` (for example) and restart the server.
- Or at runtime: `uvicorn app.main:app --host 0.0.0.0 --port 9000 --reload`.


