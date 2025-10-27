
# app/main.py
import utils.transport
import utils.session
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .retriever import retrieve
from .generator import generate_answer
from .pinecone_client import init_pinecone, ensure_index
from .config import settings
import uvicorn

app = FastAPI(title="Mental-Health RAG API")

class QueryRequest(BaseModel):
    question: str
    top_k: int = 4
    max_tokens: int = 512

class QueryData(BaseModel):
    answer: str

class QueryEnvelope(BaseModel):
    status: str  # "success" or "fail"
    data: QueryData

@app.on_event("startup")
def startup_event():
    # ensure pinecone is initialized and index exists
    init_pinecone()
    ensure_index()

@app.post("/query", response_model=QueryEnvelope)
def query_endpoint(req: QueryRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Empty question")
    # 1) retrieve
    contexts = retrieve(req.question, top_k=req.top_k)
    # 2) generate
    answer = generate_answer(req.question, contexts, max_tokens=req.max_tokens)
    # status envelope, only answer inside data
    status = "success"
    if isinstance(answer, str) and answer.lower().startswith("error generating response:"):
        status = "fail"
    return {"status": status, "data": {"answer": answer or ""}}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)
