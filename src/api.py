from fastapi import FastAPI
from pydantic import BaseModel
from src.rag import answer_query
from fastapi.middleware.cors import CORSMiddleware

# Create one app instance
app = FastAPI()

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Root endpoint
@app.get("/")
def root():
    return {"message": "Hello from RAG HR Chatbot 🚀"}

# Request model
class QueryIn(BaseModel):
    q: str
    stream: bool = False

# Real /query endpoint using RAG
@app.post("/query")
async def query_endpoint(payload: QueryIn):
    res = answer_query(payload.q)
    return {
        "query": payload.q,
        "answer": res["answer"],
        "sources": res["sources"],
        "ranked": res["ranked"],
    }
