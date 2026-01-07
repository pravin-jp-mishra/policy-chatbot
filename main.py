from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_pipeline import answer_question, load_retriever
from document_manager import (
    ingest_single_pdf,
    load_documents_registry,
    remove_document_from_vectordb,
    toggle_document_status
)

app = FastAPI(title="HR Policy Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later
    allow_methods=["*"],
    allow_headers=["*"],
)

load_retriever()

class ChatRequest(BaseModel):
    question: str
    max_tokens: int | None = 200

@app.post("/chat")
def chat(req: ChatRequest):
    answer = answer_question(
        req.question,
        max_tokens=req.max_tokens
    )
    return {"answer": answer}

@app.post("/upload")
def upload_document(file: UploadFile = File(...)):
    path = f"uploads/{file.filename}"
    with open(path, "wb") as f:
        f.write(file.file.read())

    ingest_single_pdf(path)
    return {"status": "uploaded", "file": file.filename}

@app.get("/documents")
def list_documents():
    return load_documents_registry()

@app.post("/documents/{doc_id}/toggle")
def toggle_doc(doc_id: str):
    toggle_document_status(doc_id)
    return {"status": "toggled"}

@app.delete("/documents/{doc_id}")
def delete_doc(doc_id: str):
    remove_document_from_vectordb(doc_id)
    return {"status": "deleted"}