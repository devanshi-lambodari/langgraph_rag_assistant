import os

from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

from app.ingestion import *

from app.graph import app as rag_app

# CREATE FASTAPI INSTANCE
api = FastAPI()

# -----------------------------
# REQUEST MODELS
# -----------------------------

class QueryRequest(BaseModel):

    question: str


class FeedbackRequest(BaseModel):

    question: str

    answer: str

    rating: str

    comment: str = ""


# -----------------------------
# RESPONSE MODELS
# -----------------------------

class QueryResponse(BaseModel):

    answer: str


# -----------------------------
# ROOT ENDPOINT
# -----------------------------

@api.get("/")
def home():

    return {
        "message": "RAG Technical Documentation Assistant Running"
    }


# -----------------------------
# QUERY ENDPOINT
# -----------------------------

@api.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):

    result = rag_app.invoke({
        "question": request.question,
        "retry_count": 0
    })

    return {
        "answer": result["generation"]
    }


# -----------------------------
# DOCUMENTS ENDPOINT
# -----------------------------

@api.get("/documents")
def list_documents():

    docs_path = "docs"

    files = os.listdir(docs_path)

    return {
        "documents": files
    }


# -----------------------------
# FEEDBACK ENDPOINT
# -----------------------------

@api.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):

    print("\n--- FEEDBACK RECEIVED ---")

    print(feedback)

    return {
        "message": "Feedback received successfully"
    }

# -----------------------------
# INGEST ENDPOINT
# -----------------------------

@api.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):

    # SAVE FILE
    file_path = f"docs/{file.filename}"

    with open(file_path, "wb") as f:

        content = await file.read()

        f.write(content)

    # RE-RUN INGESTION
    os.system("python app/ingestion.py")

    return {
        "message": f"{file.filename} ingested successfully"
    }