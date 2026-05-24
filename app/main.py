from fastapi import FastAPI, UploadFile, File
import shutil
import os

from app.services.pdf_service import load_pdf
from app.services.chunk_service import chunk_documents

from app.rag.vector_store import create_vector_store
from app.rag.chatbot import ask_question

app = FastAPI()

UPLOAD_DIR = "app/uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/upload-resume")

async def upload_resume(file: UploadFile = File(...)):

    file_path = f"{UPLOAD_DIR}/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    documents = load_pdf(file_path)

    chunks = chunk_documents(documents)

    create_vector_store(chunks)

    return {
        "message": "Resume uploaded and indexed successfully"
    }


@app.get("/ask")

async def ask(query: str):

    response = ask_question(query)

    return {
        "answer": response
    }