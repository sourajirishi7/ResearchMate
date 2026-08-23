import os
import shutil
import uuid
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.config import UPLOAD_DIR, STATIC_DIR
from src.pdf_processor import load_pdfs
from src.rag import add_documents, list_indexed_files, clear_documents
from src.agents import run_agent

app = FastAPI(title="ResearchMate", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
    question: str

@app.get("/")
async def home():
    clear_documents()
    for old_file in os.listdir(UPLOAD_DIR):
        old_path = os.path.join(UPLOAD_DIR, old_file)
        if os.path.isfile(old_path) and old_file != ".gitkeep":
            os.remove(old_path)
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

@app.head("/")
async def home_head():
    return Response(status_code=200)

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.get("/api/status")
def status():
    return {
        "status": "ok",
        "papers": list_indexed_files(),
    }

@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    saved = []
    temp_paths = []

    try:
        for file in files:
            if not file.filename or not file.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only PDF files are supported.")

            safe_name = os.path.basename(file.filename)
            unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
            path = os.path.join(UPLOAD_DIR, unique_name)

            with open(path, "wb") as out:
                shutil.copyfileobj(file.file, out)

            temp_paths.append(path)
            saved.append(safe_name)

        docs = load_pdfs(temp_paths)

        for doc in docs:
            source = doc.metadata.get("source", "")
            for original, path in zip(saved, temp_paths):
                if os.path.basename(path) in source:
                    doc.metadata["source"] = original

        chunks = add_documents(docs)

        return {
            "message": "Papers uploaded and indexed successfully.",
            "files": saved,
            "chunks": chunks,
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/api/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")

    try:
        result = run_agent(question)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
