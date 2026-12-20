from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
import shutil
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

from database import (
    ensure_session,
    get_session_messages,
    init_db,
    list_sessions,
    list_tickets,
    save_message,
)
from rag_engine import UPLOAD_DIR, ingest_file
from agent import run_agent_chat


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="RAG Knowledge & Workflow Assistant API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in [".pdf", ".txt", ".md"]:
        raise HTTPException(status_code=400, detail="Only .pdf, .txt, and .md files are supported.")

    saved_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{file.filename}"
    try:
        with saved_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        chunks_added = ingest_file(saved_path, file.filename)
        return {
            "filename": file.filename,
            "chunks_indexed": chunks_added,
            "message": f"Indexed {chunks_added} chunks from {file.filename}",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    session_id = req.session_id or str(uuid.uuid4())
    ensure_session(session_id, req.message)

    try:
        response = await run_agent_chat(session_id, req.message)
        save_message(session_id, "user", req.message)
        save_message(session_id, "assistant", response["answer"])
        return {
            "session_id": session_id,
            "answer": response["answer"],
            "sources": response["sources"],
            "drafted_tickets": response["drafted_tickets"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")


@app.get("/api/sessions")
async def get_sessions():
    return {"sessions": list_sessions()}


@app.get("/api/sessions/{session_id}/messages")
async def get_messages(session_id: str):
    return {"session_id": session_id, "messages": get_session_messages(session_id)}


@app.get("/api/tickets")
async def get_tickets():
    return {"tickets": list_tickets()}
