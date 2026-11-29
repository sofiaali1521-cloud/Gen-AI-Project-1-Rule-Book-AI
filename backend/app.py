"""FastAPI application entrypoint for StudyMate AI."""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chat_service import chat_service
from config import settings
from document_processor import DocumentProcessingError, process_uploaded_document
from gemini_service import GeminiServiceError, gemini_service
from rag_engine import SUPPORTED_MODES, rag_engine
from vector_store import vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("studymate_ai.app")

_DOC_ID_RE = re.compile(r"^[a-fA-F0-9]{6,32}$")
_RATE_LIMIT_PATHS = {"/upload", "/chat", "/summarize", "/compare"}
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-powered Study Notes, Textbook & Exam Prep RAG Assistant using Google Gemini",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    """Apply sliding-window rate limiting on AI/upload routes and add security headers."""
    path = request.url.path
    if request.method == "POST" and path in _RATE_LIMIT_PATHS:
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        window = settings.RATE_LIMIT_WINDOW_SECONDS
        bucket = _rate_buckets[client_ip]
        while bucket and now - bucket[0] > window:
            bucket.popleft()
        if len(bucket) >= settings.RATE_LIMIT_REQUESTS:
            retry_after = max(1, int(window - (now - bucket[0])))
            return JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        f"Rate limit exceeded ({settings.RATE_LIMIT_REQUESTS} requests per {window}s). "
                        "Please wait before sending another request."
                    )
                },
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    mode: str = Field(default="ask")
    session_id: str | None = Field(default=None, max_length=64)
    active_doc_ids: list[str] | None = Field(default=None)


class SummarizeRequest(BaseModel):
    doc_id: str | None = Field(default=None, max_length=64)
    chapter_or_topic: str | None = Field(default=None, max_length=500)
    active_doc_ids: list[str] | None = Field(default=None)
    session_id: str | None = Field(default=None, max_length=64)


class CompareRequest(BaseModel):
    topic_a: str = Field(..., min_length=1, max_length=1500)
    topic_b: str = Field(..., min_length=1, max_length=1500)
    doc_id_a: str | None = Field(default=None, max_length=64)
    doc_id_b: str | None = Field(default=None, max_length=64)
    session_id: str | None = Field(default=None, max_length=64)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health and non-sensitive configuration metadata."""
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "gemini_configured": gemini_service.is_configured(),
        "model": settings.GEMINI_MODEL,
        "embedding_model": settings.GEMINI_EMBEDDING_MODEL,
        "max_file_size_mb": settings.MAX_FILE_SIZE_MB,
        "allowed_extensions": sorted(settings.ALLOWED_EXTENSIONS),
        "modes": SUPPORTED_MODES,
        "knowledge_base": vector_store.stats(),
    }


@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Upload one or more PDF, DOCX, or TXT study files, extract text, and index embeddings."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided for upload.")

    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 files can be uploaded at once.")

    uploaded_results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for upload in files:
        filename = upload.filename or "untitled"
        try:
            raw_bytes = await upload.read()
            processed = process_uploaded_document(filename=filename, raw_bytes=raw_bytes)
            chunk_texts = [chunk.text for chunk in processed.chunks]
            embeddings = gemini_service.embed_texts(chunk_texts, task_type="RETRIEVAL_DOCUMENT")
            doc_meta = processed.to_metadata()
            vector_store.add_document(doc_meta, processed.chunks, embeddings)
            uploaded_results.append(doc_meta)
        except DocumentProcessingError as exc:
            errors.append({"filename": filename, "error": str(exc)})
        except GeminiServiceError as exc:
            stored_file = settings.UPLOAD_DIR / f"{filename}"
            if stored_file.exists():
                stored_file.unlink(missing_ok=True)
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected upload failure for %s", filename)
            errors.append({"filename": filename, "error": f"Failed to process file: {exc}"})
        finally:
            await upload.close()

    if not uploaded_results and errors:
        raise HTTPException(status_code=400, detail=errors[0]["error"])

    return {
        "uploaded": uploaded_results,
        "errors": errors,
        "knowledge_base": vector_store.stats(),
    }


@app.post("/chat")
def chat_endpoint(payload: ChatRequest) -> dict[str, Any]:
    """Answer a study question using RAG and persist the conversation turn."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if payload.mode not in SUPPORTED_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported mode '{payload.mode}'. Valid modes: {', '.join(SUPPORTED_MODES)}.",
        )

    session = chat_service.ensure_session(payload.session_id)
    session_id = session["session_id"]
    history = chat_service.get_session_messages(session_id)

    try:
        result = rag_engine.answer_question(
            question=question,
            mode=payload.mode,
            active_doc_ids=payload.active_doc_ids,
            history=history,
        )
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    updated_session = chat_service.append_turn(
        session_id=session_id,
        user_message=question,
        assistant_message=result["answer"],
        mode=result["mode"],
        citations=result["citations"],
    )

    return {
        "session_id": session_id,
        "session_title": updated_session["title"],
        "answer": result["answer"],
        "mode": result["mode"],
        "citations": result["citations"],
        "grounded": result["grounded"],
    }


@app.post("/summarize")
def summarize_endpoint(payload: SummarizeRequest) -> dict[str, Any]:
    """Summarize a specific study document or chapter/topic."""
    if payload.doc_id and not _DOC_ID_RE.match(payload.doc_id):
        raise HTTPException(status_code=400, detail="Invalid document ID format.")

    session = chat_service.ensure_session(payload.session_id)
    session_id = session["session_id"]

    try:
        result = rag_engine.summarize_document(
            doc_id=payload.doc_id,
            chapter_or_topic=payload.chapter_or_topic,
            active_doc_ids=payload.active_doc_ids,
        )
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    prompt_label = "Summarize uploaded study materials"
    if payload.chapter_or_topic:
        prompt_label = f"Summarize: {payload.chapter_or_topic.strip()}"
    elif payload.doc_id:
        doc = vector_store.get_document(payload.doc_id)
        if doc:
            prompt_label = f"Summarize document: {doc['filename']}"

    updated_session = chat_service.append_turn(
        session_id=session_id,
        user_message=prompt_label,
        assistant_message=result["answer"],
        mode="summarize",
        citations=result["citations"],
    )

    return {
        "session_id": session_id,
        "session_title": updated_session["title"],
        "answer": result["answer"],
        "mode": "summarize",
        "citations": result["citations"],
        "grounded": result["grounded"],
    }


@app.post("/compare")
def compare_endpoint(payload: CompareRequest) -> dict[str, Any]:
    """Compare two concepts, theories, or topics across uploaded study notes."""
    session = chat_service.ensure_session(payload.session_id)
    session_id = session["session_id"]

    try:
        result = rag_engine.compare_topics(
            topic_a=payload.topic_a.strip(),
            topic_b=payload.topic_b.strip(),
            doc_id_a=payload.doc_id_a,
            doc_id_b=payload.doc_id_b,
        )
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    prompt_label = f"Compare '{payload.topic_a.strip()}' vs '{payload.topic_b.strip()}'"
    updated_session = chat_service.append_turn(
        session_id=session_id,
        user_message=prompt_label,
        assistant_message=result["answer"],
        mode="compare",
        citations=result["citations"],
    )

    return {
        "session_id": session_id,
        "session_title": updated_session["title"],
        "answer": result["answer"],
        "mode": "compare",
        "citations": result["citations"],
        "grounded": result["grounded"],
    }


@app.get("/documents")
def list_documents() -> dict[str, Any]:
    """List all uploaded study documents and knowledge base stats."""
    return {
        "documents": vector_store.list_documents(),
        "knowledge_base": vector_store.stats(),
    }


@app.get("/documents/{doc_id}/preview")
def preview_document(doc_id: str) -> dict[str, Any]:
    """Retrieve stored preview text and detected sections for a document."""
    if not _DOC_ID_RE.match(doc_id):
        raise HTTPException(status_code=400, detail="Invalid document ID.")
    doc = vector_store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "id": doc["id"],
        "filename": doc["filename"],
        "file_type": doc["file_type"],
        "page_count": doc["page_count"],
        "chunk_count": doc["chunk_count"],
        "sections": doc.get("sections", []),
        "preview_text": doc.get("preview_text", ""),
    }


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, Any]:
    """Delete a study document from disk and rebuild the FAISS index."""
    if not _DOC_ID_RE.match(doc_id):
        raise HTTPException(status_code=400, detail="Invalid document ID.")

    removed = vector_store.delete_document(doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found.")

    stored_name = removed.get("stored_filename")
    if stored_name:
        target = (settings.UPLOAD_DIR / Path(stored_name).name).resolve()
        if target.parent == settings.UPLOAD_DIR.resolve() and target.exists():
            target.unlink(missing_ok=True)

    return {
        "deleted_id": doc_id,
        "filename": removed.get("filename"),
        "knowledge_base": vector_store.stats(),
    }


@app.get("/history")
def get_history(session_id: str | None = Query(default=None, max_length=64)) -> dict[str, Any]:
    """Fetch a single chat session or list all sessions."""
    if session_id:
        messages = chat_service.get_session_messages(session_id)
        sessions = {s["session_id"]: s for s in chat_service.list_sessions()}
        session_meta = sessions.get(session_id)
        if not session_meta:
            raise HTTPException(status_code=404, detail="Chat session not found.")
        return {
            "session_id": session_id,
            "title": session_meta.get("title", "Study Session"),
            "messages": messages,
        }

    summaries = [
        {
            "session_id": s["session_id"],
            "title": s.get("title", "Study Session"),
            "created_at": s.get("created_at"),
            "updated_at": s.get("updated_at"),
            "message_count": len(s.get("messages", [])),
        }
        for s in chat_service.list_sessions()
    ]
    return {"sessions": summaries}


@app.delete("/history/{session_id}")
def delete_history(session_id: str) -> dict[str, Any]:
    """Delete a saved chat session."""
    if not chat_service.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Chat session not found.")
    return {"deleted_session_id": session_id}


if settings.FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(settings.FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serve the StudyMate AI web application."""
    index_path = settings.FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"message": f"{settings.APP_NAME} API is running. Visit /docs for Swagger UI."})
