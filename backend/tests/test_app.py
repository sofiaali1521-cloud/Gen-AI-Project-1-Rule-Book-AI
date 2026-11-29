"""Automated tests for StudyMate AI backend (runs offline with mocked Gemini calls)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as app_module  # noqa: E402
from config import settings  # noqa: E402
from gemini_service import gemini_service  # noqa: E402
from vector_store import VectorStore  # noqa: E402


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide an isolated TestClient with temporary storage and mocked Gemini."""
    upload_dir = tmp_path / "uploads"
    vector_dir = tmp_path / "vector_db"
    upload_dir.mkdir(parents=True, exist_ok=True)
    vector_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "VECTOR_DB_DIR", vector_dir)

    test_store = VectorStore(store_dir=vector_dir)
    monkeypatch.setattr(app_module, "vector_store", test_store)
    monkeypatch.setattr("rag_engine.vector_store", test_store)

    from chat_service import ChatService

    test_chat = ChatService(history_path=vector_dir / "chat_history.json")
    monkeypatch.setattr(app_module, "chat_service", test_chat)

    def fake_embed_texts(texts, task_type="RETRIEVAL_DOCUMENT", batch_size=32):
        # Deterministic unit vectors of dimension 768
        vecs = []
        for _ in texts:
            v = [0.0] * settings.EMBEDDING_DIMENSION
            v[0] = 1.0
            vecs.append(v)
        return vecs

    def fake_embed_query(query: str):
        v = [0.0] * settings.EMBEDDING_DIMENSION
        v[0] = 1.0
        return v

    def fake_generate_answer(system_instruction, user_prompt, temperature=0.2, max_output_tokens=2048):
        return "Photosynthesis converts light energy into chemical energy [Source 1]."

    monkeypatch.setattr(gemini_service, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(gemini_service, "embed_query", fake_embed_query)
    monkeypatch.setattr(gemini_service, "generate_answer", fake_generate_answer)

    return TestClient(app_module.app)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["app"] == "StudyMate AI"
    assert "quiz" in data["modes"]
    assert "cheatsheet" in data["modes"]


def test_upload_chat_preview_and_delete_flow(client: TestClient) -> None:
    sample_notes = (
        b"Chapter 1: Plant Biology\n\n"
        b"Photosynthesis is the process by which green plants convert sunlight into glucose.\n"
    )
    upload_resp = client.post(
        "/upload",
        files={"files": ("biology_notes.txt", sample_notes, "text/plain")},
    )
    assert upload_resp.status_code == 200
    uploaded = upload_resp.json()["uploaded"]
    assert len(uploaded) == 1
    doc_id = uploaded[0]["id"]

    # Preview document
    prev_resp = client.get(f"/documents/{doc_id}/preview")
    assert prev_resp.status_code == 200
    assert "biology_notes.txt" in prev_resp.json()["filename"]

    # Chat in quiz mode
    chat_resp = client.post(
        "/chat",
        json={"question": "What is photosynthesis?", "mode": "quiz"},
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    assert "[Source 1]" in chat_data["answer"]
    assert chat_data["grounded"] is True
    assert len(chat_data["citations"]) >= 1
    session_id = chat_data["session_id"]

    # Verify history recorded
    hist_resp = client.get(f"/history?session_id={session_id}")
    assert hist_resp.status_code == 200
    assert len(hist_resp.json()["messages"]) == 2

    # Delete document
    del_resp = client.delete(f"/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["knowledge_base"]["document_count"] == 0


def test_rejects_unsupported_extension(client: TestClient) -> None:
    resp = client.post(
        "/upload",
        files={"files": ("script.exe", b"MZbinary", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "Unsupported file format" in resp.json()["detail"]
