"""Persistent multi-session chat history manager for StudyMate AI."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import settings


class ChatService:
    """Thread-safe JSON-backed chat history store supporting multiple study sessions."""

    def __init__(self, history_path: Path | None = None) -> None:
        self.history_path = history_path or (settings.VECTOR_DB_DIR / "chat_history.json")
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            if self.history_path.exists():
                try:
                    data = json.loads(self.history_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        self._sessions = data
                except Exception:
                    self._sessions = {}

    def _persist_locked(self) -> None:
        self.history_path.write_text(
            json.dumps(self._sessions, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def ensure_session(self, session_id: str | None = None, title: str | None = None) -> dict[str, Any]:
        """Get an existing session or create a new one."""
        with self._lock:
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]

            sid = session_id or uuid.uuid4().hex[:12]
            now = datetime.now(timezone.utc).isoformat()
            session = {
                "session_id": sid,
                "title": (title or "New Study Session")[:80],
                "created_at": now,
                "updated_at": now,
                "messages": [],
            }
            self._sessions[sid] = session
            self._persist_locked()
            return session

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        mode: str,
        citations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Record a user + assistant interaction turn into a session."""
        with self._lock:
            session = self.ensure_session(session_id)
            now = datetime.now(timezone.utc).isoformat()

            if not session["messages"]:
                clean_title = user_message.strip().replace("\n", " ")
                session["title"] = (clean_title[:56] + "...") if len(clean_title) > 56 else clean_title

            session["messages"].append(
                {
                    "id": uuid.uuid4().hex[:10],
                    "role": "user",
                    "content": user_message,
                    "mode": mode,
                    "timestamp": now,
                }
            )
            session["messages"].append(
                {
                    "id": uuid.uuid4().hex[:10],
                    "role": "assistant",
                    "content": assistant_message,
                    "mode": mode,
                    "citations": citations,
                    "timestamp": now,
                }
            )
            session["updated_at"] = now
            self._persist_locked()
            return session

    def get_session_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return []
            return list(session.get("messages", []))

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return chat sessions ordered by most recently updated."""
        with self._lock:
            items = list(self._sessions.values())
            items.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
            return items

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                self._persist_locked()
                return True
            return False


chat_service = ChatService()
